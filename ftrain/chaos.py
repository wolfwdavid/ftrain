"""Chaos experiment: break a training job on purpose and measure the recovery.

Runs one uninterrupted baseline, then `--trials` runs with the same training
seed and a random fault schedule each, and writes results/chaos.json. This
process also plays the cluster scheduler: when the supervisor exits with
EXIT_PREEMPTED it is started again, which is what a Slurm requeue does.

Linux only (SIGKILL / SIGSTOP / SIGTERM to individual processes).
"""
import argparse
import json
import os
import platform
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from . import checkpoint
from .common import EXIT_PREEMPTED, last_step, log_event, read_events

# One trial injects each of these once, in random order, at random steps.
KINDS = ["sigkill", "sigkill", "hang", "preempt", "preempt", "corrupt"]


def plan(rng: random.Random, steps: int) -> list[tuple[int, str]]:
    """Random fault per segment of the run, so faults are spread out but unpredictable."""
    kinds = rng.sample(KINDS, len(KINDS))
    lo, hi = int(0.1 * steps), int(0.9 * steps)
    seg = (hi - lo) // len(kinds)
    return [(lo + i * seg + rng.randrange(int(seg * 0.6)), kind) for i, kind in enumerate(kinds)]


def inject(kind: str, run_dir: Path, sup: subprocess.Popen, pids: list[int], rng: random.Random, step: int) -> None:
    rank = rng.randrange(len(pids))
    log_event(run_dir / "events.jsonl", "fault", kind=kind, at_step=step,
              rank=None if kind == "preempt" else rank)
    if kind == "preempt":  # what `sbatch --signal=B:TERM@<s>` delivers to the batch step
        sup.send_signal(signal.SIGTERM)
    elif kind == "hang":  # frozen process: alive, holding its sockets, making no progress
        os.kill(pids[rank], signal.SIGSTOP)
    else:
        if kind == "corrupt":  # torn write of the newest checkpoint, then a crash
            newest = checkpoint.manifests(run_dir / "ckpt")[0].with_suffix(".pt")
            with open(newest, "r+b") as f:
                f.truncate(newest.stat().st_size // 2)
        os.kill(pids[rank], signal.SIGKILL)


def run_job(run_dir: Path, world: int, train_args: list[str], faults=(), rng=None,
            hb_timeout: float = 5.0, env: dict | None = None) -> dict:
    """Run the supervised job to completion, injecting `faults` [(step, kind)] on the way."""
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    events = run_dir / "events.jsonl"
    cmd = [sys.executable, "-m", "ftrain.supervisor", "--run-dir", str(run_dir), "--world", str(world),
           "--hb-timeout", str(hb_timeout), "--max-restarts", "10", "--", *train_args]
    start = lambda: subprocess.Popen(cmd, env={**os.environ, **(env or {})})
    t0 = time.time()
    sup = start()
    pending, last_fault = list(faults), 0.0
    while True:
        code = sup.poll()
        if code == EXIT_PREEMPTED:
            log_event(events, "requeue")
            sup = start()
        elif code is not None:
            break
        elif pending:
            evs = read_events(events)
            # Only inject into a job that has made progress since the previous fault.
            recovered = any(e["event"] == "first_step" and e["t"] > last_fault for e in evs)
            step = last_step(run_dir / "hb")
            if recovered and step is not None and step >= pending[0][0]:
                pids = [e for e in evs if e["event"] == "launch"][-1]["pids"]
                inject(pending.pop(0)[1], run_dir, sup, pids, rng, step)
                last_fault = time.time()
        time.sleep(0.02)
    final = json.loads((run_dir / "final.json").read_text()) if code == 0 else {}
    failed_attempts = sum(e["event"] == "attempt_end" and e["reason"] != "done" for e in read_events(events))
    return {"exit_code": code, "wall_s": round(time.time() - t0, 2), "sha256": final.get("sha256"),
            # Restarts nobody asked for, e.g. a false heartbeat timeout on a loaded machine.
            "unplanned_restarts": failed_attempts - (len(faults) - len(pending)),
            "faults_not_injected": len(pending)}


def analyze(events: list[dict]) -> list[dict]:
    """One record per injected fault, from the event log alone."""
    out = []
    for i, fault in enumerate(events):
        if fault["event"] != "fault":
            continue
        after = lambda name: next(e for e in events[i + 1:] if e["event"] == name)
        end, resumed, first = after("attempt_end"), after("resumed"), after("first_step")
        out.append({
            "kind": fault["kind"], "rank": fault["rank"], "injected_at_step": fault["at_step"],
            "detected_as": end["reason"],
            "detect_s": round(end["t"] - fault["t"], 3),  # fault -> supervisor has ended the attempt
            "last_step_before_failure": end["last_step"],
            "resumed_from_step": resumed["step"],
            "steps_lost": end["last_step"] - resumed["step"],
            "corrupt_checkpoints_skipped": len(resumed["skipped"]),
            "recover_s": round(first["t"] - fault["t"], 3),  # fault -> first new optimizer step
        })
    return out


def weight_diff(a: Path, b: Path) -> dict:
    """Only used if the hashes differ: how far apart are the two final models?"""
    sa, sb = (torch.load(p, weights_only=True) for p in (a, b))
    return {"max_abs_diff": max((sa[k] - sb[k]).abs().max().item() for k in sa),
            "elements_differing": sum((sa[k] != sb[k]).sum().item() for k in sa),
            "elements_total": sum(v.numel() for v in sa.values())}


def stats(xs: list[float]) -> dict:
    return {"min": min(xs), "mean": round(statistics.mean(xs), 3), "max": max(xs)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="/tmp/tml-ft-runs", help="scratch dir for run state")
    p.add_argument("--out", default="results")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--ckpt-every", type=int, default=25)
    p.add_argument("--hb-timeout", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train_args = ["--steps", str(a.steps), "--ckpt-every", str(a.ckpt_every), "--seed", str(a.seed)]

    load_start = round(os.getloadavg()[0], 2)
    base_dir = work / "baseline"
    baseline = run_job(base_dir, a.world, train_args)
    shutil.copy(base_dir / "events.jsonl", out / "events-baseline.jsonl")
    ckpt_ms = [e["ms"] for e in read_events(base_dir / "events.jsonl") if e["event"] == "checkpoint"]
    baseline |= {"checkpoints_written": len(ckpt_ms), "checkpoint_write_ms": stats(ckpt_ms)}
    print("baseline", baseline, flush=True)

    trials = []
    for chaos_seed in range(a.trials):
        rng = random.Random(chaos_seed)
        run_dir = work / f"chaos-{chaos_seed}"
        result = run_job(run_dir, a.world, train_args, plan(rng, a.steps), rng, a.hb_timeout)
        shutil.copy(run_dir / "events.jsonl", out / f"events-chaos-{chaos_seed}.jsonl")
        result |= {"chaos_seed": chaos_seed, "bit_identical": result["sha256"] == baseline["sha256"],
                   "faults": analyze(read_events(run_dir / "events.jsonl"))}
        if result["exit_code"] == 0 and not result["bit_identical"]:
            result["difference"] = weight_diff(base_dir / "final.pt", run_dir / "final.pt")
        trials.append(result)
        print("trial", chaos_seed, {k: v for k, v in result.items() if k != "faults"}, flush=True)

    faults = [f for t in trials for f in t["faults"]]
    by_kind = {k: [f for f in faults if f["kind"] == k] for k in sorted(set(KINDS))}
    summary = {
        "faults_injected": len(faults),
        "unplanned_restarts": sum(t["unplanned_restarts"] for t in trials),
        "recoveries": len(faults) if all(t["exit_code"] == 0 for t in trials) else None,
        "trials_completed": sum(t["exit_code"] == 0 for t in trials),
        "trials_bit_identical": sum(t["bit_identical"] for t in trials),
        "steps_lost": stats([f["steps_lost"] for f in faults]),
        "recover_s": stats([f["recover_s"] for f in faults]),
        "by_kind": {k: {"n": len(fs), "steps_lost": stats([f["steps_lost"] for f in fs]),
                        "detect_s": stats([f["detect_s"] for f in fs]),
                        "recover_s": stats([f["recover_s"] for f in fs])} for k, fs in by_kind.items()},
    }
    report = {
        "env": {"where": "linux container" if Path("/.dockerenv").exists() else "native",
                "platform": platform.platform(), "python": platform.python_version(),
                "torch": torch.__version__, "cpus": os.cpu_count(),
                # Recovery times include process start-up, so machine load matters: record it.
                "loadavg_1m_start": load_start, "loadavg_1m_end": round(os.getloadavg()[0], 2)},
        "config": {**vars(a), "backend": "gloo", "accum": 2, "keep": 3},
        "baseline": baseline, "summary": summary, "trials": trials,
    }
    (out / "chaos.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2))
    sys.exit(0 if summary["trials_bit_identical"] == a.trials else 1)


if __name__ == "__main__":
    main()
