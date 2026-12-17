"""Launch one process per rank, watch them, and relaunch the whole job on failure.

Failure detection is two signals: a rank exiting non-zero (crash) and a rank
whose heartbeat file stops changing (hang). Either way the survivors are
killed, because a DDP job cannot continue without a peer, and the job is
relaunched; the workers themselves resume from the newest valid checkpoint.

SIGTERM (Slurm preemption) is forwarded to the ranks, which checkpoint and exit
with EXIT_PREEMPTED; the supervisor then exits with the same code so the
scheduler can requeue the job.
"""
import argparse
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from .common import EXIT_PREEMPTED, last_step, log_event


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def watch(procs, hb_dir: Path, launched: float, preempt: threading.Event,
          hb_timeout: float, startup_timeout: float, grace: float) -> tuple[str, dict]:
    """Block until the attempt ends. Returns (reason, detail)."""
    deadline = None  # set once SIGTERM has been forwarded
    while True:
        now = time.time()
        if preempt.is_set() and deadline is None:
            for p in procs:
                if p.poll() is None:
                    p.send_signal(signal.SIGTERM)
            deadline = now + grace
        codes = [p.poll() for p in procs]
        detail = {"exit_codes": codes}
        if all(c == 0 for c in codes):
            return "done", detail
        if all(c in (0, EXIT_PREEMPTED) for c in codes):
            return "preempted", {**detail, "clean": True}
        if deadline is not None:
            if now > deadline or None not in codes:  # out of grace, or a rank died instead
                return "preempted", {**detail, "clean": False}
        elif any(c not in (None, 0, EXIT_PREEMPTED) for c in codes):
            return "crash", detail
        else:
            stale = []
            for rank, p in enumerate(procs):
                if p.poll() is not None:
                    continue
                try:  # after the first heartbeat a rank must keep beating
                    age, limit = now - (hb_dir / f"rank{rank}").stat().st_mtime, hb_timeout
                except FileNotFoundError:  # still importing / rendezvousing / loading
                    age, limit = now - launched, startup_timeout
                if age > limit:
                    stale.append(rank)
            if stale:
                return "hang", {**detail, "stale_ranks": stale}
        time.sleep(0.05)


def supervise(cmd: list[str], run_dir: Path, world: int, *, max_restarts: int = 5,
              hb_timeout: float = 10.0, startup_timeout: float = 120.0, backoff: float = 0.5,
              grace: float = 30.0, preempt: threading.Event | None = None) -> int:
    """Run `cmd` as `world` ranks until it finishes. Returns the job's exit code."""
    run_dir = Path(run_dir)
    hb_dir, events = run_dir / "hb", run_dir / "events.jsonl"
    hb_dir.mkdir(parents=True, exist_ok=True)
    preempt = preempt or threading.Event()
    for attempt in range(max_restarts + 1):
        if attempt:
            time.sleep(min(backoff * 2 ** (attempt - 1), 30.0))  # exponential, capped
        for old in hb_dir.iterdir():
            old.unlink()
        env = {**os.environ, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(free_port()),
               "WORLD_SIZE": str(world), "FT_ATTEMPT": str(attempt)}
        procs = [subprocess.Popen(cmd, env={**env, "RANK": str(r)}) for r in range(world)]
        launched = time.time()
        log_event(events, "launch", attempt=attempt, pids=[p.pid for p in procs])
        try:
            reason, detail = watch(procs, hb_dir, launched, preempt, hb_timeout, startup_timeout, grace)
        finally:  # never leave ranks behind, whatever happened
            for p in procs:
                if p.poll() is None:
                    p.kill()
            for p in procs:
                p.wait()
        log_event(events, "attempt_end", attempt=attempt, reason=reason, last_step=last_step(hb_dir), **detail)
        if reason == "done":
            return 0
        if reason == "preempted":
            return EXIT_PREEMPTED
    log_event(events, "gave_up", restarts=max_restarts)
    return 1


def main() -> None:
    p = argparse.ArgumentParser(description="Arguments after `--` are passed to ftrain.train.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--max-restarts", type=int, default=5)
    p.add_argument("--hb-timeout", type=float, default=10.0)
    p.add_argument("--grace", type=float, default=30.0)
    p.add_argument("train_args", nargs="*")
    a = p.parse_args()
    preempt = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: preempt.set())
    cmd = [sys.executable, "-m", "ftrain.train", "--run-dir", a.run_dir, *a.train_args]
    sys.exit(supervise(cmd, a.run_dir, a.world, max_restarts=a.max_restarts,
                       hb_timeout=a.hb_timeout, grace=a.grace, preempt=preempt))


if __name__ == "__main__":
    main()
