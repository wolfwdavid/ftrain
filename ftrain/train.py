"""One DistributedDataParallel rank (CPU, gloo). The supervisor starts one per rank.

Resume is the default path: every start loads the newest checkpoint that
verifies, so a relaunch after a crash and a Slurm requeue are the same code.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from . import checkpoint
from .common import EXIT_PREEMPTED, beat, log_event

DIM, CLASSES = 64, 10


def make_data(seed: int, n: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic classification set, a pure function of the seed."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, DIM, generator=g)
    teacher = torch.randn(DIM, CLASSES, generator=g)
    y = (x @ teacher + 0.5 * torch.randn(n, CLASSES, generator=g)).argmax(1)
    return x, y


def leave(code: int) -> None:
    """Exit now. Everything worth keeping is already fsynced, and interpreter
    teardown of torch + gloo takes seconds that a preemption grace period may not have."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def weights_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--steps", type=int, default=600, help="optimizer steps")
    p.add_argument("--ckpt-every", type=int, default=25)
    p.add_argument("--keep", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--accum", type=int, default=2, help="micro-batches per optimizer step")
    a = p.parse_args()

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    run = Path(a.run_dir)
    events, hb, ckpt_dir = run / "events.jsonl", run / "hb" / f"rank{rank}", run / "ckpt"
    # Test hooks. FT_CRASH_AT: hard-exit at that step on the first attempt only.
    # FT_ABLATE: on resume, leave out one checkpoint field (or the DDP warm-up), to measure that it matters.
    crash_at = int(os.environ.get("FT_CRASH_AT", -1)) if os.environ.get("FT_ATTEMPT") == "0" else -1
    ablate = os.environ.get("FT_ABLATE", "")

    stop_requested = False

    def on_sigterm(*_):  # only set a flag: the checkpoint must happen at a step boundary
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, on_sigterm)

    torch.set_num_threads(1)  # one thread per rank: no oversubscription, fixed reduction order
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    dist.init_process_group("gloo")  # MASTER_ADDR / MASTER_PORT / RANK / WORLD_SIZE from env

    x_all, y_all = make_data(a.seed)
    sampler = DistributedSampler(x_all, shuffle=True, seed=a.seed, drop_last=True)
    model = nn.Sequential(
        nn.Linear(DIM, a.hidden), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(a.hidden, a.hidden), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(a.hidden, CLASSES),
    )
    ddp = DistributedDataParallel(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
    scaler = torch.amp.GradScaler("cpu")
    torch.manual_seed(a.seed * 1000 + rank + 1)  # per-rank stream, so dropout masks differ by rank
    step = epoch = batch = 0  # batch = micro-batches already consumed in this epoch

    state, manifest, skipped = checkpoint.load_latest(ckpt_dir)
    if state is not None:
        if (manifest["world_size"], manifest["seed"]) != (world, a.seed):
            sys.exit(f"checkpoint is for world_size/seed {manifest['world_size']}/{manifest['seed']}")
        step = manifest["step"]
        model.load_state_dict(state["model"])
        if ablate != "optimizer":
            opt.load_state_dict(state["optimizer"])
        if ablate != "scheduler":
            sched.load_state_dict(state["scheduler"])
        if ablate != "scaler":
            scaler.load_state_dict(state["scaler"])
        if ablate != "rng":
            torch.set_rng_state(state["rng"][rank])
        if ablate != "data_position":
            epoch, batch = manifest["epoch"], manifest["batch"]
    dist.barrier()  # every rank has finished reading before rank 0 touches the directory
    if rank == 0:
        for bad in skipped:  # an abandoned future must not outrank new checkpoints in retention
            (ckpt_dir / bad["file"]).unlink(missing_ok=True)
        log_event(events, "resumed", step=step, skipped=skipped)
    beat(hb, step)

    def epoch_order() -> torch.Tensor:
        sampler.set_epoch(epoch)  # permutation is a function of (seed, epoch), sharded by rank
        return torch.tensor(list(sampler))

    order = epoch_order()
    per_epoch = len(order) // a.batch

    # Measured (results/ablation.json): with 3 ranks, a resumed process without
    # this throwaway backward pass ends a few last-bit roundings away from an
    # uninterrupted run; with it, the weights are identical.
    # Likely cause, not verified in the DDP/gloo sources: DDP re-packs its flat
    # gradient buckets after the first synchronised backward pass, and with more
    # than two ranks the all-reduce's order of additions depends on an element's
    # position in the buffer, so a process's first step rounds differently from
    # its later ones. Doing one pass up front, on fresh and resumed starts alike,
    # makes every real step run in the settled state.
    if not (ablate == "ddp_warmup" and step > 0):
        rng = torch.get_rng_state()
        ddp(x_all[:2]).sum().backward()
        opt.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)  # the throwaway pass drew dropout masks

    def save_checkpoint() -> None:
        # Each rank has its own RNG stream; collect all of them on rank 0, the only writer.
        rngs = [torch.empty_like(torch.get_rng_state()) for _ in range(world)]
        dist.all_gather(rngs, torch.get_rng_state())
        if rank != 0:
            return
        t0 = time.time()
        checkpoint.save(
            ckpt_dir, step,
            {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
             "scaler": scaler.state_dict(), "rng": rngs},
            {"epoch": epoch, "batch": batch, "world_size": world, "seed": a.seed},
            keep=a.keep,
        )
        log_event(events, "checkpoint", step=step, ms=round((time.time() - t0) * 1000, 1),
                  loss=round(loss.item() * a.accum, 4))

    first = True
    while step < a.steps:
        opt.zero_grad(set_to_none=True)
        for k in range(a.accum):
            sel = order[batch * a.batch:(batch + 1) * a.batch]
            # Gradients are all-reduced only on the last micro-batch of the accumulation window.
            with ddp.no_sync() if k < a.accum - 1 else contextlib.nullcontext():
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    loss = F.cross_entropy(ddp(x_all[sel]), y_all[sel]) / a.accum
                scaler.scale(loss).backward()
            batch += 1
            if batch == per_epoch:
                epoch, batch = epoch + 1, 0
                order = epoch_order()
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        beat(hb, step)
        if first and rank == 0:
            log_event(events, "first_step", step=step)
        first = False
        if step == crash_at and rank == world - 1:
            os._exit(13)  # no cleanup, no checkpoint: a hard crash

        # Ranks see SIGTERM at different moments; agree on one step to stop at.
        flag = torch.tensor([int(stop_requested)])
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        preempted = bool(flag.item())
        # Checkpoints only land on optimizer-step boundaries, so no partially
        # accumulated gradients ever need saving.
        if preempted or step % a.ckpt_every == 0 or step == a.steps:
            save_checkpoint()
        if preempted:
            if rank == 0:
                log_event(events, "preempt_checkpoint", step=step)
            leave(EXIT_PREEMPTED)

    if rank == 0:
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        checkpoint.write_atomic(run / "final.pt", buf.getvalue())
        sha = weights_sha256(model)
        checkpoint.write_atomic(run / "final.json", json.dumps({"step": step, "sha256": sha}).encode())
        log_event(events, "finished", step=step, sha256=sha)
    leave(0)


if __name__ == "__main__":
    main()
