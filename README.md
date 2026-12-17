# ftrain: a training job that survives being killed, and the measurements that show it

**Result.** A 4-rank PyTorch DistributedDataParallel job was hit with 18 injected
faults across 3 runs (6 `SIGKILL`s of a random rank, 6 `SIGTERM` preemptions,
3 frozen ranks, 3 truncated-newest-checkpoint-plus-kill). It recovered from all
18 without a human, and in all 3 runs the final model weights were
**bit-identical** (same SHA-256) to an uninterrupted run with the same seed.

| Fault (n) | Detected as | Time to detect, s (mean, range) | Steps of work lost (mean, range) | Fault to first new step, s (mean, range) |
|---|---|---|---|---|
| `SIGKILL` one rank (6) | crash | 0.16 (0.08 - 0.27) | 11.2 (1 - 17) | 10.8 (6.5 - 19.7) |
| `SIGSTOP` one rank (3) | hang | 5.07 (5.02 - 5.14) | 18.7 (16 - 22) | 12.8 (11.8 - 14.9) |
| `SIGTERM` to the job (6) | preempted | 0.17 (0.12 - 0.32) | 0 (0 - 0) | 8.7 (6.2 - 17.7) |
| Truncate newest checkpoint, then `SIGKILL` (3) | crash | 0.16 (0.08 - 0.31) | 40.7 (28 - 49) | 11.1 (6.8 - 18.7) |

Source: `results/chaos.json` (per-fault records under `trials[].faults`), raw
event logs in `results/events-*.jsonl`. Checkpoint interval 25 steps, heartbeat
timeout 5 s, 600 optimizer steps per run. Zero restarts happened that were not
caused by an injected fault.

How to read the columns:

- *Time to detect*: fault injected until the supervisor has ended the attempt.
  For a preemption it is `SIGTERM` until every rank has written the checkpoint
  and exited with code 75.
- *Steps lost*: last step any rank completed before the failure, minus the step
  the relaunched job resumed from. A crash loses less than one checkpoint
  interval; a crash with a corrupt newest checkpoint loses less than two; a
  preemption loses nothing because the job checkpoints before it exits.
- *Fault to first new step*: includes relaunch backoff, starting 4 Python
  processes that import torch, rendezvous, and loading the checkpoint. On this
  machine that start-up cost, not detection, is most of the number.

The uninterrupted baseline took 24.9 s and wrote 24 checkpoints (write time
13.5 - 179.0 ms, mean 35.6 ms). The three chaos runs took 171.4 s, 77.4 s and
74.2 s.

**Where this ran.** Inside a Linux container (Docker on a Windows 11 host, 4
vCPUs, no GPU), Python 3.12.12, torch 2.16.0+cpu. Nothing here was run natively
on Windows: Windows cannot deliver `SIGTERM`, `SIGSTOP` or `SIGKILL` to a
single process, which is the whole experiment. The Slurm script was **not run**
(no Slurm available); only its shell syntax was checked.

## What it demonstrates for a training-infrastructure role

- **Checkpointing and recovery.** Atomic, checksummed checkpoints with a
  commit record; resume skips a damaged checkpoint and falls back; resume is
  exact, and exactness is asserted by hash rather than "loss looks similar".
- **Automated failure detection and job recovery.** A supervisor tells crash
  from hang from preemption, tears the survivors down, and relaunches with
  bounded retries and backoff.
- **Preemption as a first-class path.** `SIGTERM` leads to a coordinated
  checkpoint at a step boundary and a distinct exit code that a scheduler can
  requeue on. `slurm/train.sbatch` shows the same contract with `--signal` and
  `--requeue`.
- **Observability.** One append-only JSON event log per job (`launch`,
  `resumed`, `checkpoint`, `fault`, `attempt_end`, ...). Every number above is
  computed from that log.
- **Reliability claims backed by fault injection**, including two findings
  that only showed up because the check was strict (see "Two things the strict
  check caught").
- The training loop itself uses the usual DDP ingredients: `DistributedSampler`,
  gradient accumulation with `no_sync()`, autocast, `GradScaler`, an LR
  schedule.

## Design

```
chaos.py (plays scheduler: injects faults, requeues on exit 75)
  └─ supervisor.py   one per job: launch ranks, watch exit codes + heartbeats, relaunch
       └─ train.py × N ranks   DDP over gloo; every start = "load newest valid checkpoint"
            └─ checkpoint.py   atomic write, manifest, checksum, retention, fallback
```

**Checkpoint = payload + manifest.** `ckpt-<step>.pt` is written to a temp
file, fsynced, renamed, and the directory is fsynced. Then
`ckpt-<step>.json` (step, data position, world size, seed, payload size,
SHA-256) is written the same way. The manifest is the commit record: a payload
with no manifest, or one whose size or hash does not match, is not a
checkpoint. Resume walks manifests newest-first and takes the first that
verifies. Retention keeps the last 3 committed checkpoints and sweeps
uncommitted debris. Only rank 0 writes.

**Why each field is in the checkpoint.** Measured by `ftrain/ablate.py`: crash
a 3-rank job at step 70 of 120, resume from step 60 with one thing left out,
compare final weights with an uninterrupted run (`results/ablation.json`).

| Left out on resume | Why it is needed | Final weights vs uninterrupted run |
|---|---|---|
| nothing | | bit-identical |
| optimizer state | AdamW moment estimates and step count | all 26122 elements differ, max abs diff 0.0198 |
| scheduler state | position on the cosine LR schedule | all 26122 differ, max 0.0196 |
| RNG state, one per rank | dropout masks; each rank has its own stream, so rank 0 gathers all of them | all 26122 differ, max 0.0046 |
| data position (epoch, batch offset) | which samples come next; the epoch seeds the shuffle | all 26122 differ, max 0.0053 |
| `GradScaler` state | loss scale and growth counter | **bit-identical** |
| DDP warm-up pass (not a field, see below) | | 111 of 26122 differ, max 1.5e-08 |

The `GradScaler` row is reported as measured: in this run its state made no
difference. The scale stays a power of two and nothing overflowed, so scaling
and unscaling are exact. It is still saved because on a GPU with fp16 the
scale decides whether a step is skipped; this experiment does not prove that.

Model weights have no ablation row: without them there is nothing to resume.
Checkpoints are only taken on optimizer-step boundaries, so partially
accumulated gradients never need saving.

**Preemption.** The `SIGTERM` handler only sets a flag. After each step the
ranks all-reduce that flag (max), so they agree on one step to stop at even
though the signal reaches them at different moments. They checkpoint there and
exit 75 without interpreter teardown. The supervisor forwards `SIGTERM`, waits
up to a grace period, kills whatever is left, and exits 75 itself.

**Supervisor.** Crash = a rank exits with a code other than 0 or 75. Hang = a
running rank's heartbeat file has not changed for longer than the timeout (a
longer limit applies before the first heartbeat). Either way all ranks are
killed, since DDP cannot continue without a peer, and the job is relaunched on
a fresh rendezvous port after exponential backoff, up to a retry limit. The
supervisor knows nothing about checkpoints; the workers resume themselves,
which is why a supervisor relaunch and a scheduler requeue are the same path.

### Two things the strict check caught

1. **Slow exit looked like a hang.** After the last step, ranks spent seconds
   in interpreter/torch teardown with no heartbeat, and the supervisor
   restarted a job that had finished. Ranks now exit immediately once their
   state is durable. The same change shortens the preemption path.
2. **Resume was off by last-bit roundings with more than 2 ranks.** With 2
   ranks resume was exact from the start; with 3 it was not (last row of the
   table). One throwaway backward pass at process start fixes it. My
   explanation, which I have not confirmed in the DDP or gloo sources: DDP
   re-packs its gradient buckets after the first synchronised backward pass,
   and with more than two ranks the all-reduce's order of floating-point
   additions depends on an element's position in the buffer, so a process's
   first step rounds differently from its later ones. The resume test
   therefore runs 3 ranks, not 2.

## Reproduce

Needs Docker. From this directory (PowerShell or bash):

```
docker build -t tml-ft-harness .
docker run --rm --name tml-ft-run -v "${PWD}:/work" tml-ft-harness uv run --frozen pytest -v
docker run --rm --name tml-ft-run -v "${PWD}:/work" tml-ft-harness uv run --frozen python -m ftrain.chaos
docker run --rm --name tml-ft-run -v "${PWD}:/work" tml-ft-harness uv run --frozen python -m ftrain.ablate
```

`chaos` writes `results/chaos.json` and `results/events-*.jsonl`, and exits
non-zero if any run is not bit-identical. `ablate` writes
`results/ablation.json`. Run state (checkpoints, heartbeats) lives in
`/tmp/tml-ft-runs` inside the container. Test output from the run reported
here is in `results/pytest.txt` (15 passed).

Tests: atomic write under a simulated crash at either rename
(`tests/test_checkpoint.py`), fallback past a truncated / bit-flipped /
missing payload or unreadable manifest, exact resume of a real 3-rank DDP job
with a negative control (`tests/test_resume.py`), and supervisor behaviour for
crash, hang, exhausted retries with backoff, preemption, and a rank that
ignores `SIGTERM` (`tests/test_supervisor.py`).

Timing numbers depend on how busy the machine is, because recovery time is
mostly process start-up. `results/chaos.json` records the load average at the
start and end of the experiment (2.27 and 3.34 on 4 vCPUs for the run reported
here). Step counts, recovery counts and the hash comparison do not depend on
load.

## Limits

- **This is 4 CPU processes on one machine, not a GPU cluster.** gloo over
  loopback, no NCCL, no multi-node rendezvous, no real network. Only process
  faults were injected. Network partitions, a node disappearing, a full or
  slow filesystem, and GPU errors (ECC, Xid, OOM) were not.
- **Bit-identical is a narrow claim.** It holds for the same rank count, one
  thread per rank, deterministic algorithms, the same torch build and the same
  machine. On GPUs, non-deterministic kernels and NCCL's reduction order make
  it harder, and often the right target is "statistically equivalent" plus a
  cheaper invariant. Resuming with a different rank count is refused, not
  handled.
- **Small sample.** 18 faults in 3 runs, injected between 10% and 90% of the
  run and only after the job had made progress since the previous fault.
  Faults during start-up, during a checkpoint write, or two at once were not
  targeted. An interrupted write is covered only by the unit test that fails
  the rename.
- **The checkpoint is a few MB written synchronously by rank 0 to local
  disk.** At scale it is tens to hundreds of GB on a parallel or object store:
  it needs sharded or asynchronous writes, upload verification, and a storage
  system whose rename and fsync actually mean what they mean on ext4.
- **Recovery is "kill everything and restart the job".** Fine at 4 processes.
  At scale the restart cost is scheduler queue time, image pull and data
  warm-up, none of which this measures, and you start to want partial or
  elastic recovery.
- **Heartbeats are files on a filesystem the supervisor shares with the
  ranks**, compared by mtime, with one fixed timeout. They say the job is
  stuck, not which rank is the cause: when one rank freezes, the others block
  in the next collective and go stale too. A cluster needs per-node agents or
  pushed heartbeats, and a timeout that knows about legitimately long pauses.
- **The supervisor is a single process and a single point of failure**, its
  retry budget is a total rather than "failures without progress", and it
  launches local processes. Multi-node would launch through `srun` or a
  Kubernetes operator.
- **Not attempted at all:** multi-tenant isolation, scheduling, quotas,
  metrics export. The event log is the only observability.
- **Data loading is index arithmetic over an in-memory tensor.** A real
  `DataLoader` with worker processes and prefetching has more state to capture
  (worker RNGs, in-flight batches).
- **Mixed precision is CPU bfloat16 autocast**, and as the ablation shows, the
  `GradScaler` state was not shown to matter here.
- **The warm-up fix is empirical.** It is measured to work for 3 and 4 ranks
  with this model; the cause is a hypothesis.
- **`slurm/train.sbatch` has never been submitted.**
