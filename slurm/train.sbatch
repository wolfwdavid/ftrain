#!/bin/bash
# How the harness maps onto a Slurm cluster. NOT run as part of this project
# (no Slurm available where it was built); the trap/wait logic below is the
# only part that was exercised, and only through `bash -n`.
#
#SBATCH --job-name=ftrain
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append     # a requeued job keeps appending to the same log
#SBATCH --requeue              # this job may be put back in the queue (preemption, node failure, scontrol)
#SBATCH --signal=B:TERM@120    # SIGTERM to this batch shell 120 s before the time limit

set -u
# The job id survives a requeue, so the requeued job finds its own checkpoints.
RUN_DIR="${SCRATCH:-$HOME}/ftrain/${SLURM_JOB_ID}"
mkdir -p "$RUN_DIR" logs
source .venv/bin/activate

# One rank per GPU on this node. --grace must be shorter than the 120 s warning
# above (and than the partition's preemption GraceTime), so the checkpoint is on
# disk before Slurm escalates to SIGKILL.
python -m ftrain.supervisor --run-dir "$RUN_DIR" --world 4 --grace 100 -- --steps 600 &
SUP=$!

# bash only runs a trap between commands, so the supervisor runs in the
# background and the shell sits in `wait`, where a signal is handled at once.
trap 'kill -TERM "$SUP"' TERM
wait "$SUP"; code=$?
if [ "$code" -gt 128 ]; then   # `wait` was interrupted by the trap: collect the real exit code
    wait "$SUP"; code=$?
fi

# 75 = the ranks checkpointed and exited because of SIGTERM. A preempted job is
# requeued by Slurm itself; a job that hit its time limit is not, so ask for it.
if [ "$code" -eq 75 ]; then
    scontrol requeue "$SLURM_JOB_ID" || true
fi
exit "$code"
