"""Ablation: what does exact resume need?

For each item, crash a small job mid-run, resume from the checkpoint with that
one thing left out (a checkpoint field not restored, or the DDP warm-up pass
skipped), and compare the final weights with an uninterrupted run. Writes
results/ablation.json.
"""
import argparse
import json
from pathlib import Path

from .chaos import run_job, weight_diff

OMIT = [None, "optimizer", "scheduler", "scaler", "rng", "data_position", "ddp_warmup"]
WORLD, CRASH_AT = 3, 70  # 3 ranks: with 2, summation order cannot matter
TRAIN_ARGS = ["--steps", "120", "--ckpt-every", "20", "--hidden", "128"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", default="/tmp/tml-ft-runs")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    work = Path(a.work)
    reference = run_job(work / "ablate-reference", WORLD, TRAIN_ARGS)
    rows = []
    for field in OMIT:
        run_dir = work / f"ablate-{field or 'nothing'}"
        r = run_job(run_dir, WORLD, TRAIN_ARGS, env={"FT_CRASH_AT": str(CRASH_AT), "FT_ABLATE": field or ""})
        row = {"omitted_on_resume": field, "bit_identical": r["sha256"] == reference["sha256"]}
        if not row["bit_identical"]:
            row |= weight_diff(work / "ablate-reference" / "final.pt", run_dir / "final.pt")
        rows.append(row)
        print(row, flush=True)
    report = {"config": {"world": WORLD, "crash_at_step": CRASH_AT, "train_args": TRAIN_ARGS}, "rows": rows}
    (Path(a.out) / "ablation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
