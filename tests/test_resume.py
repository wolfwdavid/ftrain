"""End to end on a tiny real DDP job: crash it, let the supervisor relaunch it,
and require the final weights to equal an uninterrupted run bit for bit."""
import json
import sys

from ftrain.common import read_events
from ftrain.supervisor import supervise

TINY = ["--steps", "24", "--ckpt-every", "5", "--hidden", "32", "--batch", "256"]  # 8 steps per epoch


def train(run_dir, monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cmd = [sys.executable, "-m", "ftrain.train", "--run-dir", str(run_dir), *TINY]
    # 3 ranks, not 2: with two, the all-reduce is a single commutative add and
    # cannot expose a summation-order difference between fresh and resumed processes.
    assert supervise(cmd, run_dir, world=3, backoff=0.1) == 0
    return json.loads((run_dir / "final.json").read_text())["sha256"], read_events(run_dir / "events.jsonl")


def test_resume_after_crash_is_bit_identical_to_uninterrupted_run(tmp_path, monkeypatch):
    reference, _ = train(tmp_path / "reference", monkeypatch)
    resumed, events = train(tmp_path / "crashed", monkeypatch, FT_CRASH_AT="13")
    assert [e["reason"] for e in events if e["event"] == "attempt_end"] == ["crash", "done"]
    assert [e["step"] for e in events if e["event"] == "resumed"] == [0, 10]  # lost steps 11-13
    assert resumed == reference

    # Negative control: the comparison can fail. Drop the RNG state on resume and
    # the dropout masks after step 10 differ, so the weights must too.
    ablated, _ = train(tmp_path / "ablated", monkeypatch, FT_CRASH_AT="13", FT_ABLATE="rng")
    assert ablated != reference
