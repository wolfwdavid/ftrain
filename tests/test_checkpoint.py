import json
import os

import pytest
import torch

from ftrain import checkpoint


def state(v: float) -> dict:
    return {"model": {"w": torch.full((1000,), v)}, "rng": [torch.get_rng_state()]}


def save(d, step):
    return checkpoint.save(d, step, state(float(step)), {"epoch": 0, "batch": step}, keep=3)


def loaded_step(d):
    st, manifest, skipped = checkpoint.load_latest(d)
    assert st is None or st["model"]["w"][0].item() == manifest["step"]  # payload matches its manifest
    return (manifest or {}).get("step"), skipped


def test_roundtrip_and_keep_last_n(tmp_path):
    for step in range(1, 6):
        save(tmp_path, step)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"ckpt-{s:08d}.{ext}" for s in (3, 4, 5) for ext in ("json", "pt")]
    assert loaded_step(tmp_path) == (5, [])
    assert json.loads((tmp_path / "ckpt-00000005.json").read_text())["fields"] == ["model", "rng"]


@pytest.mark.parametrize("fail_on_replace", [1, 2])  # 1 = payload rename, 2 = manifest rename
def test_crash_mid_write_never_exposes_a_partial_checkpoint(tmp_path, monkeypatch, fail_on_replace):
    save(tmp_path, 1)
    real_replace, calls = os.replace, []

    def dying_replace(src, dst):
        calls.append(dst)
        if len(calls) == fail_on_replace:
            raise OSError("simulated crash before rename")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", dying_replace)
    with pytest.raises(OSError):
        save(tmp_path, 2)
    monkeypatch.undo()
    # The interrupted checkpoint was never committed (no manifest), so resume ignores it.
    assert not (tmp_path / "ckpt-00000002.json").exists()
    assert loaded_step(tmp_path) == (1, [])
    save(tmp_path, 3)  # the next successful save sweeps the debris
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"ckpt-{s:08d}.{ext}" for s in (1, 3) for ext in ("json", "pt")]


def truncate(p):
    p.write_bytes(p.read_bytes()[: p.stat().st_size // 2])


def flip_one_bit(p):
    data = bytearray(p.read_bytes())
    data[len(data) // 2] ^= 0x01
    p.write_bytes(bytes(data))


@pytest.mark.parametrize("damage,target", [
    (truncate, "ckpt-00000003.pt"),        # torn write
    (flip_one_bit, "ckpt-00000003.pt"),    # silent corruption, same size
    (lambda p: p.unlink(), "ckpt-00000003.pt"),
    (truncate, "ckpt-00000003.json"),      # unreadable manifest
])
def test_corrupt_newest_checkpoint_falls_back_to_previous(tmp_path, damage, target):
    for step in (1, 2, 3):
        save(tmp_path, step)
    damage(tmp_path / target)
    step, skipped = loaded_step(tmp_path)
    assert step == 2
    assert [s["file"] for s in skipped] == ["ckpt-00000003.json"]


def test_all_corrupt_or_empty_means_start_from_scratch(tmp_path):
    assert checkpoint.load_latest(tmp_path / "missing") == (None, None, [])
    save(tmp_path, 1)
    truncate(tmp_path / "ckpt-00000001.pt")
    step, skipped = loaded_step(tmp_path)
    assert step is None and len(skipped) == 1
