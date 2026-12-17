"""Atomic, checksummed checkpoints.

A checkpoint is two files: `ckpt-<step>.pt` (payload) and `ckpt-<step>.json`
(manifest). The manifest is written last and is the commit record: a payload
without a manifest, or one whose bytes do not match the manifest's size and
SHA-256, does not exist as far as resume is concerned.
"""
import hashlib
import io
import json
import os
from pathlib import Path

import torch


def write_atomic(path: Path, data: bytes) -> None:
    """Readers see the old file or the complete new one, never a partial write."""
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())  # data on disk before the name points at it
    os.replace(tmp, path)
    if os.name != "nt":  # fsync the directory so the rename itself survives power loss
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def manifests(ckpt_dir: Path) -> list[Path]:
    """Committed checkpoints, newest first (zero-padded step sorts lexically)."""
    return sorted(Path(ckpt_dir).glob("ckpt-*.json"), reverse=True)


def save(ckpt_dir: Path, step: int, state: dict, meta: dict, keep: int = 3) -> Path:
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(state, buf)
    payload = buf.getvalue()
    name = f"ckpt-{step:08d}"
    write_atomic(ckpt_dir / f"{name}.pt", payload)
    manifest = {
        "step": step,
        **meta,
        "fields": sorted(state),
        "payload": f"{name}.pt",
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    path = ckpt_dir / f"{name}.json"
    write_atomic(path, json.dumps(manifest, indent=1).encode())
    prune(ckpt_dir, keep)
    return path


def prune(ckpt_dir: Path, keep: int) -> None:
    """Keep the newest `keep` committed checkpoints; drop the rest and any orphans."""
    kept = manifests(ckpt_dir)[:keep]
    wanted = {m.name for m in kept} | {m.with_suffix(".pt").name for m in kept}
    for manifest in manifests(ckpt_dir)[keep:]:
        manifest.unlink()  # manifest first: never leave one pointing at nothing
    for p in ckpt_dir.iterdir():  # uncommitted payloads and leftover temp files
        if p.name not in wanted:
            p.unlink(missing_ok=True)


def load_latest(ckpt_dir: Path) -> tuple[dict | None, dict | None, list[dict]]:
    """Return (state, manifest, skipped) for the newest checkpoint that verifies."""
    skipped = []
    for path in manifests(ckpt_dir):
        try:
            manifest = json.loads(path.read_text())
            payload = (path.parent / manifest["payload"]).read_bytes()
            if len(payload) != manifest["size"]:
                raise ValueError(f"size {len(payload)} != manifest {manifest['size']}")
            if hashlib.sha256(payload).hexdigest() != manifest["sha256"]:
                raise ValueError("sha256 mismatch")
            return torch.load(io.BytesIO(payload), weights_only=True), manifest, skipped
        except Exception as e:  # any failure to read or verify means "not a checkpoint"
            skipped.append({"file": path.name, "error": f"{type(e).__name__}: {e}"})
    return None, None, skipped
