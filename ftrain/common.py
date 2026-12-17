"""Shared by the supervisor (no torch import) and the training workers."""
import json
import os
import time
from pathlib import Path

EXIT_PREEMPTED = 75  # EX_TEMPFAIL: "checkpointed on SIGTERM, requeue me"


def log_event(path: Path, event: str, **fields) -> None:
    """Append one JSON line. A single small O_APPEND write does not interleave."""
    with open(path, "a") as f:
        f.write(json.dumps({"t": time.time(), "event": event, **fields}) + "\n")


def read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def beat(path: Path, step: int) -> None:
    """Heartbeat: file mtime says 'alive', content says how far the rank got."""
    tmp = path.with_name("." + path.name)
    tmp.write_text(str(step))
    os.replace(tmp, path)


def last_step(hb_dir: Path) -> int | None:
    """Highest step any rank reported, or None if no rank got as far as a heartbeat."""
    steps = []
    for p in Path(hb_dir).glob("rank*"):
        try:
            steps.append(int(p.read_text()))
        except FileNotFoundError:  # removed by a relaunch between glob and read
            pass
    return max(steps, default=None)
