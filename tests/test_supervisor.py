"""Supervisor logic against a fake worker (no torch), so each case runs in about a second."""
import sys
import threading

import pytest

from ftrain.common import EXIT_PREEMPTED, read_events
from ftrain.supervisor import supervise

WORKER = '''
import os, pathlib, signal, sys, time
mode, run = sys.argv[1], pathlib.Path(sys.argv[2])
rank, attempt = os.environ["RANK"], int(os.environ["FT_ATTEMPT"])
signal.signal(signal.SIGTERM, lambda *_: sys.exit(75))
faulty = rank == "1" and (attempt == 0 or mode == "always_crash")
for step in range(1, 21):
    (run / "hb" / f"rank{rank}").write_text(str(step))
    time.sleep(0.02)
    if step == 5 and faulty and "crash" in mode:
        os._exit(3)
    if step == 5 and (mode == "preempt" or (faulty and mode == "hang")):
        time.sleep(600)
'''


def run(tmp_path, mode, **kw):
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    code = supervise([sys.executable, str(script), mode, str(tmp_path)], tmp_path, world=2,
                     backoff=0.2, **kw)
    events = read_events(tmp_path / "events.jsonl")
    return code, events, [e["reason"] for e in events if e["event"] == "attempt_end"]


def test_clean_run_is_not_restarted(tmp_path):
    code, _, reasons = run(tmp_path, "ok")
    assert (code, reasons) == (0, ["done"])


def test_crashed_rank_triggers_one_relaunch(tmp_path):
    code, events, reasons = run(tmp_path, "crash")
    assert (code, reasons) == (0, ["crash", "done"])
    end = next(e for e in events if e["event"] == "attempt_end")
    assert end["exit_codes"][1] == 3 and end["last_step"] >= 5


def test_hung_rank_is_detected_by_heartbeat_timeout_and_survivors_torn_down(tmp_path):
    code, events, reasons = run(tmp_path, "hang", hb_timeout=0.5)
    assert (code, reasons) == (0, ["hang", "done"])
    end = next(e for e in events if e["event"] == "attempt_end")
    assert end["stale_ranks"] == [1]
    # supervise() waits on every process it started, so returning at all means the
    # hung rank (sleeping 600 s) was killed rather than left behind.


def test_retries_are_bounded_and_back_off(tmp_path):
    code, events, reasons = run(tmp_path, "always_crash", max_restarts=3)
    assert (code, reasons) == (1, ["crash"] * 4)
    assert events[-1]["event"] == "gave_up"
    ends = [e["t"] for e in events if e["event"] == "attempt_end"]
    launches = [e["t"] for e in events if e["event"] == "launch"]
    gaps = [launch - end for end, launch in zip(ends, launches[1:])]
    assert gaps[0] >= 0.2 and gaps[1] >= 0.4 and gaps[2] >= 0.8  # 0.2 * 2**n


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot deliver SIGTERM to a process")
def test_preemption_is_forwarded_and_reported_with_distinct_exit_code(tmp_path):
    preempt = threading.Event()
    threading.Timer(0.5, preempt.set).start()
    code, events, reasons = run(tmp_path, "preempt", preempt=preempt, grace=5)
    assert (code, reasons) == (EXIT_PREEMPTED, ["preempted"])
    end = events[-1]
    assert end["clean"] and end["exit_codes"] == [75, 75]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot deliver SIGTERM to a process")
def test_rank_that_ignores_sigterm_is_killed_when_grace_expires(tmp_path):
    preempt = threading.Event()
    threading.Timer(0.5, preempt.set).start()
    script = tmp_path / "stubborn.py"
    script.write_text(WORKER.replace("lambda *_: sys.exit(75)", "signal.SIG_IGN"))
    code = supervise([sys.executable, str(script), "preempt", str(tmp_path)], tmp_path, world=2,
                     preempt=preempt, grace=0.5)
    end = read_events(tmp_path / "events.jsonl")[-1]
    assert code == EXIT_PREEMPTED and end["clean"] is False and end["exit_codes"] == [None, None]
