"""The supervisor's system monitor (`rl/sysmon.py`), on a fake `/proc`."""
from __future__ import annotations

import os
import sys

import pytest

from pokerlab.rl import sysmon
from pokerlab.rl.sysmon import (
    SystemMonitor,
    append_lines,
    parse_stat,
    stage_from_tail,
    subtrees,
)


def stat_line(pid: int, comm: str, state: str, ppid: int, rss_kb: int) -> str:
    rest = [state, str(ppid)] + ["0"] * 19 + [str(rss_kb // sysmon.PAGE_KB)] + ["0"] * 5
    return f"{pid} ({comm}) " + " ".join(rest)


def add_process(proc, pid, *, comm, ppid, state="S", rss_kb=1024, pss=None, cmdline="", log=None):
    directory = proc / str(pid)
    directory.mkdir(parents=True)
    (directory / "stat").write_text(stat_line(pid, comm, state, ppid, rss_kb))
    (directory / "cmdline").write_bytes(cmdline.replace(" ", "\0").encode())
    if pss is not None:
        (directory / "smaps_rollup").write_text(f"Rss: {rss_kb} kB\nPss: {pss} kB\n")
    if log is not None:
        (directory / "fd").mkdir()
        os.symlink(log, directory / "fd" / "1")


def write_machine(proc, *, available_kb, oom_kill=0, pgmajfault=0):
    proc.mkdir(exist_ok=True)
    (proc / "meminfo").write_text(
        f"MemTotal: 10485760 kB\nMemAvailable: {available_kb} kB\n"
        "SwapTotal: 0 kB\nSwapFree: 0 kB\nDirty: 1024 kB\nWriteback: 0 kB\n"
    )
    (proc / "vmstat").write_text(
        f"pgmajfault {pgmajfault}\nallocstall_normal 0\nallocstall_movable 0\noom_kill {oom_kill}\n"
    )
    (proc / "loadavg").write_text("31.20 30.00 29.00 4/900 12345\n")


@pytest.fixture
def machine(tmp_path):
    proc = tmp_path / "proc"
    write_machine(proc, available_kb=5242880)
    log = tmp_path / "gen0027-w01.log"
    log.write_text("iter  733  reward ...\niter  734  reward ...\nphase: evaluation\n")
    add_process(proc, 100, comm="poker-loop", ppid=1, pss=300_000)
    add_process(
        proc, 200, comm="python", ppid=100, pss=2_000_000, log=str(log),
        cmdline="python -m pokerlab.rl.train --checkpoint work/agent-gen0027-w01.pt",
    )
    add_process(proc, 201, comm="python", ppid=200, state="D", pss=1_000_000)
    add_process(proc, 202, comm="python", ppid=201, pss=1_000_000)
    add_process(proc, 300, comm="chrome", ppid=1, rss_kb=2_097_152)
    add_process(proc, 301, comm="sshd", ppid=1, rss_kb=4096)
    return proc


def test_a_stat_line_is_read_whatever_the_process_name_holds():
    info = parse_stat(stat_line(42, "a (weird) name", "D", 7, 8192))
    assert (info.pid, info.ppid, info.state, info.comm, info.rss_kb) == (42, 7, "D", "a (weird) name", 8192)
    assert parse_stat("garbage") is None


def test_each_child_of_the_supervisor_is_one_tree_with_its_forks(machine):
    processes = sysmon.read_processes(machine)
    assert subtrees(processes, 100) == {200: [200, 201, 202]}


def test_the_stage_is_the_latest_of_iteration_phase_and_progress():
    assert stage_from_tail("iter 3\niter 4\n") == "it 4"
    assert stage_from_tail("iter 4\nphase: evaluation\n") == "it 4 evaluation"
    assert stage_from_tail("phase: evaluation\niter 5\n") == "it 5"
    assert stage_from_tail(
        "iter 9\nphase: benchmark\navanzamento benchmark: 120/500 (24%), x\n"
    ) == "it 9 benchmark benchmark 120/500"
    assert stage_from_tail("") == ""


def test_a_line_names_memory_each_worker_tree_and_the_outsiders(machine, tmp_path):
    monitor = SystemMonitor(tmp_path / "sysmon.log", proc=machine, root_pid=100, clock=lambda: 1000.0)
    [line] = monitor.sample()
    assert "disponibile 5.0/10.0 GB" in line
    assert "processi in D 1" in line
    assert "w01 it 734 evaluation: 3 proc, pss 3.8 GB, 1 in D" in line
    assert "supervisor pss 0.3 GB" in line
    assert "altri (rss): chrome 300 2.0 GB" in line
    assert "sshd" not in line  # under the floor
    assert "fault maggiori -" in line  # no rate on the first sample


def test_low_memory_makes_the_monitor_sample_faster(machine, tmp_path):
    monitor = SystemMonitor(tmp_path / "sysmon.log", proc=machine, root_pid=100)
    monitor.sample()
    assert not monitor.low_memory
    write_machine(machine, available_kb=1048576)
    monitor.sample()
    assert monitor.low_memory


def test_an_oom_kill_copies_the_new_kernel_messages_once(machine, tmp_path):
    kernel = [
        "2026-11-27T15:00:00,000000+01:00 eth0: link up",
        "2026-11-27T15:03:00,000000+01:00 Out of memory: Killed process 201 (python)",
    ]
    times = iter([1000.0, 1010.0, 1020.0])
    monitor = SystemMonitor(
        tmp_path / "sysmon.log", proc=machine, root_pid=100,
        clock=lambda: next(times), dmesg=lambda: kernel,
    )
    monitor.sample()  # one process in D: reads dmesg on the first sample
    write_machine(machine, available_kb=5242880, oom_kill=1, pgmajfault=500)
    lines = monitor.sample()
    assert "oom_kill 1 (+1)" in lines[0]
    assert "fault maggiori 50/s" in lines[0]
    assert lines[1:] == []  # already copied on the first sample
    kernel.append("2026-11-27T15:04:00,000000+01:00 oom-kill:constraint=CONSTRAINT_NONE")
    write_machine(machine, available_kb=5242880, oom_kill=2, pgmajfault=500)
    lines = monitor.sample()
    assert lines[1:] == ["  dmesg: 2026-11-27T15:04:00,000000+01:00 oom-kill:constraint=CONSTRAINT_NONE"]


def test_the_first_reading_copies_the_kernel_messages_already_there(machine, tmp_path):
    monitor = SystemMonitor(
        tmp_path / "sysmon.log", proc=machine, root_pid=100,
        dmesg=lambda: ["2026-11-27T15:03:00,0+01:00 task python:201 blocked for more than 120 seconds."],
    )
    lines = monitor.sample()
    assert lines[1] == "  dmesg: 2026-11-27T15:03:00,0+01:00 task python:201 blocked for more than 120 seconds."


def test_the_log_is_appended_and_rolled_past_its_size(tmp_path):
    path = tmp_path / "logs" / "sysmon.log"
    append_lines(path, ["a" * 50], max_bytes=100)
    append_lines(path, ["b" * 50], max_bytes=100)
    assert path.read_text() == "a" * 50 + "\n" + "b" * 50 + "\n"
    append_lines(path, ["c"], max_bytes=100)
    assert path.read_text() == "c\n"
    assert (tmp_path / "logs" / "sysmon.log.1").read_text().startswith("a")


def test_the_thread_writes_a_header_and_lines_to_both_files_and_stops(machine, tmp_path):
    shared, local = tmp_path / "shared" / "sysmon.log", tmp_path / "local.log"
    monitor = SystemMonitor(shared, local_path=local, seconds=0.01, proc=machine, root_pid=100)
    monitor.start()
    try:
        for _ in range(200):
            if shared.exists() and len(shared.read_text().splitlines()) >= 3:
                break
            monitor._stop.wait(0.01)
    finally:
        monitor.stop()
    lines = shared.read_text().splitlines()
    assert lines[0].startswith("=== monitor avviato")
    assert "supervisor pid 100" in lines[0]
    assert len(lines) >= 3
    assert local.read_text().splitlines()[0] == lines[0]


def test_a_reading_that_fails_is_written_down_and_the_thread_goes_on(tmp_path, monkeypatch):
    monitor = SystemMonitor(tmp_path / "sysmon.log", seconds=0.01, proc=tmp_path / "missing", root_pid=1)
    calls = []

    def broken():
        calls.append(1)
        raise RuntimeError("boom")

    monkeypatch.setattr(monitor, "sample", broken)
    monitor.start()
    try:
        for _ in range(200):
            if len(calls) >= 2:
                break
            monitor._stop.wait(0.01)
    finally:
        monitor.stop()
    assert len(calls) >= 2
    assert "monitor: lettura fallita (RuntimeError: boom)" in (tmp_path / "sysmon.log").read_text()


def test_switched_off_there_is_no_monitor(tmp_path):
    assert sysmon.start_system_monitor(tmp_path, 0) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the real /proc")
def test_a_reading_of_this_machine_sees_this_process_tree(tmp_path):
    monitor = SystemMonitor(tmp_path / "sysmon.log", root_pid=os.getppid())
    [line, *_] = monitor.sample()
    assert "disponibile" in line and "processi in D" in line


def test_the_monitor_does_not_import_torch():
    import subprocess

    code = "import sys, pokerlab.rl.sysmon; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
