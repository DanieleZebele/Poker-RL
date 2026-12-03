"""What a machine's memory was doing, written down while the fleet runs.

A machine that runs out of memory with no swap does not fail cleanly: the kernel
evicts the pages of running programs and reads them back over and over, and the
box stops answering for minutes or hours before the OOM killer acts. Its logs
just stop, mid-line, and say nothing about why. So a thread of the supervisor
(`poker-loop --sysmon-seconds`, `start_system_monitor`) reads `/proc` every few
seconds and appends one line to `<log-dir>/sysmon.log`: free memory, swap,
dirty pages, load, major page faults a second (the sign of that thrashing),
direct-reclaim stalls, the kernel's OOM-kill counter, how many processes are
stuck in uninterruptible sleep (`D`: a hung NFS mount looks like this), and, for
every process the supervisor launched, its memory summed over its whole tree
(the worker and its forked copies) with the iteration and stage its log last
reached. Below `LOW_MEMORY_FRACTION` free it samples every `FAST_SECONDS`, so the
last lines before a freeze are close together. When the OOM counter moves or a
process is stuck in `D`, the matching kernel messages (`dmesg`) are copied in.

Memory per tree is PSS, not RSS: the forked copies share most of their pages
with their parent copy-on-write, and RSS would count every shared page once per
copy. Every line is written with an open, append, fsync and close, so what was
written before a hard freeze has reached the NFS server; with `local_path` the
same lines also go to the machine's own disk, which survives a hung mount.

Pure Python, no torch, nothing here may raise into the supervisor.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pokerlab.rl.phases import MARKER_PREFIX, PROGRESS_PREFIX

SYSMON_FILENAME = "sysmon.log"
DEFAULT_SYSMON_SECONDS = 30.0
# Below this share of the RAM available, a line every FAST_SECONDS instead.
LOW_MEMORY_FRACTION = 0.15
FAST_SECONDS = 5.0
# Rolled to `<name>.1` past this size: ~70 days of lines at one every 30 s.
MAX_LOG_BYTES = 20_000_000
# How much of a worker's log is read to find its last iteration and stage.
LOG_TAIL_BYTES = 16_384
# Processes outside the supervisor's tree worth naming: the largest few, above
# a floor, so something else eating the machine shows up.
OTHER_PROCESSES = 3
OTHER_MIN_MB = 500
# Kernel messages worth copying: OOM kills and tasks blocked (hung I/O).
DMESG_PATTERN = re.compile(
    r"out of memory|oom-kill|oom_reaper|killed process|blocked for more than", re.IGNORECASE
)
DMESG_MAX_LINES = 20
# With processes stuck in D, dmesg is read at most this often.
DMESG_EVERY_SECONDS = 60.0

PAGE_KB = (os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096) // 1024
WORKER_PATTERN = re.compile(r"gen\d{4}-w(\d{2})")
ITER_PATTERN = re.compile(r"^iter\s+(\d+)", re.MULTILINE)
PHASE_PATTERN = re.compile(rf"^{re.escape(MARKER_PREFIX)}(\S+)", re.MULTILINE)
PROGRESS_PATTERN = re.compile(rf"^{re.escape(PROGRESS_PREFIX)}(\S+): (\d+)/(\d+)", re.MULTILINE)


@dataclass(frozen=True)
class ProcessInfo:
    pid: int
    ppid: int
    state: str
    comm: str
    rss_kb: int


def read_key_values(path: Path) -> dict[str, int]:
    """`/proc/meminfo` or `/proc/vmstat` as name -> integer (kB for meminfo)."""
    values: dict[str, int] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for line in text.splitlines():
        parts = line.replace(":", " ").split()
        if len(parts) >= 2:
            try:
                values[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return values


def read_load(proc: Path) -> float | None:
    try:
        return float((proc / "loadavg").read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return None


def parse_stat(text: str) -> ProcessInfo | None:
    """One `/proc/<pid>/stat` line. The name sits in parentheses and may itself
    contain spaces and parentheses, so the fields are counted from the last `)`."""
    try:
        head, _, tail = text.rpartition(")")
        pid_text, _, comm = head.partition(" (")
        rest = tail.split()
        return ProcessInfo(
            pid=int(pid_text),
            ppid=int(rest[1]),
            state=rest[0],
            comm=comm,
            rss_kb=int(rest[21]) * PAGE_KB,
        )
    except (ValueError, IndexError):
        return None


def read_processes(proc: Path) -> dict[int, ProcessInfo]:
    processes: dict[int, ProcessInfo] = {}
    try:
        entries = list(proc.iterdir())
    except OSError:
        return processes
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            info = parse_stat((entry / "stat").read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue  # gone between the listing and the read
        if info is not None:
            processes[info.pid] = info
    return processes


def subtrees(processes: dict[int, ProcessInfo], root: int) -> dict[int, list[int]]:
    """Every direct child of `root` -> the pids of its whole tree, itself first."""
    children: dict[int, list[int]] = {}
    for info in processes.values():
        children.setdefault(info.ppid, []).append(info.pid)
    trees: dict[int, list[int]] = {}
    for child in sorted(children.get(root, [])):
        tree, stack = [], [child]
        while stack:
            pid = stack.pop()
            tree.append(pid)
            stack.extend(children.get(pid, []))
        trees[child] = tree
    return trees


def pss_kb(proc: Path, pid: int) -> int | None:
    """The process's proportional share of its memory, or None if unreadable."""
    try:
        for line in (proc / str(pid) / "smaps_rollup").read_text(encoding="utf-8").splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def read_cmdline(proc: Path, pid: int) -> str:
    try:
        return (proc / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ").decode(
            "utf-8", errors="replace"
        )
    except OSError:
        return ""


def group_label(proc: Path, pid: int, comm: str) -> str:
    """`w01` for a worker of the loop, `arena` for a benchmark arena, `firme` for the
    signature backfill (`diversity.main`), else the name."""
    cmdline = read_cmdline(proc, pid)
    match = WORKER_PATTERN.search(cmdline)
    if match:
        return f"w{match.group(1)}"
    if "benchmark_arena" in cmdline:
        return "arena"
    if "pokerlab.rl.diversity" in cmdline:
        return "firme"
    return comm


def stage_from_tail(text: str) -> str:
    """Where a worker's log has got to: `it 900`, `it 900 evaluation`,
    `it 900 benchmark 120/500` -- a stage only if announced after the last
    iteration, a progress count only if it is the latest line of the three."""
    def last(pattern: re.Pattern[str]) -> re.Match[str] | None:
        found = None
        for found in pattern.finditer(text):
            pass
        return found

    iteration, phase, progress = last(ITER_PATTERN), last(PHASE_PATTERN), last(PROGRESS_PATTERN)
    iter_at = iteration.start() if iteration else -1
    phase_at = phase.start() if phase else -1
    parts = []
    if iteration:
        parts.append(f"it {iteration.group(1)}")
    if phase and phase_at > iter_at:
        parts.append(phase.group(1))
    if progress and progress.start() > max(iter_at, phase_at):
        parts.append(f"{progress.group(1)} {progress.group(2)}/{progress.group(3)}")
    return " ".join(parts)


def log_stage(proc: Path, pid: int) -> str:
    """The stage read off the tail of the file the process writes its output to."""
    try:
        target = os.readlink(proc / str(pid) / "fd" / "1")
    except OSError:
        return ""
    path = Path(target.removesuffix(" (deleted)"))
    if not path.is_absolute() or path.suffix != ".log":
        return ""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - LOG_TAIL_BYTES))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return stage_from_tail(text)


def gb(kb: float) -> str:
    return f"{kb / 1048576:.1f}"


def read_dmesg() -> list[str]:
    """The kernel ring buffer with ISO timestamps, or nothing where it cannot be read."""
    try:
        result = subprocess.run(
            ["dmesg", "--time-format", "iso"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return result.stdout.splitlines() if result.returncode == 0 else []


def append_lines(path: Path, lines: list[str], *, max_bytes: int = MAX_LOG_BYTES) -> None:
    """Append, fsync and close (so the lines reach an NFS server before a hard
    freeze), rolling the file to `<name>.1` once it is past `max_bytes`."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > max_bytes:
            path.replace(path.with_name(path.name + ".1"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write("".join(line + "\n" for line in lines))
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
    except OSError:
        pass


class SystemMonitor:
    """Samples the machine and writes a line per sample; see the module docstring."""

    def __init__(
        self,
        log_path: Path,
        *,
        seconds: float = DEFAULT_SYSMON_SECONDS,
        local_path: Path | None = None,
        proc: Path = Path("/proc"),
        root_pid: int | None = None,
        clock: Callable[[], float] = time.time,
        dmesg: Callable[[], list[str]] = read_dmesg,
        max_bytes: int = MAX_LOG_BYTES,
    ) -> None:
        self.log_path = Path(log_path)
        self.local_path = Path(local_path) if local_path is not None else None
        self.seconds = seconds
        self.proc = proc
        self.root_pid = os.getpid() if root_pid is None else root_pid
        self.clock = clock
        self.dmesg = dmesg
        self.max_bytes = max_bytes
        self.low_memory = False
        self._previous: tuple[float, dict[str, int]] | None = None
        self._last_dmesg_line = ""
        self._last_dmesg_read = float("-inf")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- one sample -------------------------------------------------------

    def header(self) -> str:
        meminfo = read_key_values(self.proc / "meminfo")
        return (
            f"=== monitor avviato {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.clock()))}: "
            f"supervisor pid {self.root_pid}, RAM {gb(meminfo.get('MemTotal', 0))} GB, "
            f"swap {gb(meminfo.get('SwapTotal', 0))} GB, {os.cpu_count()} core; "
            f"una riga ogni {self.seconds:g} s (ogni {min(self.seconds, FAST_SECONDS):g} s "
            f"sotto il {LOW_MEMORY_FRACTION:.0%} di memoria disponibile)"
        )

    def sample(self) -> list[str]:
        now = self.clock()
        meminfo = read_key_values(self.proc / "meminfo")
        vmstat = read_key_values(self.proc / "vmstat")
        counters = {
            "pgmajfault": vmstat.get("pgmajfault", 0),
            "allocstall": sum(v for k, v in vmstat.items() if k.startswith("allocstall")),
            "oom_kill": vmstat.get("oom_kill", 0),
        }
        rates = {"pgmajfault": None, "allocstall": None}
        oom_new = 0
        if self._previous is not None:
            then, before = self._previous
            elapsed = max(now - then, 1e-6)
            for key in rates:
                rates[key] = (counters[key] - before[key]) / elapsed
            oom_new = counters["oom_kill"] - before["oom_kill"]
        self._previous = (now, counters)

        total = meminfo.get("MemTotal", 0)
        available = meminfo.get("MemAvailable", 0)
        self.low_memory = total > 0 and available < LOW_MEMORY_FRACTION * total
        processes = read_processes(self.proc)
        stuck = sum(1 for info in processes.values() if info.state == "D")
        load = read_load(self.proc)

        fields = [
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            f"disponibile {gb(available)}/{gb(total)} GB",
            (
                f"swap usato {gb(meminfo.get('SwapTotal', 0) - meminfo.get('SwapFree', 0))}"
                f"/{gb(meminfo.get('SwapTotal', 0))} GB"
            ),
            f"sporca {gb(meminfo.get('Dirty', 0) + meminfo.get('Writeback', 0))} GB",
            f"carico {load:.1f}" if load is not None else "carico ?",
            "fault maggiori "
            + (f"{rates['pgmajfault']:.0f}/s" if rates["pgmajfault"] is not None else "-"),
            "stalli reclaim "
            + (f"{rates['allocstall']:.0f}/s" if rates["allocstall"] is not None else "-"),
            f"oom_kill {counters['oom_kill']}" + (f" (+{oom_new})" if oom_new > 0 else ""),
            f"processi in D {stuck}",
        ]
        tree_pids = {self.root_pid}
        for child, tree in subtrees(processes, self.root_pid).items():
            tree_pids.update(tree)
            info = processes[child]
            total_pss = sum(pss_kb(self.proc, pid) or 0 for pid in tree)
            stage = log_stage(self.proc, child)
            in_d = sum(1 for pid in tree if processes[pid].state == "D")
            fields.append(
                f"{group_label(self.proc, child, info.comm)}"
                + (f" {stage}" if stage else "")
                + f": {len(tree)} proc, pss {gb(total_pss)} GB"
                + (f", {in_d} in D" if in_d else "")
            )
        own = pss_kb(self.proc, self.root_pid)
        if own is not None:
            fields.append(f"supervisor pss {gb(own)} GB")
        others = sorted(
            (info for pid, info in processes.items() if pid not in tree_pids),
            key=lambda info: info.rss_kb,
            reverse=True,
        )
        named = [
            f"{info.comm} {info.pid} {gb(info.rss_kb)} GB"
            for info in others[:OTHER_PROCESSES]
            if info.rss_kb >= OTHER_MIN_MB * 1024
        ]
        if named:
            fields.append("altri (rss): " + ", ".join(named))

        lines = [" | ".join(fields)]
        if oom_new > 0 or (stuck and now - self._last_dmesg_read >= DMESG_EVERY_SECONDS):
            self._last_dmesg_read = now
            lines.extend(self.kernel_messages())
        return lines

    def kernel_messages(self) -> list[str]:
        """The OOM and hung-task lines of `dmesg` not yet copied, at most
        `DMESG_MAX_LINES` (the newest)."""
        try:
            matching = [line for line in self.dmesg() if DMESG_PATTERN.search(line)]
        except Exception:  # noqa: BLE001 - a diagnostic must not raise
            return []
        fresh = [line for line in matching if line > self._last_dmesg_line]
        if fresh:
            self._last_dmesg_line = fresh[-1]
        return [f"  dmesg: {line}" for line in fresh[-DMESG_MAX_LINES:]]

    # -- the thread ---------------------------------------------------------

    def write(self, lines: list[str]) -> None:
        if self.local_path is not None:
            append_lines(self.local_path, lines, max_bytes=self.max_bytes)
        append_lines(self.log_path, lines, max_bytes=self.max_bytes)

    def run(self) -> None:
        self.write([self.header()])
        while not self._stop.is_set():
            try:
                self.write(self.sample())
            except Exception as error:  # noqa: BLE001 - never take the supervisor down
                self.write([f"monitor: lettura fallita ({type(error).__name__}: {error})"])
            wait = min(self.seconds, FAST_SECONDS) if self.low_memory else self.seconds
            self._stop.wait(wait)

    def start(self) -> SystemMonitor:
        self._thread = threading.Thread(target=self.run, name="sysmon", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)


def start_system_monitor(
    log_dir: Path, seconds: float, *, local_path: Path | None = None
) -> SystemMonitor | None:
    """The supervisor's monitor, writing `<log_dir>/sysmon.log`; None when off
    (`seconds <= 0`) or where there is no `/proc` to read."""
    if seconds <= 0 or not Path("/proc/meminfo").exists():
        return None
    return SystemMonitor(
        Path(log_dir) / SYSMON_FILENAME, seconds=seconds, local_path=local_path
    ).start()
