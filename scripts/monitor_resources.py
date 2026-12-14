"""Observe Windows resources in a separate terminal without controlling other processes."""

import argparse
import ctypes
from datetime import datetime
import math
from pathlib import Path
import shutil
import sys
import time

import psutil


GIB = 1024**3
DISK_FLOOR = 256 * 1024**2  # Graph writer's existing per-batch reserve.


class _PerformanceInfo(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        *((field, ctypes.c_size_t) for field in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
            "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize",
        )),
        ("HandleCount", ctypes.c_uint32), ("ProcessCount", ctypes.c_uint32), ("ThreadCount", ctypes.c_uint32),
    ]


def _commit():
    if sys.platform != "win32":
        return None
    get_info = ctypes.WinDLL("kernel32").K32GetPerformanceInfo
    get_info.argtypes = [ctypes.POINTER(_PerformanceInfo), ctypes.c_uint32]
    get_info.restype = ctypes.c_int
    info = _PerformanceInfo()
    info.cb = ctypes.sizeof(info)
    if not get_info(ctypes.byref(info), info.cb) or not info.PageSize:
        return None
    return info.CommitTotal * info.PageSize, info.CommitLimit * info.PageSize


def _read(query):
    try:
        return query()
    except (OSError, AttributeError, psutil.Error):
        return None


def _level(warning, critical):
    return "CRITICAL" if critical else "WARNING" if warning else "NORMAL"


def _report(memory, commit, free):
    ram = charge = disk = "UNKNOWN"
    ready = []
    if memory is not None and memory.total > 0 and 0 <= memory.available <= memory.total:
        available = memory.available
        used = 100 * (memory.total - available) / memory.total
        level = _level(available < 3 * GIB, available < 2 * GIB)
        ram = f"{level} available={available/GIB:.2f} GiB total={memory.total/GIB:.2f} GiB used={used:.2f}%"
        ready.append(available >= 4 * GIB)
    if commit is not None and commit[0] >= 0 and commit[1] > 0:
        current, limit = commit
        level = _level(100 * current > 85 * limit, 100 * current > 95 * limit)
        charge = f"{level} charge={current/GIB:.2f} GiB limit={limit/GIB:.2f} GiB used={100*current/limit:.2f}%"
        ready.append(100 * current <= 80 * limit)
    if free is not None and free >= 0:
        level = _level(free < 8 * GIB, free < DISK_FLOOR)
        disk = f"{level} free={free/GIB:.2f} GiB"
        ready.append(free >= 8 * GIB)
    startup = "NOT_MET" if not all(ready) else "MET" if len(ready) == 3 else "UNKNOWN"
    return f"RAM {ram} | COMMIT {charge} | DISK {disk} | startup_guidance={startup}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Default: repeat until Ctrl+C. Startup guidance: RAM available >=4 GiB, system commit <=80%, "
               "disk free >=8 GiB. WARNING/CRITICAL: RAM below 3/2 GiB, commit above 85/95%, "
               "disk below 8 GiB/256 MiB. Operational guidance only, not verified production requirements. "
               "UNKNOWN means unavailable. No log files or automatic intervention.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", dest="count", action="store_const", const=1, help="Print one sample and exit")
    mode.add_argument("--count", type=int, help="Stop after this many samples")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between samples (default 5)")
    parser.add_argument("--path", type=Path, default=Path.cwd(), help="Existing directory on the volume (default cwd)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be finite and positive")
    if args.count is not None and args.count < 1:
        parser.error("--count must be positive")
    if not args.path.is_dir():
        parser.error("--path must be an existing directory")
    try:
        remaining = args.count
        while True:
            timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            report = _report(_read(psutil.virtual_memory), _read(_commit),
                             _read(lambda: shutil.disk_usage(args.path).free))
            print(timestamp, report, flush=True)
            if remaining == 1:
                return 0
            if remaining is not None:
                remaining -= 1
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("Monitor stopped.", file=sys.stderr)
        return 130
    except OverflowError:
        parser.error("--interval exceeds the system timer range")


if __name__ == "__main__":
    if sys.platform == "win32":
        # A terminal launcher can pass down its ignore-Ctrl+C flag.
        ctypes.WinDLL("kernel32").SetConsoleCtrlHandler(None, False)
    sys.exit(main())
