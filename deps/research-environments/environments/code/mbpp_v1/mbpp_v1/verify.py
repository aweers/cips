# /// script
# dependencies = []
# ///
"""Run MBPP assertions in an isolated worker process."""

import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

WORKER_GRACE_SECONDS = 2.0
WORKER_ATTEMPTS = 2

sys.set_int_max_str_digits(0)

COMMON_IMPORTS = """\
import bisect
import collections
import functools
import heapq
import itertools
import math
import random
import re
import statistics
import string
import sys
from bisect import *
from collections import *
from functools import *
from heapq import *
from itertools import *
from math import *
from typing import *
sys.setrecursionlimit(50000)
"""

CANDIDATE_RUNNER = r"""
import ctypes
import errno
import json
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

sys.set_int_max_str_digits(0)

solution_path = sys.argv[1]
setup = sys.argv[2]
timeout = float(sys.argv[3])
memory_bytes = int(sys.argv[4]) * 1024 * 1024
max_output_bytes = int(sys.argv[5])
common_imports = sys.argv[6]
sandbox_backend = sys.argv[7]

LANDLOCK_CREATE_RULESET = 444
LANDLOCK_ADD_RULE = 445
LANDLOCK_RESTRICT_SELF = 446
LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1
LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 4
LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 5
LANDLOCK_ACCESS_FS_MAKE_CHAR = 1 << 6
LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 7
LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 8
LANDLOCK_ACCESS_FS_MAKE_SOCK = 1 << 9
LANDLOCK_ACCESS_FS_MAKE_FIFO = 1 << 10
LANDLOCK_ACCESS_FS_MAKE_BLOCK = 1 << 11
LANDLOCK_ACCESS_FS_MAKE_SYM = 1 << 12
LANDLOCK_ACCESS_FS_REFER = 1 << 13
LANDLOCK_ACCESS_FS_TRUNCATE = 1 << 14
PR_SET_NO_NEW_PRIVS = 38


class LandlockRulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class LandlockPathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def checked_syscall(number, *args):
    ctypes.set_errno(0)
    result = ctypes.CDLL(None, use_errno=True).syscall(number, *args)
    if result < 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
    return result


def landlock_read_paths():
    candidates = {
        Path(sys.prefix).resolve(),
        Path(sys.base_prefix).resolve(),
        Path("/usr"),
        Path("/lib"),
        Path("/lib64"),
        Path("/dev/urandom"),
        Path("/etc/ld.so.cache"),
    }
    return sorted((path for path in candidates if path.exists()), key=str)


def restrict_filesystem():
    abi = checked_syscall(
        LANDLOCK_CREATE_RULESET,
        0,
        0,
        LANDLOCK_CREATE_RULESET_VERSION,
    )
    handled_access = (
        LANDLOCK_ACCESS_FS_WRITE_FILE
        | LANDLOCK_ACCESS_FS_READ_FILE
        | LANDLOCK_ACCESS_FS_READ_DIR
        | LANDLOCK_ACCESS_FS_REMOVE_DIR
        | LANDLOCK_ACCESS_FS_REMOVE_FILE
        | LANDLOCK_ACCESS_FS_MAKE_CHAR
        | LANDLOCK_ACCESS_FS_MAKE_DIR
        | LANDLOCK_ACCESS_FS_MAKE_REG
        | LANDLOCK_ACCESS_FS_MAKE_SOCK
        | LANDLOCK_ACCESS_FS_MAKE_FIFO
        | LANDLOCK_ACCESS_FS_MAKE_BLOCK
        | LANDLOCK_ACCESS_FS_MAKE_SYM
    )
    if abi >= 2:
        handled_access |= LANDLOCK_ACCESS_FS_REFER
    if abi >= 3:
        handled_access |= LANDLOCK_ACCESS_FS_TRUNCATE

    ruleset_attr = LandlockRulesetAttr(handled_access_fs=handled_access)
    ruleset_fd = checked_syscall(
        LANDLOCK_CREATE_RULESET,
        ctypes.byref(ruleset_attr),
        ctypes.sizeof(ruleset_attr),
        0,
    )
    try:
        for path in landlock_read_paths():
            path_fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                allowed_access = LANDLOCK_ACCESS_FS_READ_FILE
                if path.is_dir():
                    allowed_access |= LANDLOCK_ACCESS_FS_READ_DIR
                path_attr = LandlockPathBeneathAttr(
                    allowed_access=allowed_access,
                    parent_fd=path_fd,
                )
                checked_syscall(
                    LANDLOCK_ADD_RULE,
                    ruleset_fd,
                    LANDLOCK_RULE_PATH_BENEATH,
                    ctypes.byref(path_attr),
                    0,
                )
            finally:
                os.close(path_fd)

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            error_number = ctypes.get_errno()
            raise OSError(error_number, os.strerror(error_number))
        checked_syscall(LANDLOCK_RESTRICT_SELF, ruleset_fd, 0)
    finally:
        os.close(ruleset_fd)


def seccomp_prelude():
    return r'''\
import ctypes as _ctypes
import errno as _errno

_seccomp = _ctypes.CDLL("libseccomp.so.2", use_errno=True)
_seccomp.seccomp_init.argtypes = [_ctypes.c_uint32]
_seccomp.seccomp_init.restype = _ctypes.c_void_p
_seccomp.seccomp_syscall_resolve_name.argtypes = [_ctypes.c_char_p]
_seccomp.seccomp_syscall_resolve_name.restype = _ctypes.c_int
_seccomp.seccomp_rule_add.argtypes = [_ctypes.c_void_p, _ctypes.c_uint32, _ctypes.c_int, _ctypes.c_uint]
_seccomp.seccomp_rule_add.restype = _ctypes.c_int
_seccomp.seccomp_load.argtypes = [_ctypes.c_void_p]
_seccomp.seccomp_load.restype = _ctypes.c_int
_seccomp.seccomp_release.argtypes = [_ctypes.c_void_p]

_SCMP_ACT_ALLOW = 0x7FFF0000
_SCMP_ACT_ERRNO = 0x00050000 | _errno.EPERM
_context = _seccomp.seccomp_init(_SCMP_ACT_ALLOW)
if not _context:
    raise RuntimeError("seccomp_init failed")
try:
    for _name in (
        b"socket", b"socketpair", b"clone", b"clone3", b"fork", b"vfork",
        b"execve", b"execveat", b"kill", b"tkill", b"tgkill", b"ptrace",
        b"process_vm_readv", b"process_vm_writev", b"pidfd_open", b"pidfd_getfd",
        b"pidfd_send_signal", b"unshare", b"setns", b"mount", b"umount2",
        b"pivot_root", b"chroot", b"bpf", b"perf_event_open", b"keyctl",
        b"add_key", b"request_key", b"userfaultfd", b"io_uring_setup",
        b"open_by_handle_at", b"name_to_handle_at",
    ):
        _syscall = _seccomp.seccomp_syscall_resolve_name(_name)
        if _syscall >= 0 and _seccomp.seccomp_rule_add(_context, _SCMP_ACT_ERRNO, _syscall, 0) != 0:
            raise RuntimeError(f"failed to restrict syscall {_name.decode()}")
    if _seccomp.seccomp_load(_context) != 0:
        raise RuntimeError("seccomp_load failed")
finally:
    _seccomp.seccomp_release(_context)
del _context, _name, _seccomp, _syscall
'''


def resource_prelude():
    cpu_seconds = max(1, int(timeout + 0.999))
    limits = (
        (resource.RLIMIT_AS, memory_bytes),
        (resource.RLIMIT_CPU, cpu_seconds),
        (resource.RLIMIT_FSIZE, max_output_bytes),
        (resource.RLIMIT_NOFILE, 32),
        (resource.RLIMIT_NPROC, 0),
        (resource.RLIMIT_CORE, 0),
    )
    lines = ["import resource"]
    for limit, value in limits:
        lines.append(f"resource.setrlimit({limit}, ({value}, {value}))")
    return "\n".join(lines) + "\n"


def run_test(test):
    solution = open(solution_path, encoding="utf-8").read()
    sandbox = seccomp_prelude() if sandbox_backend == "landlock" else ""
    source = resource_prelude() + sandbox + common_imports + "\n" + solution + "\n" + setup + "\n" + test
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.run(
                [sys.executable, "-I", "-c", source],
                stdout=stdout,
                stderr=stderr,
                timeout=timeout,
                start_new_session=True,
                check=False,
                env={
                    "HOME": "/tmp",
                    "PATH": "/usr/bin:/bin",
                    "PYTHONNOUSERSITE": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                preexec_fn=restrict_filesystem if sandbox_backend == "landlock" else None,
            )
        except subprocess.TimeoutExpired:
            return {"timed_out": True, "return_code": None}
        return {"timed_out": False, "return_code": process.returncode}


for line in sys.stdin:
    request = json.loads(line)
    try:
        response = run_test(request["test"])
    except BaseException as error:
        response = {"worker_error": repr(error), "return_code": None}
    print(json.dumps(response), flush=True)
"""


def _python_binding() -> tuple[Path, str]:
    executable = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    prefix = Path(sys.base_prefix).resolve()
    return prefix, executable.name


def bubblewrap_command(solution_path: str, worker_args: list[str]) -> list[str]:
    bubblewrap = shutil.which("bwrap")
    unshare = shutil.which("unshare")
    if bubblewrap is None or unshare is None:
        raise RuntimeError(
            "Bubblewrap and unshare are required for this backend. Use execution_backend='landlock' on Linux hosts "
            "without user namespace support, or execution_backend='runtime' only inside an isolated runtime."
        )
    python_prefix, python_name = _python_binding()
    command = [
        unshare,
        "--user",
        "--map-root-user",
        "--net",
        bubblewrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-cgroup",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--dir",
        "/opt",
        "--dir",
        "/etc",
        "--ro-bind",
        str(python_prefix),
        "/opt/python",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        str(Path(solution_path).resolve()),
        "/solution.py",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "PATH",
        "/opt/python/bin:/usr/bin:/bin",
        "--setenv",
        "PYTHONNOUSERSITE",
        "1",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--chdir",
        "/tmp",
    ]
    for path in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(path).exists():
            command.extend(("--ro-bind", path, path))
    if Path("/etc/ld.so.cache").exists():
        command.extend(("--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"))
    return [*command, f"/opt/python/bin/{python_name}", "-I", "-c", CANDIDATE_RUNNER, "/solution.py", *worker_args]


def start_worker(
    solution_path: str,
    setup: str,
    backend: str,
    timeout: float,
    memory_limit_mb: int,
    max_output_bytes: int,
) -> subprocess.Popen:
    worker_args = [
        setup,
        str(timeout),
        str(memory_limit_mb),
        str(max_output_bytes),
        COMMON_IMPORTS,
        backend,
    ]
    if backend == "bubblewrap":
        command = bubblewrap_command(solution_path, worker_args)
    elif backend in {"landlock", "runtime"}:
        command = [sys.executable, "-I", "-c", CANDIDATE_RUNNER, solution_path, *worker_args]
    else:
        raise ValueError(f"Unknown execution backend: {backend}")
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        start_new_session=True,
    )


def stop_worker(process: subprocess.Popen) -> None:
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            process.wait()
            return
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def worker_failure(process: subprocess.Popen, reason: str) -> str:
    stop_worker(process)
    stderr = process.stderr.read().strip()
    if stderr:
        return f"{reason}: {stderr[-2000:]}"
    return reason


def read_response(process: subprocess.Popen, timeout: float) -> dict[str, Any] | None:
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        if not selector.select(timeout):
            return None
        line = process.stdout.readline()
    finally:
        selector.close()
    return json.loads(line) if line else None


def main() -> None:
    solution_path = sys.argv[1]
    tests_path = sys.argv[2]
    backend = sys.argv[3]
    timeout = float(sys.argv[4])
    memory_limit_mb = int(sys.argv[5])
    max_output_bytes = int(sys.argv[6])
    payload = json.loads(Path(tests_path).read_text())
    tests = payload["tests"]
    if not tests or not all(isinstance(test, str) and test.strip() for test in tests):
        raise ValueError("MBPP test specification must contain non-empty assertion strings")

    results: list[bool] = []
    worker_failures: list[str] = []
    process: subprocess.Popen | None = None
    try:
        for test in tests:
            response = None
            for _ in range(WORKER_ATTEMPTS):
                if process is None:
                    process = start_worker(
                        solution_path,
                        payload.get("setup", ""),
                        backend,
                        timeout,
                        memory_limit_mb,
                        max_output_bytes,
                    )
                elif process.poll() is not None:
                    worker_failures.append(worker_failure(process, f"worker exited with code {process.returncode}"))
                    process = start_worker(
                        solution_path,
                        payload.get("setup", ""),
                        backend,
                        timeout,
                        memory_limit_mb,
                        max_output_bytes,
                    )

                try:
                    process.stdin.write(json.dumps({"test": test}) + "\n")
                    process.stdin.flush()
                except BrokenPipeError:
                    worker_failures.append(worker_failure(process, "worker pipe closed"))
                    process = None
                    continue

                response = read_response(process, timeout + WORKER_GRACE_SECONDS)
                if response is None:
                    worker_failures.append(worker_failure(process, "worker response unavailable"))
                    process = None
                    continue
                if response.get("worker_error"):
                    worker_failures.append(f"candidate worker error: {response['worker_error']}")
                    response = None
                    continue
                break

            results.append(bool(response and response.get("return_code") == 0 and not response.get("timed_out")))
            if response is None:
                break
    finally:
        if process is not None:
            stop_worker(process)

    results.extend([False] * (len(tests) - len(results)))
    num_passed = sum(results)
    total = len(results)
    report: dict[str, Any] = {
        "passed": num_passed == total,
        "pass_rate": num_passed / total,
        "num_passed": num_passed,
        "num_test_cases": total,
    }
    if worker_failures:
        report["worker_failures"] = worker_failures
    print(json.dumps(report))


if __name__ == "__main__":
    main()
