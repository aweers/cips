# /// script
# dependencies = []
# ///
"""Run APPS submissions without exposing expected outputs to the candidate process."""

import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

RESPONSE_PREFIX = "__APPS_RESULT__="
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
import contextlib
import io
import json
import os
import resource
import subprocess
import sys
import tempfile

sys.set_int_max_str_digits(0)

solution_path = sys.argv[1]
fn_name = None if sys.argv[2] == "-" else sys.argv[2]
timeout = float(sys.argv[3])
memory_bytes = int(sys.argv[4]) * 1024 * 1024
max_output_bytes = int(sys.argv[5])
common_imports = sys.argv[6]
response_prefix = sys.argv[7]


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


def functional_source(raw_input):
    return resource_prelude() + common_imports + f'''\
import contextlib
import io
import json
namespace = {{}}
captured = io.StringIO()
with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
    source = open({solution_path!r}, encoding="utf-8").read()
    exec(compile(source, {solution_path!r}, "exec"), namespace)
    owner = namespace.get("Solution")
    target = getattr(owner(), {fn_name!r}) if owner is not None else namespace[{fn_name!r}]
    arguments = json.loads({json.dumps(json.dumps(raw_input))})
    if not isinstance(arguments, list):
        arguments = [arguments]
    value = target(*arguments)
print({response_prefix!r} + json.dumps(value, ensure_ascii=False, allow_nan=False))
'''


def run_case(raw_input):
    if fn_name is None:
        source = resource_prelude() + common_imports + "\n" + open(solution_path, encoding="utf-8").read()
        stdin = "\n".join(str(value) for value in raw_input) if isinstance(raw_input, list) else str(raw_input)
    else:
        source = functional_source(raw_input)
        stdin = None

    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.run(
                [sys.executable, "-I", "-c", source],
                input=(stdin or "").encode(),
                stdout=stdout,
                stderr=stderr,
                timeout=timeout,
                start_new_session=True,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"timed_out": True, "return_code": None, "stdout": ""}
        stdout.seek(0)
        output = stdout.read(max_output_bytes).decode(errors="replace")
        return {"timed_out": False, "return_code": process.returncode, "stdout": output}


for line in sys.stdin:
    request = json.loads(line)
    try:
        response = run_case(request["input"])
    except BaseException as error:
        response = {"worker_error": repr(error), "return_code": None, "stdout": ""}
    print(json.dumps(response, ensure_ascii=False), flush=True)
"""


def _expected_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    return str(value)


def _tokens(value: str) -> list[str]:
    return value.strip().split()


def _numeric_match(actual: str, expected: str, tolerance: Decimal = Decimal("0.001")) -> bool:
    actual_tokens = _tokens(actual)
    expected_tokens = _tokens(expected)
    if not actual_tokens or len(actual_tokens) != len(expected_tokens):
        return False
    try:
        pairs = zip(map(Decimal, actual_tokens), map(Decimal, expected_tokens), strict=True)
        return all(abs(left - right) <= tolerance for left, right in pairs)
    except (InvalidOperation, ValueError):
        return False


def compare_stdout(actual: str, expected: Any) -> bool:
    expected_text = _expected_text(expected)
    if actual.strip() == expected_text.strip():
        return True
    actual_lines = [line.strip() for line in actual.strip().splitlines() if line.strip()]
    expected_lines = [line.strip() for line in expected_text.strip().splitlines() if line.strip()]
    if actual_lines == expected_lines:
        return True
    return _numeric_match(actual, expected_text)


def compare_functional(actual: Any, expected: Any) -> bool:
    if actual == expected:
        return True
    return isinstance(expected, list) and bool(expected) and actual == expected[0]


def _python_binding() -> tuple[Path, str]:
    executable = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    prefix = Path(sys.base_prefix).resolve()
    return prefix, executable.name


def bubblewrap_command(solution_path: str, worker_args: list[str]) -> list[str]:
    bubblewrap = shutil.which("bwrap")
    unshare = shutil.which("unshare")
    if bubblewrap is None or unshare is None:
        raise RuntimeError(
            "Bubblewrap and unshare are required for local APPS execution. Install both or use "
            "execution_backend='runtime' only inside an isolated Docker/Prime/Modal runtime."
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
    fn_name: str | None,
    backend: str,
    timeout: float,
    memory_limit_mb: int,
    max_output_bytes: int,
) -> subprocess.Popen:
    worker_args = [
        fn_name or "-",
        str(timeout),
        str(memory_limit_mb),
        str(max_output_bytes),
        COMMON_IMPORTS,
        RESPONSE_PREFIX,
    ]
    if backend == "bubblewrap":
        command = bubblewrap_command(solution_path, worker_args)
    elif backend == "runtime":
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


def score_case(response: dict[str, Any] | None, expected: Any, functional: bool) -> bool:
    if not response or response.get("return_code") != 0 or response.get("timed_out"):
        return False
    output = response.get("stdout", "")
    if not functional:
        return compare_stdout(output, expected)
    lines = [line for line in output.splitlines() if line.startswith(RESPONSE_PREFIX)]
    if not lines:
        return False
    try:
        actual = json.loads(lines[-1][len(RESPONSE_PREFIX) :])
    except json.JSONDecodeError:
        return False
    return compare_functional(actual, expected)


def main() -> None:
    solution_path = sys.argv[1]
    tests_path = sys.argv[2]
    backend = sys.argv[3]
    timeout = float(sys.argv[4])
    memory_limit_mb = int(sys.argv[5])
    max_output_bytes = int(sys.argv[6])
    tests = json.loads(Path(tests_path).read_text())
    inputs = tests["inputs"]
    outputs = tests["outputs"]
    if not inputs or len(inputs) != len(outputs):
        raise ValueError("APPS test specification must contain equally sized, non-empty inputs and outputs")

    results: list[bool] = []
    worker_failures: list[str] = []
    process: subprocess.Popen | None = None
    try:
        for raw_input, expected in zip(inputs, outputs, strict=True):
            response = None
            for _ in range(WORKER_ATTEMPTS):
                if process is None:
                    process = start_worker(
                        solution_path,
                        tests.get("fn_name"),
                        backend,
                        timeout,
                        memory_limit_mb,
                        max_output_bytes,
                    )
                elif process.poll() is not None:
                    worker_failures.append(worker_failure(process, f"worker exited with code {process.returncode}"))
                    process = start_worker(
                        solution_path,
                        tests.get("fn_name"),
                        backend,
                        timeout,
                        memory_limit_mb,
                        max_output_bytes,
                    )

                try:
                    process.stdin.write(json.dumps({"input": raw_input}, ensure_ascii=False) + "\n")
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
                break

            results.append(score_case(response, expected, tests.get("fn_name") is not None))
            if response is None:
                break
    finally:
        if process is not None:
            stop_worker(process)

    results.extend([False] * (len(inputs) - len(results)))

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
