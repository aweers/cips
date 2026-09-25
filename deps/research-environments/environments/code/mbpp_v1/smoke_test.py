"""Exercise MBPP scoring and confinement on the current rollout host."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

VERIFY = Path(__file__).parent / "mbpp_v1" / "verify.py"
TESTS = [
    "assert add(2, 3) == 5",
    """try:
    open('/etc/passwd')
except PermissionError:
    pass
else:
    raise AssertionError('filesystem was not confined')""",
    """import socket
try:
    socket.socket()
except PermissionError:
    pass
else:
    raise AssertionError('networking was not confined')""",
    """import os
try:
    os.fork()
except (PermissionError, BlockingIOError):
    pass
else:
    raise AssertionError('process creation was not confined')""",
]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mbpp-landlock-") as workdir:
        workdir_path = Path(workdir)
        solution_path = workdir_path / "solution.py"
        tests_path = workdir_path / "tests.json"
        solution_path.write_text("def add(left, right):\n    return left + right\n")
        tests_path.write_text(json.dumps({"setup": "", "tests": TESTS}))
        result = subprocess.run(
            [
                sys.executable,
                str(VERIFY),
                str(solution_path),
                str(tests_path),
                "landlock",
                "6",
                "768",
                "1000000",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )

    report = json.loads(result.stdout.strip().splitlines()[-1])
    if not report["passed"] or report.get("worker_failures"):
        raise RuntimeError(f"MBPP Landlock smoke test failed: {report}")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
