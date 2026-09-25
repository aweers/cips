"""APPS Python code generation with in-runtime, per-test scoring."""

import asyncio
import fcntl
import json
import os
import random
import re
import zlib
from pathlib import Path
from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import Field, field_validator

VERIFY = (Path(__file__).parent / "verify.py").read_bytes()
DATASET_FILES = {"train": "train.jsonl", "test": "test.jsonl"}
DIFFICULTIES = ("introductory", "interview", "competition")
PROCESSED_FORMAT = "apps_v1_2"

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Solve the programming problem and return a complete "
    "Python 3 solution in a single fenced code block."
)
REASONING_SYSTEM_PROMPT = (
    "You are an expert Python programmer. Explain your reasoning in concise paragraphs, then return a complete "
    "Python 3 solution in a final fenced code block."
)
USER_PROMPT = """### Problem

{question}

{starter_code_section}Your submission is judged against hidden tests. Read from standard input and write to standard
output unless the starter code defines a function or method interface.
"""


def extract_code(completion: str) -> str:
    """Return the last fenced block, falling back to the whole non-empty response."""
    blocks = re.findall(r"```[^\n]*\n(.*?)```", completion, re.DOTALL)
    return (blocks[-1] if blocks else completion).strip()


def _unlimited_int(value: str) -> int:
    sign = -1 if value.startswith("-") else 1
    digits = value.removeprefix("-")
    result = 0
    for start in range(0, len(digits), 18):
        chunk = digits[start : start + 18]
        result = result * (10 ** len(chunk)) + int(chunk)
    return sign * result


def load_json(value: str) -> Any:
    return json.loads(value, parse_int=_unlimited_int)


def parse_test_spec(value: str | dict[str, Any] | None) -> dict[str, Any] | None:
    if not value:
        return None
    spec = load_json(value) if isinstance(value, str) else value
    if not isinstance(spec, dict):
        return None
    inputs = spec.get("inputs")
    outputs = spec.get("outputs")
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        return None
    if not inputs or len(inputs) != len(outputs):
        return None
    return {"inputs": inputs, "outputs": outputs, "fn_name": spec.get("fn_name")}


def parse_canonical_solution(value: str | list[Any] | None) -> str | None:
    if not value:
        return None
    solutions = load_json(value) if isinstance(value, str) else value
    if not isinstance(solutions, list):
        return None
    return next(
        (solution.strip() for solution in solutions if isinstance(solution, str) and solution.strip()),
        None,
    )


def prepare_dataset(path: str) -> tuple[Path, Path]:
    source = Path(path)
    processed = source.parent / f".{source.stem}.{PROCESSED_FORMAT}"
    metadata_path = processed / "metadata.jsonl"
    tests_path = processed / "tests.zlib"
    complete_path = processed / "complete"
    processed.mkdir(parents=True, exist_ok=True)

    with (processed / "prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if complete_path.exists() and metadata_path.exists() and tests_path.exists():
            return metadata_path, tests_path

        suffix = f".{os.getpid()}.tmp"
        metadata_tmp = metadata_path.with_name(metadata_path.name + suffix)
        tests_tmp = tests_path.with_name(tests_path.name + suffix)
        offset = 0
        with source.open(encoding="utf-8") as rows, metadata_tmp.open("w", encoding="utf-8") as metadata_file:
            with tests_tmp.open("wb") as tests_file:
                for row_index, line in enumerate(rows):
                    row = json.loads(line)
                    raw_tests = row.get("input_output")
                    spec = parse_test_spec(raw_tests)
                    if spec is None:
                        continue
                    if not isinstance(raw_tests, str):
                        raise TypeError("codeparrot/apps input_output must be a JSON string")

                    compressed = zlib.compress(raw_tests.encode(), level=1)
                    tests_file.write(compressed)
                    metadata = {
                        "row_index": row_index,
                        "problem_id": int(row.get("id", row.get("problem_id", row_index))),
                        "question": row["question"],
                        "starter_code": row.get("starter_code") or "",
                        "difficulty": str(row["difficulty"]).lower(),
                        "source_url": row.get("url") or "",
                        "tests_offset": offset,
                        "tests_size": len(compressed),
                        "num_test_cases": len(spec["inputs"]),
                        "answer": parse_canonical_solution(row.get("solutions")),
                    }
                    metadata_file.write(json.dumps(metadata, ensure_ascii=False) + "\n")
                    offset += len(compressed)

        os.replace(tests_tmp, tests_path)
        os.replace(metadata_tmp, metadata_path)
        complete_tmp = complete_path.with_name(complete_path.name + suffix)
        complete_tmp.write_text(PROCESSED_FORMAT)
        os.replace(complete_tmp, complete_path)
    return metadata_path, tests_path


def read_tests(path: str, offset: int, size: int) -> bytes:
    with open(path, "rb") as tests:
        tests.seek(offset)
        return zlib.decompress(tests.read(size))


class AppsData(vf.TaskData):
    tests_path: str
    tests_offset: int
    tests_size: int
    num_test_cases: int
    problem_id: int
    difficulty: Literal["introductory", "interview", "competition"]
    source_url: str
    answer: str | None = None


class AppsTaskConfig(vf.TaskConfig):
    reward_mode: Literal["pass_rate", "all_passed"] = "pass_rate"
    """Use partial credit or require every test to pass."""
    execution_backend: Literal["bubblewrap", "runtime"] = "bubblewrap"
    """Bubblewrap isolates local execution; runtime trusts an already-sandboxed outer runtime."""
    timeout_per_test: float = Field(default=4.0, gt=0)
    memory_limit_mb: int = Field(default=1024, ge=128)
    max_output_bytes: int = Field(default=1_000_000, ge=1024)


class AppsConfig(vf.TasksetConfig):
    dataset_name: str = "codeparrot/apps"
    dataset_revision: str = "21e74ddf8de1a21436da12e3e653065c5213e9d1"
    dataset_split: Literal["train", "test"] = "train"
    cache_dir: str | None = None
    """Optional Hugging Face cache directory; the default follows huggingface_hub."""
    difficulties: list[Literal["introductory", "interview", "competition"]] | None = None
    """Difficulty levels to retain; None keeps all three levels."""
    max_tasks: int = Field(default=5000, ge=1, le=5000)
    seed: int = 0
    require_canonical_solution: bool = False
    reasoning_before_code: bool = False
    task: AppsTaskConfig = AppsTaskConfig()

    @field_validator("difficulties")
    @classmethod
    def validate_difficulties(cls, value: list[str] | None) -> list[str] | None:
        if value == []:
            raise ValueError("difficulties must contain at least one level or be None")
        return value


class AppsTask(vf.Task[AppsData, vf.State, AppsTaskConfig]):
    @vf.reward(weight=1.0)
    async def correct(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        completion = "\n\n".join(message.content for message in trace.assistant_messages if message.content)
        code = extract_code(completion)
        if not code:
            report = {
                "passed": False,
                "pass_rate": 0.0,
                "num_passed": 0,
                "num_test_cases": self.data.num_test_cases,
                "error": "no_code",
            }
        else:
            workdir = f"/tmp/apps/{trace.id}"
            solution_path = f"{workdir}/solution.py"
            tests_path = f"{workdir}/tests.json"
            await runtime.write(solution_path, code.encode())
            tests = await asyncio.to_thread(
                read_tests,
                self.data.tests_path,
                self.data.tests_offset,
                self.data.tests_size,
            )
            await runtime.write(tests_path, tests)
            result = await runtime.run_uv_script(
                VERIFY,
                args=[
                    solution_path,
                    tests_path,
                    self.config.execution_backend,
                    str(self.config.timeout_per_test),
                    str(self.config.memory_limit_mb),
                    str(self.config.max_output_bytes),
                ],
            )
            if result.exit_code != 0:
                raise RuntimeError(f"APPS verifier failed: {result.stderr.strip()[-2000:]}")
            report = json.loads(result.stdout.strip().splitlines()[-1])

        trace.info["apps"] = {**report, "difficulty": self.data.difficulty}
        trace.record_metrics(
            {
                "pass_rate": report["pass_rate"],
                "all_passed": float(report["passed"]),
                "num_test_cases": float(report["num_test_cases"]),
                "worker_failures": float(len(report.get("worker_failures", []))),
            }
        )
        if self.config.reward_mode == "pass_rate":
            return float(report["pass_rate"])
        return float(report["passed"])


class AppsTaskset(vf.Taskset[AppsTask, AppsConfig]):
    def load(self) -> list[AppsTask]:
        from huggingface_hub import hf_hub_download

        filename = DATASET_FILES[self.config.dataset_split]
        path = hf_hub_download(
            repo_id=self.config.dataset_name,
            filename=filename,
            repo_type="dataset",
            revision=self.config.dataset_revision,
            cache_dir=self.config.cache_dir,
        )
        metadata_path, tests_path = prepare_dataset(path)
        allowed = set(self.config.difficulties or DIFFICULTIES)
        rng = random.Random(self.config.seed)
        selected: list[dict[str, Any]] = []
        eligible = 0

        with metadata_path.open(encoding="utf-8") as rows:
            for line in rows:
                row = json.loads(line)
                if row["difficulty"] not in allowed:
                    continue
                if self.config.require_canonical_solution and not row["answer"]:
                    continue

                eligible += 1
                if len(selected) < self.config.max_tasks:
                    selected.append(row)
                    continue
                replacement = rng.randrange(eligible)
                if replacement < self.config.max_tasks:
                    selected[replacement] = row

        rng.shuffle(selected)
        tasks: list[AppsTask] = []
        for row in selected:
            starter_code = row["starter_code"]
            starter_code_section = f"### Starter code\n\n```python\n{starter_code}\n```\n\n" if starter_code else ""
            prompt = USER_PROMPT.format(question=row["question"], starter_code_section=starter_code_section)
            problem_id = row["problem_id"]
            tasks.append(
                AppsTask(
                    AppsData(
                        idx=row["row_index"],
                        name=f"apps-{self.config.dataset_split}-{problem_id}",
                        prompt=prompt,
                        system_prompt=REASONING_SYSTEM_PROMPT if self.config.reasoning_before_code else SYSTEM_PROMPT,
                        tests_path=str(tests_path),
                        tests_offset=row["tests_offset"],
                        tests_size=row["tests_size"],
                        num_test_cases=row["num_test_cases"],
                        problem_id=problem_id,
                        difficulty=row["difficulty"],
                        source_url=row["source_url"],
                        answer=row["answer"],
                    ),
                    self.config.task,
                )
            )
        return tasks


__all__ = ["AppsTask", "AppsTaskset"]
