"""MBPP Python code generation with in-runtime, per-test scoring."""

import json
import random
import re
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field

VERIFY = (Path(__file__).parent / "verify.py").read_bytes()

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

Implement the requested function. Your submission is judged against hidden tests.
"""


def extract_code(completion: str) -> str:
    """Return the last fenced block, falling back to the whole non-empty response."""
    blocks = re.findall(r"```[^\n]*\n(.*?)```", completion, re.DOTALL)
    return (blocks[-1] if blocks else completion).strip()


class MbppData(vf.TaskData):
    task_id: int
    tests: list[str]
    test_setup_code: str
    answer: str


class MbppTaskConfig(vf.TaskConfig):
    reward_mode: Literal["pass_rate", "all_passed"] = "pass_rate"
    """Use partial credit or require every test to pass."""
    execution_backend: Literal["landlock", "bubblewrap", "runtime"] = "landlock"
    """Landlock isolates local execution without user namespaces; runtime trusts the outer runtime."""
    timeout_per_test: float = Field(default=4.0, gt=0)
    memory_limit_mb: int = Field(default=1024, ge=128)
    max_output_bytes: int = Field(default=1_000_000, ge=1024)


class MbppConfig(vf.TasksetConfig):
    dataset_name: str = "Muennighoff/mbpp"
    dataset_revision: str = "d81b8291e5998f5726ab7f35a0a557e761532aac"
    dataset_file: str = "data/mbpp.jsonl"
    dataset_split: Literal["train", "test"] = "train"
    cache_dir: str | None = None
    """Optional Hugging Face cache directory; the default follows huggingface_hub."""
    train_fraction: float = Field(default=0.8, gt=0, lt=1)
    """Fraction assigned to the deterministic train partition; the remainder is held out."""
    split_seed: int = 0
    max_tasks: int = Field(default=5000, ge=1, le=5000)
    seed: int = 0
    include_challenge_tests: bool = False
    reasoning_before_code: bool = False
    task: MbppTaskConfig = MbppTaskConfig()


class MbppTask(vf.Task[MbppData, vf.State, MbppTaskConfig]):
    @vf.reward(weight=1.0)
    async def correct(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        completion = "\n\n".join(message.content for message in trace.assistant_messages if message.content)
        code = extract_code(completion)
        if not code:
            report = {
                "passed": False,
                "pass_rate": 0.0,
                "num_passed": 0,
                "num_test_cases": len(self.data.tests),
                "error": "no_code",
            }
        else:
            workdir = f"/tmp/mbpp/{trace.id}"
            solution_path = f"{workdir}/solution.py"
            tests_path = f"{workdir}/tests.json"
            await runtime.write(solution_path, code.encode())
            await runtime.write(
                tests_path,
                json.dumps({"setup": self.data.test_setup_code, "tests": self.data.tests}).encode(),
            )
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
                raise RuntimeError(f"MBPP verifier failed: {result.stderr.strip()[-2000:]}")
            report = json.loads(result.stdout.strip().splitlines()[-1])

        trace.info["mbpp"] = report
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


class MbppTaskset(vf.Taskset[MbppTask, MbppConfig]):
    def load(self) -> list[MbppTask]:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=self.config.dataset_name,
            filename=self.config.dataset_file,
            repo_type="dataset",
            revision=self.config.dataset_revision,
            cache_dir=self.config.cache_dir,
        )
        with open(path, encoding="utf-8") as lines:
            rows = [json.loads(line) for line in lines]

        rows = [
            row
            for row in rows
            if isinstance(row.get("text"), str)
            and isinstance(row.get("code"), str)
            and row["code"].strip()
            and isinstance(row.get("test_list"), list)
            and row["test_list"]
            and all(isinstance(test, str) and test.strip() for test in row["test_list"])
        ]
        split_rng = random.Random(self.config.split_seed)
        split_rng.shuffle(rows)
        boundary = int(len(rows) * self.config.train_fraction)
        rows = rows[:boundary] if self.config.dataset_split == "train" else rows[boundary:]

        selection_rng = random.Random(self.config.seed)
        selection_rng.shuffle(rows)
        rows = rows[: self.config.max_tasks]

        tasks: list[MbppTask] = []
        for row in rows:
            tests = list(row["test_list"])
            if self.config.include_challenge_tests:
                tests.extend(test for test in row.get("challenge_test_list", []) if isinstance(test, str) and test.strip())
            task_id = int(row["task_id"])
            tasks.append(
                MbppTask(
                    MbppData(
                        idx=task_id,
                        name=f"mbpp-{self.config.dataset_split}-{task_id}",
                        prompt=USER_PROMPT.format(question=row["text"]),
                        system_prompt=REASONING_SYSTEM_PROMPT if self.config.reasoning_before_code else SYSTEM_PROMPT,
                        task_id=task_id,
                        tests=tests,
                        test_setup_code=row.get("test_setup_code") or "",
                        answer=row["code"].strip(),
                    ),
                    self.config.task,
                )
            )
        return tasks


__all__ = ["MbppTask", "MbppTaskset"]
