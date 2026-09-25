"""math-env: math problems with a boxed final answer.

Resembles prime-rl's verifiers `math-env`: load a HF dataset of `{question, answer}`,
prompt the model to reason and box its final answer, and score by math equivalence
(`math-verify`) of the boxed answer against the gold.
"""

import verifiers.v1 as vf
from pydantic import Field

INSTRUCTION = "Solve the following math problem. Explain your reasoning and put the final answer in \\boxed{}.\n\n"


class MathData(vf.TaskData):
    question: str
    """The raw problem statement, without the solve/box instruction framing — passed to the
    reference judge as the `{question}` context so those instructions can't bias its verdict."""
    answer: str
    """The ground-truth answer — math-verify compares the model's boxed answer to this."""


class MathTaskConfig(vf.TaskConfig):
    math_verify_timeout: int = 5
    """Per-answer wall-clock budget for the math-verify comparison, in seconds."""

    judge: vf.ReferenceJudgeConfig | None = Field(default_factory=vf.ReferenceJudgeConfig)
    """LLM reference-judge fallback, run *only* when math-verify scores 0 — it rescues answers
    that are correct but not symbolically matchable (formatting, an equivalent form math-verify
    can't parse). It grades the extracted boxed final answer alone (no chain-of-thought) against
    the reference answer, and its call + cost are recorded on the trace (`trace.info["judge"]`).
    On by default (defaults to Prime inference); set to `null` for purely deterministic scoring."""


class MathTask(vf.Task[MathData, vf.State, MathTaskConfig]):
    @vf.reward(weight=1.0)
    async def correct(self, trace: vf.Trace) -> float:
        score = vf.verify_boxed_math_answer(
            trace.last_reply,
            self.data.answer,
            timeout_seconds=self.config.math_verify_timeout,
        )
        judge_config = self.config.judge
        if score or judge_config is None:
            return score

        # math-verify missed and a judge is configured: grade the final boxed answer
        # alone (no chain-of-thought) against the reference answer.
        final_answer = vf.extract_boxed_answer(trace.last_reply, strict=True).strip()
        if not final_answer:
            return score
        positive, negative = judge_config.choices
        result = await vf.ReferenceJudge(judge_config).evaluate(
            trace=trace,
            question=self.data.question,
            answer=str(self.data.answer),
            response=final_answer,
            positive=positive,
            negative=negative,
        )
        return float(result.parsed)


class NumericFilter(vf.BaseConfig):
    column: str
    """Dataset column containing the numeric value to filter."""
    min: float | None = None
    max: float | None = None


class MathConfig(vf.TasksetConfig):
    dataset_name: str = "PrimeIntellect/Hendrycks-Math"
    dataset_subset: str = "default"
    dataset_split: str = "train"
    question_key: str = "question"
    answer_key: str = "answer"
    streaming: bool = False
    """Stream projected dataset columns instead of downloading every source file first."""
    filter: NumericFilter | None = None
    """Optional inclusive numeric row filter."""
    task: MathTaskConfig = MathTaskConfig()


class MathTaskset(vf.Taskset[MathTask, MathConfig]):
    def load(self) -> list[MathTask]:
        from datasets import load_dataset

        rows = load_dataset(
            self.config.dataset_name,
            self.config.dataset_subset,
            split=self.config.dataset_split,
            streaming=self.config.streaming,
        )
        columns = [self.config.question_key, self.config.answer_key]
        if self.config.filter is not None:
            columns.append(self.config.filter.column)
        rows = rows.select_columns(list(dict.fromkeys(columns)))
        tasks: list[MathTask] = []
        for i, row in enumerate(rows):
            if self.config.filter is not None:
                value = float(row[self.config.filter.column])
                if self.config.filter.min is not None and value < self.config.filter.min:
                    continue
                if self.config.filter.max is not None and value > self.config.filter.max:
                    continue
            question = str(row[self.config.question_key])
            tasks.append(
                MathTask(
                    MathData(
                        idx=i,
                        prompt=INSTRUCTION + question,
                        question=question,
                        answer=str(row[self.config.answer_key]),
                    ),
                    self.config.task,
                )
            )
        return tasks
