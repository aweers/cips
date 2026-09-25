"""minerva: MinervaMath quantitative reasoning.

The eval analog of `math-env`: load the MinervaMath problems, prompt the model to reason
and box its final answer, and score by math equivalence (`math-verify`) of the boxed
answer against the gold.
"""

import verifiers.v1 as vf

DATASET_NAME = "math-ai/minervamath"
DATASET_SPLIT = "test"
DATASET_REVISION = "ee46ddc498933b1977577953250ca5c66be64f96"
INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."


class MinervaData(vf.TaskData):
    answer: str
    """The ground-truth answer — math-verify compares the model's boxed answer to this."""


class MinervaTask(vf.Task[MinervaData]):
    @vf.reward(weight=1.0)
    async def correct(self, trace: vf.Trace) -> float:
        return vf.verify_boxed_math_answer(trace.last_reply, self.data.answer)


class MinervaTaskset(vf.Taskset[MinervaTask, vf.TasksetConfig]):
    def load(self) -> list[MinervaTask]:
        from datasets import load_dataset

        rows = load_dataset(DATASET_NAME, split=DATASET_SPLIT, revision=DATASET_REVISION)
        return [
            MinervaTask(
                MinervaData(idx=i, prompt=row["question"] + INSTRUCTION, answer=str(row["answer"])),
                self.config.task,
            )
            for i, row in enumerate(rows)
        ]
