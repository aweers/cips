import asyncio
import math

import pytest
import verifiers.v1 as vf

from prime_rl.configs.algorithm import CIPSAlgoConfig
from prime_rl.inference.vllm.prompt_logprobs import PromptLogprobResult
from prime_rl.orchestrator.algo.cips import (
    CIPSAlgorithm,
    _build_plans,
    _Candidate,
    _Coefficient,
    _collect_candidate_owners,
    _logmeanexp_weighted,
)
from prime_rl.orchestrator.types import Rollout
from prime_rl.transport import TrainingSample


@pytest.fixture
def config():
    return CIPSAlgoConfig(scorer={"name": "test-model", "base_url": ["http://localhost:8100/v1"]})


class _CharEncoding(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


class _CharTokenizer:
    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        assert add_special_tokens is False
        data = {"input_ids": [ord(char) for char in text]}
        if return_offsets_mapping:
            data["offset_mapping"] = [(idx, idx + 1) for idx in range(len(text))]
        return _CharEncoding(data)

    def decode(self, token_ids, *, skip_special_tokens=False):
        assert skip_special_tokens is False
        return "".join(chr(token_id) for token_id in token_ids)


class _ScorerPool:
    model_name = "test-model"

    def __init__(self):
        self.requests = []

    async def score_spans(self, requests, *, max_concurrency=128):
        self.requests.extend(requests)
        results = []
        for request in requests:
            prefix = "".join(chr(token_id) for token_id in request.token_ids[: request.target_start])
            target = "".join(chr(token_id) for token_id in request.token_ids[request.target_start : request.target_end])
            progressed = "step" in prefix
            if target in {r"\boxed{A}", r"\boxed{C}"}:
                logprob = 2.0 if progressed else 0.0
            elif target in {r"\boxed{B}", r"\boxed{D}"}:
                logprob = -1.0 if progressed else 0.0
            else:
                raise AssertionError(f"unexpected target: {target}")
            results.append(PromptLogprobResult(logprob=logprob, num_cached_tokens=3))
        return results


def _rollout(
    answer: str,
    reward: float,
    *,
    tagged: bool = True,
    reasoning: str = "step",
    prompt: str = "P",
) -> Rollout:
    reasoning_text = f"<think>{reasoning}</think>\n" if tagged else f"{reasoning}\n"
    completion = f"{reasoning_text}\\boxed{{{answer}}}"
    token_ids = [ord(prompt), *(ord(char) for char in completion)]
    sample = TrainingSample(
        token_ids=token_ids,
        mask=[False] + [True] * len(completion),
        logprobs=[0.0] * len(completion),
        temperatures=[],
        env_name="math",
    )
    rollout = Rollout(
        task=vf.TraceTask(type="Task", data=vf.WireTaskData(idx=0, prompt=None, answer="A")),
        rewards={"correct": vf.Reward(score=reward)},
        env_name="math",
    )
    rollout.samples = [sample]
    return rollout


def test_multiset_banks_exclude_identity_and_preserve_ground_truth(config):
    group = [_rollout("A", 1.0), _rollout("B", 0.0), _rollout("B", 0.0)]
    plans = _build_plans(group, tokenizer=_CharTokenizer(), config=config)
    owners = _collect_candidate_owners(plans, config=config)
    assert owners[_Candidate("A", True)] == [None, id(group[0])]
    assert owners[_Candidate("B", False)] == [id(group[1]), id(group[2])]
    assert _logmeanexp_weighted([(-1.0, 2), (-3.0, 1)], tau=1.0) == pytest.approx(
        math.log((2 * math.exp(-1) + math.exp(-3)) / 3)
    )


def test_coefficient_warmup_and_lag(config):
    coefficient = _Coefficient()
    for _ in range(10):
        coefficient.update([2.0, 1.0], [1.0, 0.0], config)
        assert coefficient.value == 0.0
    coefficient.update([2.0, 1.0], [1.0, 0.0], config)
    assert coefficient.value == pytest.approx(0.4)
    coefficient.update([2.0, 1.0], [0.0, 0.0], config)
    assert coefficient.value == pytest.approx(0.95 * 0.4)


def test_prefix_advantages_normalization_and_answer_tail(config):
    pool = _ScorerPool()
    algorithm = CIPSAlgorithm(config, pool)
    algorithm.scorer_pool = pool
    algorithm.tokenizer = _CharTokenizer()
    algorithm.coefficient.value = 0.5
    group = [
        _rollout("A", 1.0, reasoning="step\n\nstep"),
        _rollout("B", 0.0, reasoning="step\n\nstep"),
        _rollout("B", 0.0, reasoning="step\n\nstep"),
    ]
    plans = _build_plans(group, tokenizer=algorithm.tokenizer, config=config)
    asyncio.run(algorithm.score_group(group))
    for rollout, plan in zip(group, plans, strict=True):
        assert all(rollout.advantages[i] == rollout.reward for i in plan.paragraphs[0].token_indices)
        expected = rollout.reward - 0.5 * (3.0 / len(r"\boxed{A}"))
        assert all(rollout.advantages[i] == pytest.approx(expected) for i in plan.paragraphs[1].token_indices)
        assert rollout.advantages[-1] == rollout.reward
        assert rollout.advantages[0] == 0.0
    assert algorithm.coefficient.groups_seen == 1


def test_empty_peer_bank_uses_group_relative_advantage(config):
    pool = _ScorerPool()
    algorithm = CIPSAlgorithm(config, pool)
    algorithm.scorer_pool = pool
    algorithm.tokenizer = _CharTokenizer()
    group = [_rollout("A", 1.0), _rollout("B", 0.0)]
    asyncio.run(algorithm.score_group(group))
    assert group[1].advantages[1:] == [-0.5] * (len(group[1].advantages) - 1)
    assert group[1].metrics["cips/skipped/empty_leave_one_out_bank"] == 1.0


def test_uniform_groups_skip_scoring_and_preparation_does_not_fit(config):
    pool = _ScorerPool()
    algorithm = CIPSAlgorithm(config, pool)
    algorithm.scorer_pool = pool
    algorithm.tokenizer = _CharTokenizer()
    group = [_rollout("A", 1.0), _rollout("A", 1.0)]
    asyncio.run(algorithm.score_group(group))
    assert pool.requests == []
    assert all(not any(r.advantages) for r in group)
    mixed = [_rollout("A", 1.0), _rollout("B", 0.0), _rollout("B", 0.0)]
    asyncio.run(algorithm.prepare_group_scoring(mixed))
    assert algorithm.coefficient.groups_seen == 0
    assert all(r.advantages is None for r in mixed)
