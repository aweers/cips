from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from prime_rl.configs.algorithm import CIPSAlgoConfig
from prime_rl.inference.vllm.prompt_logprobs import PromptLogprobRequest
from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm

if TYPE_CHECKING:
    from transformers.tokenization_utils import PreTrainedTokenizer

    from prime_rl.orchestrator.types import Rollout
    from prime_rl.transport import TrainingSample
    from prime_rl.utils.client import InferencePool


@dataclass(frozen=True)
class _Candidate:
    answer: str
    correct: bool


@dataclass
class _Point:
    prefix_ids: list[int]
    candidate_logprobs: dict[_Candidate, float] = field(default_factory=dict)
    raw_potential: float | None = None


@dataclass(frozen=True)
class _Paragraph:
    token_indices: list[int]


@dataclass
class _Plan:
    rollout: Rollout
    sample: TrainingSample
    sample_offset: int
    correct: bool
    parsed_answer: str | None = None
    paragraphs: list[_Paragraph] = field(default_factory=list)
    points: list[_Point] = field(default_factory=list)
    cached_tokens: list[int] = field(default_factory=list)
    skipped_reason: str | None = None


class CIPSAlgorithm(GRPOAlgorithm):
    """Leave-one-out correct–incorrect prefix baseline with a frozen scorer."""

    def __init__(self, config: CIPSAlgoConfig, policy_pool: InferencePool):
        super().__init__(config, policy_pool)
        self.config = config
        self.tokenizer: PreTrainedTokenizer | None = None
        self.scorer_pool = None
        self.coefficient = _Coefficient()

    async def setup(self) -> None:
        from renderers.base import load_tokenizer

        self.scorer_pool = await self.connect(self.config.scorer)
        self.tokenizer = load_tokenizer(self.config.scorer_tokenizer or self.config.scorer.name)

    @property
    def max_concurrent_scoring_groups(self) -> int:
        return self.config.max_concurrent_scoring_groups

    async def prepare_group_scoring(self, group: list[Rollout]):
        assert self.tokenizer is not None, "CIPSAlgorithm.setup() must run first"
        if any(len(rollout.samples) != 1 for rollout in group):
            raise ValueError("CIPS requires single-turn rollouts with one contiguous completion")
        plans = _build_plans(group, tokenizer=self.tokenizer, config=self.config)
        if self.config.mixed_outcome_groups_only and (
            all(p.correct for p in plans) or not any(p.correct for p in plans)
        ):
            for plan in plans:
                plan.skipped_reason = plan.skipped_reason or "non_mixed_outcome_group"
            return plans, {}
        owners = _collect_candidate_owners(plans, config=self.config)
        if not any(c.correct for c in owners) or not any(not c.correct for c in owners):
            for plan in plans:
                plan.skipped_reason = plan.skipped_reason or "missing_answer_bank"
            return plans, owners
        metrics = await self._request_candidate_matrix_scores(plans, tokenizer=self.tokenizer, candidates=list(owners))
        for plan in plans:
            plan.rollout.metrics.update(metrics)
        return plans, owners

    async def apply_group_scoring(self, group: list[Rollout], prepared) -> None:
        await super().score_group(group)
        plans, owners = prepared
        _apply_baseline(plans, owners=owners, coefficient=self.coefficient, config=self.config)
        for plan in plans:
            metrics = plan.rollout.metrics
            metrics["cips/scored"] = float(any(p.raw_potential is not None for p in plan.points))
            if plan.skipped_reason:
                metrics[f"cips/skipped/{plan.skipped_reason}"] = 1.0

    async def score_group(self, group: list[Rollout]) -> None:
        await self.apply_group_scoring(group, await self.prepare_group_scoring(group))

    async def _request_candidate_matrix_scores(
        self,
        plans: list[_Plan],
        *,
        tokenizer: PreTrainedTokenizer,
        candidates: list[_Candidate],
    ) -> dict[str, float]:
        destinations: list[tuple[_Plan, _Point, _Candidate, int]] = []
        requests: list[PromptLogprobRequest] = []
        request_build_started = time.perf_counter()
        targets = {
            candidate: _build_scoring_target(
                candidate.answer,
                tokenizer=tokenizer,
                target_template=self.config.target_template,
                target_score_mode=self.config.target_score_mode,
            )
            for candidate in candidates
        }
        for plan in plans:
            if plan.skipped_reason is not None or not plan.paragraphs:
                continue
            prompt_ids = plan.sample.token_ids[: _completion_start(plan.sample)]
            for point in plan.points[: len(plan.paragraphs)]:
                for candidate in candidates:
                    target_ids, relative_start, relative_end = targets[candidate]
                    if relative_start == relative_end:
                        plan.skipped_reason = "empty_answer_target"
                        break
                    target_offset = len(prompt_ids) + len(point.prefix_ids)
                    requests.append(
                        PromptLogprobRequest(
                            token_ids=prompt_ids + point.prefix_ids + target_ids,
                            target_start=target_offset + relative_start,
                            target_end=target_offset + relative_end,
                        )
                    )
                    destinations.append((plan, point, candidate, relative_end - relative_start))
                if plan.skipped_reason is not None:
                    break

        request_build_seconds = time.perf_counter() - request_build_started
        rpc_seconds = 0.0
        result_store_seconds = 0.0
        if requests:
            rpc_started = time.perf_counter()
            results = await self.scorer_pool.score_spans(
                requests,
                max_concurrency=self.config.max_scoring_concurrency,
            )
            rpc_seconds = time.perf_counter() - rpc_started
            result_store_started = time.perf_counter()
            for (plan, point, candidate, answer_length), result in zip(destinations, results, strict=True):
                normalizer = answer_length if self.config.length_normalize else 1
                point.candidate_logprobs[candidate] = result.logprob / normalizer
                if result.num_cached_tokens is not None:
                    plan.cached_tokens.append(result.num_cached_tokens)
            result_store_seconds = time.perf_counter() - result_store_started

        return {
            "cips/scoring/request_build_seconds": request_build_seconds,
            "cips/scoring/rpc_seconds": rpc_seconds,
            "cips/scoring/result_store_seconds": result_store_seconds,
            "cips/scoring/requests": float(len(requests)),
            "cips/scoring/request_tokens": float(sum(len(request.token_ids) for request in requests)),
            "cips/scoring/candidates": float(len(candidates)),
            "cips/scoring/points": float(
                sum(len(plan.points[: len(plan.paragraphs)]) for plan in plans if plan.skipped_reason is None)
            ),
        }


@dataclass
class _Coefficient:
    estimate: float | None = None
    value: float = 0.0
    groups_seen: int = 0

    def update(self, potentials: list[float], rewards: list[float], config: CIPSAlgoConfig) -> None:
        if not potentials:
            return
        second_moment = sum(phi * phi for phi in potentials) / len(potentials)
        cross_moment = sum(phi * reward for phi, reward in zip(potentials, rewards, strict=True)) / len(potentials)
        fitted = max(0.0, min(config.coefficient_max, cross_moment / (second_moment + config.epsilon)))
        self.estimate = (
            fitted
            if self.estimate is None
            else config.coefficient_ema * self.estimate + (1 - config.coefficient_ema) * fitted
        )
        self.groups_seen += 1
        self.value = 0.0 if self.groups_seen <= config.warmup_groups else self.estimate


def _apply_baseline(
    plans: list[_Plan], *, owners: dict[_Candidate, list[int | None]], coefficient: _Coefficient, config: CIPSAlgoConfig
) -> None:
    valid = [plan for plan in plans if plan.skipped_reason is None and plan.paragraphs]
    if len(valid) < 2:
        return
    used = coefficient.value
    fit_potentials: list[float] = []
    fit_rewards: list[float] = []
    for plan in valid:
        banks = {True: [], False: []}
        for candidate, candidate_owners in owners.items():
            multiplicity = sum(owner is None or owner != id(plan.rollout) for owner in candidate_owners)
            if multiplicity:
                banks[candidate.correct].append((candidate, multiplicity))
        if not banks[True] or not banks[False]:
            plan.skipped_reason = "empty_leave_one_out_bank"
            continue
        potentials = []
        for point in plan.points[: len(plan.paragraphs)]:
            likelihoods = {
                correct: [(point.candidate_logprobs[candidate], count) for candidate, count in bank]
                for correct, bank in banks.items()
            }
            if not all(math.isfinite(value) for bank in likelihoods.values() for value, _ in bank):
                raise ValueError("CIPS scorer returned non-finite answer likelihoods")
            potentials.append(
                _logmeanexp_weighted(likelihoods[True], tau=1.0) - _logmeanexp_weighted(likelihoods[False], tau=1.0)
            )
        plan.rollout.assign_advantages(float(plan.rollout.reward))
        advantages = plan.rollout.advantages
        assert advantages is not None
        for paragraph, point, phi in zip(plan.paragraphs, plan.points[: len(plan.paragraphs)], potentials, strict=True):
            point.raw_potential = phi
            for index in paragraph.token_indices:
                advantages[plan.sample_offset + index] -= used * phi
        fit_potentials.extend(potentials)
        fit_rewards.extend([float(plan.correct)] * len(potentials))
        plan.rollout.metrics["cips/coefficient"] = used
        plan.rollout.metrics["cips/potential_mean"] = sum(potentials) / len(potentials)
    coefficient.update(fit_potentials, fit_rewards, config)


def _build_scoring_target(
    answer: str,
    *,
    tokenizer: PreTrainedTokenizer,
    target_template: str,
    target_score_mode: str,
) -> tuple[list[int], int, int]:
    if target_score_mode == "full":
        target_ids = list(tokenizer(target_template.format(answer=answer), add_special_tokens=False).input_ids)
        return target_ids, 0, len(target_ids)

    answer_marker = "__PRIME_RL_CP_ANSWER_MARKER__"
    rendered_template = target_template.format(answer=answer_marker)
    prefix, marker, suffix = rendered_template.partition(answer_marker)
    if not marker or answer_marker in suffix:
        raise ValueError('target_score_mode="answer" requires exactly one unmodified {answer} field in target_template')

    prefix_ids = list(tokenizer(prefix, add_special_tokens=False).input_ids)
    answer_ids = list(tokenizer(answer, add_special_tokens=False).input_ids)
    suffix_ids = list(tokenizer(suffix, add_special_tokens=False).input_ids)
    target_ids = prefix_ids + answer_ids + suffix_ids
    target_start = len(prefix_ids)
    return target_ids, target_start, target_start + len(answer_ids)


def _build_plans(
    rollouts: list[Rollout],
    *,
    tokenizer: PreTrainedTokenizer,
    config: CIPSAlgoConfig,
) -> list[_Plan]:
    plans: list[_Plan] = []
    for rollout in rollouts:
        correctness = _correctness_value(rollout, config.correctness_reward)
        correct = correctness >= config.correctness_threshold
        offset = 0
        for sample in rollout.samples:
            plan = _build_plan(
                rollout,
                sample,
                sample_offset=offset,
                correct=correct,
                tokenizer=tokenizer,
                config=config,
            )
            plans.append(plan)
            offset += len(sample.token_ids)
    return plans


def _build_plan(
    rollout: Rollout,
    sample: TrainingSample,
    *,
    sample_offset: int,
    correct: bool,
    tokenizer: PreTrainedTokenizer,
    config: CIPSAlgoConfig,
) -> _Plan:
    plan = _Plan(rollout=rollout, sample=sample, sample_offset=sample_offset, correct=correct)
    trainable = [idx for idx, enabled in enumerate(sample.mask) if enabled]
    if not trainable:
        plan.skipped_reason = "no_trainable_tokens"
        return plan
    start, end = trainable[0], trainable[-1] + 1
    if trainable != list(range(start, end)):
        plan.skipped_reason = "non_contiguous_completion"
        return plan

    completion_ids = list(sample.token_ids[start:end])
    completion_text = tokenizer.decode(completion_ids, skip_special_tokens=False)
    encoding = tokenizer(
        completion_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    encoded_ids = list(encoding["input_ids"])
    if encoded_ids != completion_ids:
        plan.skipped_reason = "completion_retokenization_mismatch"
        return plan
    offsets = [tuple(offset) for offset in encoding["offset_mapping"]]

    answer_match = _find_generated_answer(completion_text, config.target_template)
    plan.parsed_answer = answer_match[0] if answer_match is not None else None

    thinking_start = completion_text.find(config.thinking_start)
    tagged_reasoning = thinking_start >= 0
    if tagged_reasoning:
        content_start = thinking_start + len(config.thinking_start)
        content_end = completion_text.find(config.thinking_end, content_start)
        if content_end < 0:
            plan.skipped_reason = "missing_thinking_end"
            return plan
        baseline = f"{config.thinking_start}{config.thinking_end}\n"
    else:
        content_start = 0
        content_end = answer_match[1] if answer_match is not None else len(completion_text)
        baseline = ""
    plan.points.append(_Point(prefix_ids=list(tokenizer(baseline, add_special_tokens=False).input_ids)))

    paragraphs = _extract_paragraphs(
        completion_text,
        content_start=content_start,
        content_end=content_end,
        offsets=offsets,
        max_subsequences=config.max_subsequences_per_rollout,
        max_paragraph_len=config.max_paragraph_len,
    )
    claimed_token_indices: set[int] = set()
    for cumulative_text, span_start, span_end in paragraphs:
        completion_indices = _token_indices_for_span(offsets, span_start, span_end)
        token_indices = [
            start + idx
            for idx in completion_indices
            if sample.mask[start + idx] and start + idx not in claimed_token_indices
        ]
        if not token_indices:
            continue
        claimed_token_indices.update(token_indices)
        plan.paragraphs.append(_Paragraph(token_indices=token_indices))
        if tagged_reasoning:
            point_text = f"{config.thinking_start}{cumulative_text}{config.thinking_end}\n"
        else:
            point_text = f"{cumulative_text}\n"
        point_ids = list(tokenizer(point_text, add_special_tokens=False).input_ids)
        plan.points.append(_Point(prefix_ids=point_ids))
    if not plan.paragraphs:
        plan.skipped_reason = "no_reasoning_paragraphs"
    return plan


def _collect_candidate_owners(plans: list[_Plan], *, config: CIPSAlgoConfig) -> dict[_Candidate, list[int | None]]:
    owners: dict[_Candidate, list[int | None]] = {}
    if config.include_ground_truth:
        for plan in plans:
            answer = _normalize_answer(getattr(plan.rollout.task.data, config.answer_field, None))
            if not answer:
                continue
            candidate = _Candidate(answer=answer, correct=True)
            bucket = owners.setdefault(candidate, [])
            if None not in bucket:
                bucket.append(None)
    for plan in plans:
        answer = _normalize_answer(plan.parsed_answer)
        if not answer:
            continue
        candidate = _Candidate(answer=answer, correct=plan.correct)
        owners.setdefault(candidate, []).append(id(plan.rollout))
    return owners


def _correctness_value(rollout: Rollout, reward_name: str | None) -> float:
    if reward_name is None:
        return float(rollout.reward)
    reward = rollout.rewards.get(reward_name)
    if reward is None:
        raise ValueError(f"rollout is missing correctness reward '{reward_name}' (env '{rollout.env_name}')")
    return float(reward.value)


def _completion_start(sample: TrainingSample) -> int:
    return next(idx for idx, trainable in enumerate(sample.mask) if trainable)


def _normalize_answer(answer: Any) -> str:
    return "" if answer is None else str(answer).strip()


def _logmeanexp_weighted(pairs: list[tuple[float, int]], *, tau: float) -> float:
    scaled = [(value / tau, multiplicity) for value, multiplicity in pairs]
    maximum = max(value for value, _ in scaled)
    total = sum(multiplicity for _, multiplicity in pairs)
    weighted_sum = sum(multiplicity * math.exp(value - maximum) for value, multiplicity in scaled)
    return tau * (maximum + math.log(weighted_sum) - math.log(total))


def _find_generated_answer(text: str, target_template: str) -> tuple[str, int] | None:
    tag_match = re.fullmatch(r"\s*<([A-Za-z][\w:.-]*)>\s*\{answer\}\s*</\1>\s*", target_template, re.DOTALL)
    if tag_match:
        tag = re.escape(tag_match.group(1))
        matches = list(re.finditer(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, re.DOTALL))
        if not matches:
            return None
        match = matches[-1]
        answer = match.group(1).strip()
        return (answer, match.start()) if answer else None

    sentinel = "__PRIME_RL_ANSWER_SENTINEL__"
    rendered = target_template.format(answer=sentinel)
    prefix, suffix = rendered.split(sentinel, 1)
    start = text.rfind(prefix)
    if start < 0:
        return None
    answer_start = start + len(prefix)
    if prefix.endswith("{") and suffix.startswith("}"):
        depth = 1
        idx = answer_start
        while idx < len(text) and depth:
            depth += (text[idx] == "{") - (text[idx] == "}")
            idx += 1
        if depth:
            return None
        answer = text[answer_start : idx - 1].strip()
    else:
        end = text.find(suffix, answer_start) if suffix else len(text)
        if end < 0:
            return None
        answer = text[answer_start:end].strip()
    return (answer, start) if answer else None


def _extract_paragraphs(
    text: str,
    *,
    content_start: int,
    content_end: int,
    offsets: list[tuple[int, int]],
    max_subsequences: int | None,
    max_paragraph_len: int | None,
) -> list[tuple[str, int, int]]:
    paragraphs: list[tuple[str, int, int]] = []
    segment_start = content_start
    while segment_start <= content_end:
        separator_start = text.find("\n\n", segment_start, content_end)
        natural_end = content_end if separator_start < 0 else separator_start
        segment_end = natural_end
        if max_paragraph_len is not None:
            indices = _token_indices_for_span(offsets, segment_start, natural_end)
            if len(indices) > max_paragraph_len:
                segment_end = offsets[indices[max_paragraph_len - 1]][1]
        if text[segment_start:segment_end].strip():
            paragraphs.append((text[content_start:segment_end], segment_start, segment_end))
            if max_subsequences is not None and len(paragraphs) >= max_subsequences:
                break
        if segment_end < natural_end:
            segment_start = segment_end
        elif separator_start < 0:
            break
        else:
            segment_start = separator_start + 2
    return paragraphs


def _token_indices_for_span(offsets: list[tuple[int, int]], start: int, end: int) -> list[int]:
    return [idx for idx, (token_start, token_end) in enumerate(offsets) if token_end > start and token_start < end]
