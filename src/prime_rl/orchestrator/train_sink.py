"""TrainSink: three-level rollout sink for the training side.

1. ``process_rollout`` — eager per-rollout tokenization (overlaps with
   dispatcher producing more rollouts), then the env algorithm's
   ``finalize_rollout`` (rollout-local scoring + any reference I/O). Errored
   and untrainable rollouts skip this.
2. ``run_group_worker`` — may prepare scorer RPC results for several completed
   groups concurrently, then applies them in completion-arrival order.
3. ``process_group`` — filters errored rollouts, prepares and applies the env
   algorithm's group scoring, then runs the pre-batch filter pass.
4. ``process_batch`` — applies post-batch filter annotations and assembles
   the trainer-bound ``TrainingSample`` list. Returns a ``TrainBatch``.

``add()`` takes one episode (``list[Rollout]``); group accounting counts
episodes, never loose traces. Finalized batches are emitted through
``ready_batches``. I/O concerns (ship to trainer, save_rollouts, monitor.log)
live on the orchestrator.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.filters import RolloutFilter, apply_filters
from prime_rl.orchestrator.metrics import TrainRollouts
from prime_rl.orchestrator.trajectories import trace_to_samples
from prime_rl.orchestrator.types import Rollout, TrainBatch
from prime_rl.transport import TrainingSample
from prime_rl.utils.logger import get_logger


@dataclass
class _PreparedGroup:
    group_id: uuid.UUID
    group: list[Rollout]
    survivors: list[Rollout]
    env: Any | None
    task_idx: int | None
    num_errored: int
    prepared_scoring: Any = None
    dropped_reason: str | None = None
    prepare_finished_at: float = 0.0


def payload_tokens(rollout: Rollout) -> int:
    """Token cost of the rollout's trainer-bound payload — the samples built by
    ``process_rollout``. This is what actually ships: forked traces can drop
    branches with no trainable tokens, so ``Trace.num_total_tokens`` (which sums
    over all branches) may overcount. For linear traces the two agree.

    Zero-payload rollouts (no trainable samples at all) fall back to the trace
    total so they still advance token batching — a degenerate all-zero-payload
    stream then ships empty batches and trips the orchestrator's
    consecutive-empty-batch abort instead of stalling the readiness check."""
    return sum(len(sample.token_ids) for sample in rollout.samples) or rollout.num_total_tokens


class TrainSink:
    """Pipelined train sink. Constructed once, fed via ``add(rollout)``."""

    def __init__(
        self,
        config: OrchestratorConfig,
        *,
        tokenizer,
        train_envs: TrainEnvs,
        mm_token_type_ids_mapping: dict[int, int] | None,
        batch_size: int | None,
        token_batch_size: int | None,
        pre_filters: list[RolloutFilter],
        post_filters: list[RolloutFilter],
    ) -> None:
        assert (batch_size is None) != (token_batch_size is None), (
            "Exactly one of batch_size / token_batch_size must be set"
        )
        self.config = config
        self.tokenizer = tokenizer
        self.train_envs = train_envs
        self.mm_token_type_ids_mapping = mm_token_type_ids_mapping
        self.batch_size = batch_size
        self.token_batch_size = token_batch_size
        self.pre_filters = pre_filters
        self.post_filters = post_filters

        # Observation window for the next shipped batch: rollouts of groups
        # finalized since the last ship (errored + filtered + survivors).
        # In-progress groups stay out until they finalize.
        self.pending_rollouts: TrainRollouts = TrainRollouts()
        # Keyed by the dispatcher's group UUID. ``(env_name, task_idx)``
        # isn't unique — the same task can be re-sampled while an
        # earlier group is still in flight
        self.pending_groups: dict[uuid.UUID, list[Rollout]] = defaultdict(list)
        # Episodes arrived per group — the finalization count (an episode may
        # add several traces to ``pending_groups`` but counts once here).
        self.pending_group_episodes: dict[uuid.UUID, int] = defaultdict(int)
        self.pending_batch: list[Rollout] = []
        # Running payload-token total of ``pending_batch`` (token-batched
        # runs), kept in sync on append/pop so the readiness check never
        # re-sums per arrival.
        self.pending_tokens: int = 0

        self.scoring_group_limits = {env.name: env.algorithm.max_concurrent_scoring_groups for env in self.train_envs}
        self.max_concurrent_scoring_groups = max(self.scoring_group_limits.values(), default=1)
        # Preparation may overlap up to the configured scorer-I/O limit. Results
        # are still committed by the worker in completed-group arrival order.
        self.completed_groups: asyncio.Queue[uuid.UUID] = asyncio.Queue(maxsize=self.max_concurrent_scoring_groups)
        self.completed_group_ready_at: dict[uuid.UUID, float] = {}
        self.completed_group_queue_depth: dict[uuid.UUID, int] = {}
        self.ready_batches: asyncio.Queue[TrainBatch] = asyncio.Queue(maxsize=1)
        self.scoring_active = False
        self.scoring_groups_active = 0

        # Snapshotted and reset atomically when a non-empty batch is assembled.
        self.pre_filter_seen = 0
        self.pre_filter_dropped = 0
        self.pre_filter_dropped_by_name: dict[str, int] = {}

    def group_size_for(self, env_name: str) -> int:
        return self.train_envs.get(env_name).config.group_size

    def batch_progress(self) -> tuple[int, int, str]:
        """``(current, target, unit)`` for the train batch — counts only
        ``pending_batch`` (survivors of finalized groups, queued for the
        trainer), so it's an honest 0→target fill. Partial-group arrivals are
        reported separately by ``buffered_count()``."""
        if self.batch_size is not None:
            return len(self.pending_batch), self.batch_size, "rollouts"
        assert self.token_batch_size is not None
        return self.pending_tokens, self.token_batch_size, "tokens"

    def buffered_count(self) -> int:
        """Episodes that have arrived but sit in not-yet-complete groups
        (non-group-scoring envs) — buffered in the sink ahead of the batch."""
        return sum(
            self.pending_group_episodes.get(group_id, 0)
            for group_id, rollouts in self.pending_groups.items()
            if rollouts and not self.train_envs.get(rollouts[0].env_name).requires_group_scoring
        )

    def pending_batch_by_env(self) -> dict[str, int]:
        """Per-env breakdown of ``batch_progress()`` (``pending_batch`` only);
        values sum to the aggregate."""
        counts: dict[str, int] = defaultdict(int)
        for r in self.pending_batch:
            counts[r.env_name] += 1
        return dict(counts)

    async def add(self, episode: list[Rollout]) -> None:
        """Process one episode arrival and queue its group when complete."""
        group_id = episode[0].group_id
        env_name = episode[0].env_name
        for rollout in episode:
            await self.process_rollout(rollout)
        self.pending_groups[group_id].extend(episode)
        self.pending_group_episodes[group_id] += 1
        if self.pending_group_episodes[group_id] < self.group_size_for(env_name):
            return
        self.completed_group_ready_at[group_id] = time.perf_counter()
        self.completed_group_queue_depth[group_id] = self.completed_groups.qsize()
        await self.completed_groups.put(group_id)

    async def run_group_worker(self) -> None:
        """Overlap safe scorer I/O and commit completed groups in arrival order."""
        slots = asyncio.Semaphore(self.max_concurrent_scoring_groups)
        env_slots = {name: asyncio.Semaphore(limit) for name, limit in self.scoring_group_limits.items()}
        scheduled: asyncio.Queue[
            tuple[uuid.UUID, list[Rollout], asyncio.Task[_PreparedGroup], float, asyncio.Semaphore]
        ] = asyncio.Queue(maxsize=self.max_concurrent_scoring_groups)
        preparation_tasks: set[asyncio.Task[_PreparedGroup]] = set()

        async def schedule() -> None:
            while True:
                await slots.acquire()
                group_id = await self.completed_groups.get()
                group = self.pending_groups.get(group_id, [])
                assert group, f"Completed group {group_id} has no rollouts"
                env_name = group[0].env_name
                env_slot = env_slots[env_name]
                await env_slot.acquire()

                ready_at = self.completed_group_ready_at.pop(group_id, time.perf_counter())
                queue_depth = self.completed_group_queue_depth.pop(group_id, 0)
                prepare_started_at = time.perf_counter()
                queue_delay = prepare_started_at - ready_at
                for rollout in group:
                    rollout.metrics["train_sink/group_queue_delay_seconds"] = queue_delay
                    rollout.metrics["train_sink/group_queue_depth_at_completion"] = float(queue_depth)
                    rollout.metrics["train_sink/group_scoring_concurrency_at_start"] = float(
                        self.scoring_groups_active + 1
                    )

                self.scoring_groups_active += 1
                self.scoring_active = True
                task = asyncio.create_task(self._prepare_group(group_id))
                preparation_tasks.add(task)
                await scheduled.put((group_id, group, task, prepare_started_at, env_slot))

        scheduler = asyncio.create_task(schedule())
        try:
            while True:
                _group_id, group, task, prepare_started_at, env_slot = await scheduled.get()
                try:
                    prepared_group = await task
                    order_wait = time.perf_counter() - prepared_group.prepare_finished_at
                    for rollout in group:
                        rollout.metrics["train_sink/group_prepare_seconds"] = (
                            prepared_group.prepare_finished_at - prepare_started_at
                        )
                        rollout.metrics["train_sink/group_order_wait_seconds"] = order_wait
                    await self._commit_group(prepared_group)
                    finalize_seconds = time.perf_counter() - prepare_started_at
                    for rollout in group:
                        rollout.metrics["train_sink/group_finalize_seconds"] = finalize_seconds
                    if self._batch_ready():
                        await self.ready_batches.put(self.process_batch())
                finally:
                    preparation_tasks.discard(task)
                    self.scoring_groups_active -= 1
                    self.scoring_active = self.scoring_groups_active > 0
                    env_slot.release()
                    slots.release()
                    self.completed_groups.task_done()
                    scheduled.task_done()
        finally:
            scheduler.cancel()
            for task in preparation_tasks:
                task.cancel()
            await asyncio.gather(scheduler, *preparation_tasks, return_exceptions=True)

    def _batch_ready(self) -> bool:
        return (
            len(self.pending_batch) >= self.batch_size
            if self.batch_size is not None
            else self.pending_tokens >= (self.token_batch_size or 0)
        )

    def scoring_gauges(self) -> dict[str, float]:
        return {
            "train_sink/scoring_active": float(self.scoring_active),
            "train_sink/scoring_groups_active": float(self.scoring_groups_active),
            "train_sink/scoring_groups_queued": float(self.completed_groups.qsize()),
            "train_sink/batches_ready": float(self.ready_batches.qsize()),
        }

    async def process_rollout(self, rollout: Rollout) -> None:
        """Build training samples from the rollout's Trace (one per branch), walking the
        message graph. Training is renderer-only across all modes (RL/OPD student, SFT teacher),
        so every node already carries its tokens. Errored rollouts are dropped at the group
        level, so skip them here; untrainable traces never become training data."""
        if rollout.has_error or not rollout.trainable:
            return
        samples = await asyncio.to_thread(
            trace_to_samples,
            rollout,
            env_name=rollout.env_name,
            mm_token_type_ids_mapping=self.mm_token_type_ids_mapping,
        )
        rollout.samples = samples or []
        # Arrival phase: rollout-local scoring (raw reward, echo observation
        # weighting, opd/opsd reference logprobs) runs as soon as the rollout is
        # tokenized — before its group is complete.
        await self.train_envs.get(rollout.env_name).algorithm.finalize_rollout(rollout)

    async def process_group(self, group_id: uuid.UUID) -> None:
        """Prepare and commit one group without cross-group overlap."""
        prepared_group = await self._prepare_group(group_id)
        await self._commit_group(prepared_group)

    async def _prepare_group(self, group_id: uuid.UUID) -> _PreparedGroup:
        """Finalize one GRPO group: drop errored rollouts (the whole group
        when ``requires_group_scoring`` and any failed), then perform scorer
        I/O that is safe to overlap with later groups."""
        group = self.pending_groups.pop(group_id, [])
        self.pending_group_episodes.pop(group_id, None)
        if not group:
            return _PreparedGroup(group_id, [], [], None, None, 0, prepare_finished_at=time.perf_counter())
        env_name = group[0].env_name
        task_idx = group[0].task.data.idx
        survivors = [r for r in group if not r.has_error]
        num_errored = len(group) - len(survivors)

        # Group-scoring envs: any failure makes survivors' rewards unsafe
        # (computed relative to the missing ones)
        env = self.train_envs.get(env_name)
        if num_errored > 0 and env.requires_group_scoring:
            return _PreparedGroup(
                group_id,
                group,
                survivors,
                env,
                task_idx,
                num_errored,
                dropped_reason="group-scored partial",
                prepare_finished_at=time.perf_counter(),
            )
        # Untrainable traces carry no samples and must not skew the group baseline.
        survivors = [r for r in survivors if r.trainable]
        if not survivors:
            return _PreparedGroup(
                group_id,
                group,
                survivors,
                env,
                task_idx,
                num_errored,
                dropped_reason="no trainable survivors",
                prepare_finished_at=time.perf_counter(),
            )

        prepared_scoring = await env.algorithm.prepare_group_scoring(survivors)
        return _PreparedGroup(
            group_id,
            group,
            survivors,
            env,
            task_idx,
            num_errored,
            prepared_scoring=prepared_scoring,
            prepare_finished_at=time.perf_counter(),
        )

    async def _commit_group(self, prepared_group: _PreparedGroup) -> None:
        """Apply scoring state, filters, and batching in completed-group order."""
        group = prepared_group.group
        if not group:
            return
        # Window membership follows ordered group finalization, not arrival.
        for rollout in group:
            self.pending_rollouts.append(rollout)

        env = prepared_group.env
        assert env is not None
        env_name = group[0].env_name
        task_idx = prepared_group.task_idx
        num_errored = prepared_group.num_errored
        survivors = prepared_group.survivors
        if prepared_group.dropped_reason is not None:
            get_logger().debug(
                f"Finished group | env={env_name} task_idx={task_idx} | "
                f"rollouts={len(group)} (errored={num_errored}) | dropped: {prepared_group.dropped_reason}"
            )
            return

        # Advantages + per-sample wire stamping (advantage stream, loss
        # routing) are the algorithm's job (finalize_group); the sink only
        # owns the grouping mechanics.
        await env.algorithm.finalize_group(survivors, prepared=prepared_group.prepared_scoring)

        # The env has a single sampling temperature; fan it out per token
        # (context tokens are masked out, so their temperature is don't-care).
        temperature = env.sampling_args["temperature"]
        for r in survivors:
            for sample in r.samples:
                sample.temperatures = [temperature] * len(sample.token_ids)

        if self.pre_filters:
            apply_filters(self.pre_filters, survivors)
        filtered_by_name: dict[str, int] = {}
        num_filtered = 0
        for r in survivors:
            self.pre_filter_seen += 1
            if r.is_filtered:
                self.pre_filter_dropped += 1
                num_filtered += 1
                for name, hit in r.filter_results.items():
                    if hit:
                        self.pre_filter_dropped_by_name[name] = self.pre_filter_dropped_by_name.get(name, 0) + 1
                        filtered_by_name[name] = filtered_by_name.get(name, 0) + 1
                continue
            # Reset annotations so the post-batch filter pass starts clean
            r.filter_results = {}
            r.is_filtered = False
            self.pending_batch.append(r)
            if self.token_batch_size is not None:
                self.pending_tokens += payload_tokens(r)

        # Per-group summary. One line per finalized group; per-filter
        # detection breakdown lives at debug level in ``apply_filters``
        rewards = [r.reward for r in survivors]
        avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
        filter_str = ", ".join(f"{n}={c}" for n, c in filtered_by_name.items()) if filtered_by_name else "—"
        get_logger().debug(
            f"Finished group | env={env_name} task_idx={task_idx} | "
            f"rollouts={len(group)} (errored={num_errored}, filtered={num_filtered}) | "
            f"reward={avg_reward:.4f} | filters: {filter_str}"
        )

    def process_batch(self) -> TrainBatch:
        """Pop a cohort off ``pending_batch`` (by rollout count when
        ``batch_size`` is set, by token count when ``token_batch_size`` is
        set), apply post-batch filter annotations, and assemble the
        trainer-bound ``TrainingSample`` list. Overflow stays for the next
        batch."""
        if self.batch_size is not None:
            cohort = self.pending_batch[: self.batch_size]
            self.pending_batch = self.pending_batch[self.batch_size :]
        else:
            assert self.token_batch_size is not None
            cut = 0
            running = 0
            for i, r in enumerate(self.pending_batch):
                running += payload_tokens(r)
                cut = i + 1
                if running >= self.token_batch_size:
                    break
            cohort = self.pending_batch[:cut]
            self.pending_batch = self.pending_batch[cut:]
            self.pending_tokens -= running

        if self.post_filters:
            apply_filters(self.post_filters, cohort)

        shipped_by_env: dict[str, list[Rollout]] = defaultdict(list)
        for rollout in cohort:
            if not rollout.is_filtered:
                shipped_by_env[rollout.env_name].append(rollout)
        for env_name, rollouts in shipped_by_env.items():
            self.train_envs.get(env_name).algorithm.finalize_batch(rollouts)

        # Samples are pre-built by ``process_rollout``; ``process_group`` already stamped the
        # advantage stream and loss routing on each sample. Filtered rollouts don't ship.
        samples: list[TrainingSample] = [sample for r in cohort if not r.is_filtered for sample in r.samples]

        # ``rollouts`` is the observation window — every rollout of every group finalized since the
        # last ship (errored + filtered + survivors) — while ``samples`` is the shipped cohort's
        # trainable payload. ``rollouts.effective`` / ``rollouts.metrics`` derive the clean subset +
        # metric views on demand. Reset the window only when the batch actually ships (non-empty
        # samples) — an empty batch is dropped unlogged by the orchestrator, so keep accumulating its
        # finalized groups (and any overflow) into the next shipped batch's window.
        rollouts = self.pending_rollouts
        batch = TrainBatch(
            rollouts=rollouts,
            samples=samples,
            pre_filter_seen=self.pre_filter_seen,
            pre_filter_dropped=self.pre_filter_dropped,
            pre_filter_dropped_by_name=dict(self.pre_filter_dropped_by_name),
        )
        if samples:
            self.pending_rollouts = TrainRollouts()
            self.pre_filter_seen = 0
            self.pre_filter_dropped = 0
            self.pre_filter_dropped_by_name.clear()
        return batch
