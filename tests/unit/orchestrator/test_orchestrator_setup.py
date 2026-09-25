import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from renderers import Qwen3VLRendererConfig

from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.utils import setup_policy_inference_pool
from prime_rl.utils.async_utils import safe_cancel


def test_setup_policy_inference_pool_uses_renderer_when_enabled():
    async def run() -> None:
        tokenizer = object()
        renderer_settings = Qwen3VLRendererConfig()
        config = SimpleNamespace(
            model=SimpleNamespace(
                client=SimpleNamespace(base_url=["http://localhost:8000/v1"]),
                name="policy-model",
            ),
            renderer=renderer_settings,
            pool_size=None,
            any_policy_sourced=True,
        )
        renderer = object()
        inference_pool = object()

        with (
            patch("renderers.base.create_renderer", return_value=renderer) as create_renderer_mock,
            patch(
                "prime_rl.orchestrator.utils.setup_inference_pool",
                new=AsyncMock(return_value=inference_pool),
            ) as setup_pool_mock,
        ):
            returned_renderer, returned_pool = await setup_policy_inference_pool(
                config=config,
                tokenizer=tokenizer,
            )

        assert returned_renderer is renderer
        assert returned_pool is inference_pool
        create_renderer_mock.assert_called_once_with(tokenizer, renderer_settings)
        setup_pool_mock.assert_awaited_once_with(
            config.model.client,
            model_name="policy-model",
            train_client_type="renderer",
            eval_client_type="openai_chat_completions",
            renderer_config=renderer_settings,
            pool_size=None,
        )

    asyncio.run(run())


def test_setup_policy_inference_pool_keeps_renderer_without_policy_sampling():
    """Frozen-sourced runs (e.g. sft) have no train env sampling from the live
    policy, but training is renderer-only: the renderer is still built and the
    pool is wired with the renderer train client. ``any_policy_sourced`` only
    flips the log line, not the pool setup."""

    async def run() -> None:
        tokenizer = object()
        renderer_settings = Qwen3VLRendererConfig()
        config = SimpleNamespace(
            model=SimpleNamespace(
                client=SimpleNamespace(base_url=["http://localhost:8000/v1"]),
                name="policy-model",
            ),
            renderer=renderer_settings,
            pool_size=None,
            any_policy_sourced=False,
        )
        renderer = object()
        inference_pool = object()

        with (
            patch("renderers.base.create_renderer", return_value=renderer) as create_renderer_mock,
            patch(
                "prime_rl.orchestrator.utils.setup_inference_pool",
                new=AsyncMock(return_value=inference_pool),
            ) as setup_pool_mock,
        ):
            returned_renderer, returned_pool = await setup_policy_inference_pool(
                config=config,
                tokenizer=tokenizer,
            )

        assert returned_renderer is renderer
        assert returned_pool is inference_pool
        create_renderer_mock.assert_called_once_with(tokenizer, renderer_settings)
        setup_pool_mock.assert_awaited_once_with(
            config.model.client,
            model_name="policy-model",
            train_client_type="renderer",
            eval_client_type="openai_chat_completions",
            renderer_config=renderer_settings,
            pool_size=None,
        )

    asyncio.run(run())


def test_train_sink_group_worker_overlaps_ingestion_and_preserves_order():
    async def run() -> None:
        sink = object.__new__(TrainSink)
        sink.completed_groups = asyncio.Queue(maxsize=2)
        sink.completed_group_ready_at = {}
        sink.completed_group_queue_depth = {}
        sink.pending_groups = {
            "first": [SimpleNamespace(env_name="math", metrics={})],
            "second": [SimpleNamespace(env_name="math", metrics={})],
        }
        sink.ready_batches = asyncio.Queue(maxsize=1)
        sink.scoring_group_limits = {"math": 2}
        sink.max_concurrent_scoring_groups = 2
        sink.scoring_groups_active = 0
        sink.scoring_active = False

        first_started = asyncio.Event()
        second_started = asyncio.Event()
        release_first = asyncio.Event()
        committed = []

        async def prepare_group(group_id):
            if group_id == "first":
                first_started.set()
                await release_first.wait()
            else:
                second_started.set()
            return SimpleNamespace(group_id=group_id, prepare_finished_at=time.perf_counter())

        async def commit_group(prepared_group):
            committed.append(prepared_group.group_id)

        batch = object()
        sink._prepare_group = prepare_group
        sink._commit_group = commit_group
        sink._batch_ready = MagicMock(side_effect=[False, True])
        sink.process_batch = MagicMock(return_value=batch)

        worker = asyncio.create_task(sink.run_group_worker())
        try:
            await sink.completed_groups.put("first")
            await first_started.wait()
            await asyncio.wait_for(sink.completed_groups.put("second"), timeout=1)
            await asyncio.wait_for(second_started.wait(), timeout=1)

            assert sink.scoring_active
            assert sink.scoring_groups_active == 2
            assert committed == []

            release_first.set()
            assert await asyncio.wait_for(sink.ready_batches.get(), timeout=1) is batch
            await asyncio.wait_for(sink.completed_groups.join(), timeout=1)

            assert committed == ["first", "second"]
            assert not sink.scoring_active
            assert sink.scoring_groups_active == 0
            sink.process_batch.assert_called_once_with()
        finally:
            await safe_cancel(worker)

    asyncio.run(run())
