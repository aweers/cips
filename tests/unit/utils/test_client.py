import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
from verifiers.v1.clients.config import EvalClientConfig

from prime_rl.configs.shared import ClientConfig
from prime_rl.inference.vllm.prompt_logprobs import PromptLogprobRequest
from prime_rl.utils.client import PrefillScorer, _is_retryable_lora_error, load_lora_adapter, setup_clients


def test_is_retryable_lora_error_returns_true_for_404():
    response = MagicMock()
    response.status_code = 404
    error = httpx.HTTPStatusError("Not found", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is True


def test_is_retryable_lora_error_returns_true_for_500():
    response = MagicMock()
    response.status_code = 500
    error = httpx.HTTPStatusError("Server error", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is True


def test_is_retryable_lora_error_returns_false_for_400():
    response = MagicMock()
    response.status_code = 400
    error = httpx.HTTPStatusError("Bad request", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is False


def test_is_retryable_lora_error_returns_false_for_non_http_error():
    assert _is_retryable_lora_error(ValueError("some error")) is False


def test_load_lora_adapter_succeeds_on_first_attempt():
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_client.post.return_value = mock_response

    asyncio.run(load_lora_adapter([mock_client], "test-lora", Path("/test/path")))

    mock_client.post.assert_called_once_with(
        "/load_lora_adapter",
        json={"lora_name": "test-lora", "lora_path": "/test/path"},
        timeout=httpx.Timeout(connect=10.0, read=30.0, write=60.0, pool=10.0),
    )


def test_setup_clients_assigns_renderer_and_dp_rank_headers():
    from renderers import Qwen3VLRendererConfig

    client_config = ClientConfig(
        base_url=["http://worker-a:8000/v1"],
        api_key_var="PRIME_API_KEY",
        headers={"X-Test": "test"},
        dp_rank_count=2,
        extra_headers_from_state={"X-Session-ID": "session_id"},
    )

    renderer_settings = Qwen3VLRendererConfig()
    clients = setup_clients(
        client_config,
        client_type="renderer",
        renderer_config=renderer_settings,
    )

    assert [client.type for client in clients] == ["train", "train"]
    assert [client.renderer for client in clients] == [renderer_settings, renderer_settings]
    assert [client.renderer_model_name for client in clients] == [None, None]
    assert [client.base_url for client in clients] == ["http://worker-a:8000/v1"] * 2
    assert [client.headers["X-data-parallel-rank"] for client in clients] == ["0", "1"]
    assert clients[0].headers["X-Test"] == "test"


def test_setup_clients_assigns_renderer_model_name():
    from renderers import Qwen3VLRendererConfig

    client_config = ClientConfig(
        base_url=["http://worker-a:8000/v1"],
        api_key_var="PRIME_API_KEY",
    )

    clients = setup_clients(
        client_config,
        client_type="renderer",
        renderer_config=Qwen3VLRendererConfig(),
        renderer_model_name="Qwen/Qwen3-VL-4B-Instruct",
    )

    assert clients[0].renderer_model_name == "Qwen/Qwen3-VL-4B-Instruct"


def test_setup_clients_preserves_chat_client_defaults():
    client_config = ClientConfig(
        base_url=["http://worker-a:8000/v1"],
        api_key_var="PRIME_API_KEY",
    )

    clients = setup_clients(client_config)

    assert clients == [
        EvalClientConfig(
            api_key_var="PRIME_API_KEY",
            base_url="http://worker-a:8000/v1",
            headers={},
        )
    ]


def test_prefill_scorer_deduplicates_requests_and_keeps_prefixes_on_one_endpoint(monkeypatch):
    clients_by_url = {}

    class _FakeBatchClient:
        def __init__(self, base_url):
            self.base_url = base_url
            self.calls = []

        async def post(self, url, *, cast_to, body):
            self.calls.append({"url": url, "cast_to": cast_to, "body": body})
            results = []
            for request in body["requests"]:
                target = request["token_ids"][request["target_start"] : request["target_end"]]
                results.append({"logprob": float(sum(target))})
            return httpx.Response(
                status_code=200,
                json={"results": results},
                request=httpx.Request("POST", url, json=body),
            )

    scorer = PrefillScorer()

    def client_for(config):
        client = clients_by_url.get(config.base_url)
        if client is None:
            client = clients_by_url[config.base_url] = _FakeBatchClient(config.base_url)
        return client

    monkeypatch.setattr(scorer, "_client", client_for)
    configs = [
        EvalClientConfig(base_url="http://scorer-0/v1"),
        EvalClientConfig(base_url="http://scorer-1/v1"),
    ]
    requests = [
        PromptLogprobRequest(token_ids=[1, 2, 10], target_start=2, target_end=3),
        PromptLogprobRequest(token_ids=[1, 2, 10], target_start=2, target_end=3),
        PromptLogprobRequest(token_ids=[1, 2, 11], target_start=2, target_end=3),
        PromptLogprobRequest(token_ids=[9, 8, 12], target_start=2, target_end=3),
    ]

    results = asyncio.run(scorer.score_spans(configs, "scorer-model", requests, max_concurrency=3))

    assert [result.logprob for result in results] == [10.0, 10.0, 11.0, 12.0]
    sent = [
        request for client in clients_by_url.values() for call in client.calls for request in call["body"]["requests"]
    ]
    assert len(sent) == 3
    prefix_endpoints = {}
    for base_url, client in clients_by_url.items():
        for call in client.calls:
            for request in call["body"]["requests"]:
                prefix = tuple(request["token_ids"][: request["target_start"]])
                prefix_endpoints.setdefault(prefix, set()).add(base_url)
    assert all(len(endpoints) == 1 for endpoints in prefix_endpoints.values())
