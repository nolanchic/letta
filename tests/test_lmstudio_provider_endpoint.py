"""Regression tests for the LMStudio provider endpoint handling (#3383).

Self-contained: `openai_get_model_list_async` is monkeypatched, so no live LM
Studio server is required.
"""

import pytest

from letta.schemas.providers.lmstudio import LMStudioOpenAIProvider


@pytest.fixture
def patched_model_list(monkeypatch):
    """Patch the OpenAI model-list helper used inside the provider methods and
    record the base URL it was called with."""

    captured: dict = {}

    async def fake_model_list(base_url, *args, **kwargs):
        captured["base_url"] = base_url
        return {
            "data": [
                {
                    "id": "local-model",
                    "type": "llm",
                    "max_context_length": 4096,
                    "compatibility_type": "gguf",
                }
            ]
        }

    monkeypatch.setattr(
        "letta.llm_api.openai.openai_get_model_list_async",
        fake_model_list,
    )
    return captured


@pytest.mark.parametrize(
    "base_url, expected",
    [
        ("http://localhost:1234/v1", "http://localhost:1234/v1"),
        ("http://localhost:1234/v1/", "http://localhost:1234/v1"),
        ("http://localhost:1234", "http://localhost:1234/v1"),
    ],
)
def test_inference_endpoint_url_uses_v1(base_url, expected):
    provider = LMStudioOpenAIProvider(name="lmstudio_openai", base_url=base_url)
    assert provider.inference_endpoint_url == expected


def test_model_list_still_queries_api_v0(patched_model_list):
    """Model discovery must keep hitting LM Studio's /api/v0/models endpoint."""
    provider = LMStudioOpenAIProvider(name="lmstudio_openai", base_url="http://localhost:1234/v1")
    import asyncio

    asyncio.run(provider.list_llm_models_async())

    assert patched_model_list["base_url"] == "http://localhost:1234/api/v0"


@pytest.mark.asyncio
async def test_generated_llm_config_uses_v1_endpoint(patched_model_list):
    """The generated LLMConfig must point at the OpenAI-compatible /v1 inference endpoint,
    not the /api/v0 model-list endpoint — the core #3383 bug."""
    provider = LMStudioOpenAIProvider(name="lmstudio_openai", base_url="http://localhost:1234/v1")
    configs = await provider.list_llm_models_async()

    assert len(configs) == 1
    cfg = configs[0]
    assert cfg.model_endpoint == "http://localhost:1234/v1"
    assert "/api/v0" not in cfg.model_endpoint


@pytest.mark.asyncio
async def test_generated_embedding_config_uses_v1_endpoint(monkeypatch):
    """EmbeddingConfig must also use the /v1 inference endpoint."""

    async def fake_model_list(base_url, *args, **kwargs):
        return {"data": [{"id": "embed-model", "type": "embeddings", "max_context_length": 2048}]}

    monkeypatch.setattr("letta.llm_api.openai.openai_get_model_list_async", fake_model_list)

    provider = LMStudioOpenAIProvider(name="lmstudio_openai", base_url="http://localhost:1234/v1")
    configs = await provider.list_embedding_models_async()

    assert len(configs) == 1
    assert configs[0].embedding_endpoint == "http://localhost:1234/v1"
    assert "/api/v0" not in configs[0].embedding_endpoint
