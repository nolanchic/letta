"""Regression tests for VLLMProvider model discovery (#3384, #3385).

Self-contained: `openai_get_model_list_async` is monkeypatched, so no live vLLM
server is required. Covers:

- #3384: discovery no longer raises KeyError when /v1/models omits `max_model_len`
- #3385: discovery decrypts `api_key_enc` instead of passing the deprecated `api_key`
"""

import pytest

from letta.schemas.providers.vllm import VLLMProvider


class _RecordingSecret:
    """Stand-in Secret that records when its plaintext is requested."""

    def __init__(self, plaintext: str):
        self._plaintext = plaintext
        self.calls = 0

    async def get_plaintext_async(self):
        self.calls += 1
        return self._plaintext


@pytest.fixture
def patched_model_list(monkeypatch):
    captured: dict = {}

    async def fake_model_list(base_url, api_key=None, *args, **kwargs):
        captured["base_url"] = base_url
        captured["api_key"] = api_key
        return captured.get("response", {"data": []})

    monkeypatch.setattr("letta.llm_api.openai.openai_get_model_list_async", fake_model_list)
    return captured


@pytest.mark.asyncio
async def test_missing_max_model_len_uses_default(patched_model_list):
    """#3384: a vanilla OpenAI-shaped model list (no max_model_len) must not crash discovery."""
    patched_model_list["response"] = {"data": [{"id": "llama", "object": "model", "created": 1, "owned_by": "vllm"}]}

    provider = VLLMProvider(name="vllm", base_url="http://localhost:8000")
    configs = await provider.list_llm_models_async()

    assert len(configs) == 1
    # Falls back to the same default SGLangProvider uses (32768), so the two OpenAI-compatible
    # providers behave identically when the field is missing.
    assert configs[0].context_window == 32768
    assert configs[0].model == "llama"


@pytest.mark.asyncio
async def test_present_max_model_len_is_respected(patched_model_list):
    """Sanity check: when vLLM does report max_model_len, it is used."""
    patched_model_list["response"] = {"data": [{"id": "llama", "max_model_len": 8192}]}

    provider = VLLMProvider(name="vllm", base_url="http://localhost:8000")
    configs = await provider.list_llm_models_async()

    assert configs[0].context_window == 8192


@pytest.mark.asyncio
async def test_encrypted_api_key_is_decrypted(patched_model_list):
    """#3385: when only api_key_enc is populated, discovery must send the decrypted key,
    not None."""
    patched_model_list["response"] = {"data": [{"id": "llama", "max_model_len": 8192}]}
    secret = _RecordingSecret("SECRET_TOKEN")

    provider = VLLMProvider(name="vllm", base_url="http://localhost:8000")
    object.__setattr__(provider, "api_key_enc", secret)

    await provider.list_llm_models_async()

    assert secret.calls == 1
    assert patched_model_list["api_key"] == "SECRET_TOKEN"


@pytest.mark.asyncio
async def test_no_credentials_sends_none(patched_model_list):
    """Local instances with no key must still send api_key=None (no auth)."""
    patched_model_list["response"] = {"data": [{"id": "llama", "max_model_len": 8192}]}

    provider = VLLMProvider(name="vllm", base_url="http://localhost:8000")
    await provider.list_llm_models_async()

    assert patched_model_list["api_key"] is None
