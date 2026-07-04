"""Regression test for BedrockProvider encrypted credentials (#3386).

Self-contained: `aioboto3` is replaced with a fake module via sys.modules, so no
AWS credentials / network access is required.
"""

import sys
import types

import pytest

from letta.schemas.providers.bedrock import BedrockProvider


class _RecordingSecret:
    """Stand-in Secret that records when its plaintext is requested."""

    def __init__(self, plaintext: str):
        self._plaintext = plaintext
        self.calls = 0

    async def get_plaintext_async(self):
        self.calls += 1
        return self._plaintext


@pytest.fixture
def fake_aioboto3(monkeypatch):
    """Install a fake aioboto3 module whose Session.client records the boto kwargs."""
    captured: dict = {}

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def list_inference_profiles(self):
            return {"inferenceProfileSummaries": []}

    class FakeSession:
        def client(self, service, **kwargs):
            captured["service"] = service
            captured.update(kwargs)
            return FakeClient()

    session_mod = types.ModuleType("aioboto3.session")
    session_mod.Session = FakeSession
    aioboto3_mod = types.ModuleType("aioboto3")
    aioboto3_mod.session = session_mod

    monkeypatch.setitem(sys.modules, "aioboto3", aioboto3_mod)
    monkeypatch.setitem(sys.modules, "aioboto3.session", session_mod)
    return captured


@pytest.mark.asyncio
async def test_encrypted_credentials_are_decrypted(fake_aioboto3):
    """#3386: when only access_key_enc / api_key_enc are populated, discovery must pass the
    decrypted AWS credentials to boto, not None."""
    access_secret = _RecordingSecret("AKIAEXAMPLE")
    secret_key = _RecordingSecret("secret-key-example")

    provider = BedrockProvider(name="bedrock", region="us-east-1")
    object.__setattr__(provider, "access_key_enc", access_secret)
    object.__setattr__(provider, "api_key_enc", secret_key)

    await provider.list_llm_models_async()

    assert access_secret.calls == 1
    assert secret_key.calls == 1
    assert fake_aioboto3["service"] == "bedrock"
    assert fake_aioboto3["region_name"] == "us-east-1"
    assert fake_aioboto3["aws_access_key_id"] == "AKIAEXAMPLE"
    assert fake_aioboto3["aws_secret_access_key"] == "secret-key-example"


@pytest.mark.asyncio
async def test_no_credentials_passes_none(fake_aioboto3):
    """A provider without any credentials must still pass None (falls back to boto's chain)."""
    provider = BedrockProvider(name="bedrock", region="us-east-1")

    await provider.list_llm_models_async()

    assert fake_aioboto3["aws_access_key_id"] is None
    assert fake_aioboto3["aws_secret_access_key"] is None
