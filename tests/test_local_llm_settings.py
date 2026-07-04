"""Regression tests for `get_completions_settings` (local LLM defaults).

Covers #3379: the function used to return the module-level default dict by
reference, so per-request mutations from local LLM wrappers (webui, vllm,
koboldcpp, llamacpp, lmstudio, ollama) leaked into every subsequent request in
the same process. These tests are pure / deterministic (no DB, no LLM calls).
"""

import pytest

from letta.local_llm.settings import settings as settings_module
from letta.local_llm.settings.settings import get_completions_settings


@pytest.fixture
def isolated_letta_dir(monkeypatch, tmp_path):
    """Point LETTA_DIR at an empty temp dir so the user's real ~/.letta is not touched."""
    monkeypatch.setattr(settings_module, "LETTA_DIR", str(tmp_path))
    return tmp_path


def test_returns_independent_object_each_call(isolated_letta_dir):
    """Each call must return a fresh dict, not an alias of the module-level default."""
    first = get_completions_settings()
    second = get_completions_settings()

    assert first is not second


def test_request_specific_mutation_does_not_leak(isolated_letta_dir):
    """Mutating a returned settings dict (as every local LLM wrapper does) must not
    affect subsequent calls — the core #3379 bug."""
    first = get_completions_settings()
    first["prompt"] = "FIRST_PROMPT_SHOULD_NOT_BE_DEFAULT"
    first["max_tokens"] = 123

    second = get_completions_settings()

    assert "prompt" not in second
    assert "max_tokens" not in second


def test_mutation_does_not_corrupt_module_level_default(isolated_letta_dir):
    """Mutating a returned dict must not write back into the shared module-level defaults."""
    from letta.local_llm.settings.simple import settings as simple_settings

    snapshot = copy_of(simple_settings)

    returned = get_completions_settings()
    returned["prompt"] = "LEAKED_INTO_DEFAULT"
    returned["stop"] = ["overwritten"]

    # The module-level default must be untouched.
    assert simple_settings == snapshot
    assert simple_settings.get("prompt") is None
    # The returned copy is independent, so its mutation stays local.
    assert returned["prompt"] == "LEAKED_INTO_DEFAULT"


def test_deterministic_mirostat_nested_shared_list_is_isolated(isolated_letta_dir):
    """det_miro_settings['stopping_strings'] references simple_settings['stop'] by identity;
    a deep copy must break that link so per-request edits to nested structures don't leak."""
    from letta.local_llm.settings.simple import settings as simple_settings

    det = get_completions_settings(defaults="deterministic_mirostat")

    # The returned copy's stopping_strings must NOT be the same object as simple_settings['stop'].
    assert det["stopping_strings"] is not simple_settings["stop"]

    # Mutating the nested list on the returned copy must not touch the module default.
    stop_snapshot = list(simple_settings["stop"])
    det["stopping_strings"].append("INJECTED_REQUEST_SPECIFIC_STOP")

    assert simple_settings["stop"] == stop_snapshot


def test_none_defaults_returns_empty_independent_dict(isolated_letta_dir):
    first = get_completions_settings(defaults=None)
    first["foo"] = "bar"

    second = get_completions_settings(defaults=None)

    assert first is not second
    assert "foo" not in second


def copy_of(d: dict) -> dict:
    import copy as _copy

    return _copy.deepcopy(d)
