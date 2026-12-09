"""Integration contracts against an installed Hermes checkout; no live inference."""

import io
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LYBER_API_KEY", "synthetic-lyber-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "wrong-provider-key")
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1")
    target = tmp_path / "plugins" / "lyber"
    target.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1]
    for name in ("__init__.py", "plugin.yaml"):
        shutil.copyfile(source / name, target / name)
    from providers import get_provider_profile

    return get_provider_profile("lyber")


def test_installed_provider_resolves_own_credentials_and_picker(profile):
    from hermes_cli.models import list_available_providers, parse_model_input
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from providers import get_provider_profile

    assert profile is not None
    assert get_provider_profile("lyber-ai") is profile
    resolved = resolve_runtime_provider(requested="lyber")
    assert resolved["provider"] == "lyber"
    assert resolved["api_key"] == "synthetic-lyber-key"
    assert resolved["base_url"] == "https://api.lyber.ai/v1"
    assert resolved["api_mode"] == "chat_completions"
    assert any(p["id"] == "lyber" for p in list_available_providers())
    assert parse_model_input("lyber:ling-3.2-flash-abliterated", "openrouter") == (
        "lyber", "ling-3.2-flash-abliterated",
    )


def test_missing_lyber_key_does_not_use_other_provider_key(profile, monkeypatch):
    from hermes_cli.auth import AuthError
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.delenv("LYBER_API_KEY")
    with pytest.raises(AuthError, match="LYBER_API_KEY"):
        resolve_runtime_provider(requested="lyber")


def test_catalog_uses_authenticated_models_endpoint(profile):
    payload = {"data": [{"id": "ling-3.2-flash-abliterated"}]}
    with patch("hermes_cli.urllib_security.open_credentialed_url", return_value=io.BytesIO(
        json.dumps(payload).encode(),
    )) as request:
        models = profile.fetch_models(api_key="synthetic-lyber-key")
    assert models == ["ling-3.2-flash-abliterated"]
    req = request.call_args.args[0]
    assert req.full_url == "https://api.lyber.ai/v1/models"
    assert req.get_header("Authorization") == "Bearer synthetic-lyber-key"


def test_transport_preserves_tool_history_and_explicit_output_budget(profile):
    from agent.transports.chat_completions import ChatCompletionsTransport

    messages = [
        {"role": "user", "content": "Read the result."},
        {"role": "assistant", "content": None, "reasoning_content": "Use the tool.",
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "42"},
    ]
    tool = {"type": "function", "function": {
        "name": "lookup", "parameters": {"type": "object", "properties": {}, "required": []},
    }}
    for model in profile.fallback_models:
        kwargs = ChatCompletionsTransport().build_kwargs(
            model=model, messages=messages, tools=[tool], provider_profile=profile,
            base_url=profile.base_url, max_tokens=32768,
            max_tokens_param_fn=lambda n: {"max_tokens": n}, reasoning_config=None,
        )
        assert kwargs["model"] == model
        assert kwargs["max_tokens"] == 32768
        assert kwargs["tools"] == [tool]
        assert kwargs["messages"][1]["reasoning_content"] == "Use the tool."
        assert kwargs["messages"][1]["tool_calls"][0]["id"] == "call_1"
        assert kwargs["messages"][2]["tool_call_id"] == "call_1"
        assert "reasoning_effort" not in kwargs


def test_explicit_reasoning_and_capabilities_reach_hermes(profile):
    from agent.models_dev import get_model_capabilities
    from agent.transports.chat_completions import ChatCompletionsTransport

    kwargs = ChatCompletionsTransport().build_kwargs(
        model="ling-3.2-flash-abliterated", messages=[{"role": "user", "content": "Hi"}],
        tools=None, provider_profile=profile, base_url=profile.base_url,
        reasoning_config={"enabled": False},
    )
    assert kwargs["reasoning_effort"] == "none"
    caps = get_model_capabilities("lyber", "ling-3.2-flash-abliterated", config={})
    assert caps.supports_tools is True
    assert caps.supports_vision is True
    assert caps.context_window == 1_048_576
    for model in ("hy4-abliterated", "ergo-abliterated"):
        with pytest.raises(ValueError, match="always-on reasoning"):
            profile.build_api_kwargs_extras(model=model, reasoning_config={"enabled": False})
        assert profile.build_api_kwargs_extras(
            model=model, reasoning_config={"enabled": True, "effort": "medium"},
        ) == ({}, {"reasoning_effort": "high"})
