"""Lyber-hosted uncensored models for Hermes Agent."""

from providers import register_provider
from providers.base import ProviderProfile


class LyberProfile(ProviderProfile):
    """Use Lyber's Chat Completions reasoning control without changing defaults."""

    def build_api_kwargs_extras(self, *, reasoning_config=None, model=None, **context):
        if not reasoning_config:
            return {}, {}
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        if reasoning_config.get("enabled") is False or effort in {"none", "false", "disabled"}:
            effort = "none"
        if model in {"hy4-abliterated", "ergo-abliterated"}:
            if effort == "none":
                raise ValueError(f"{model} has always-on reasoning; choose another Lyber model to disable it.")
            effort = "high"
        if not effort:
            return {}, {}
        return {}, {"reasoning_effort": effort}


FAST_MODEL = "deepseek-v4.1-flash-1214-fast-abliterated"

MODELS = (
    "ling-3.2-flash-abliterated",
    "qwen4-35b-a3b-abliterated",
    "kimi-k31-pro-abliterated",
    "deepseek-v4.1-flash-1214-abliterated",
    "hy4-abliterated",
    "ling-3.1-flash-abliterated",
    "ergo-abliterated",
)

register_provider(LyberProfile(
    name="lyber",
    aliases=("lyber-ai",),
    display_name="Lyber",
    description="Lyber-hosted uncensored and abliterated models",
    signup_url="https://www.lyber.ai/start/",
    env_vars=("LYBER_API_KEY",),
    base_url="https://api.lyber.ai/v1",
    api_mode="chat_completions",
    auth_type="api_key",
    default_aux_model="ling-3.2-flash-abliterated",
    fallback_models=MODELS,
    model_capabilities={
        model: {
            "supports_tools": True,
            "supports_reasoning": True,
            # Kimi's published limits depend on the active route.
            **({"context_window": 1_040_000 if model in (FAST_MODEL, "cyberseek-1214") else 1_048_576}
               if model != "kimi-k31-pro-abliterated" else {}),
            **({"supports_vision": True} if model in {
                "qwen4-35b-a3b-abliterated", "ling-3.2-flash-abliterated",
                "deepseek-v4.1-flash-1214-abliterated", "cyberseek-1214", FAST_MODEL,
            } else {}),
        }
        for model in (*MODELS, "cyberseek-1214", FAST_MODEL)
    },
))
