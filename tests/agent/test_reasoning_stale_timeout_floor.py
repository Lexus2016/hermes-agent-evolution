"""Regression tests for the reasoning-model stale-timeout floor (issue #52217).

Reasoning models (Nemotron 3 Ultra, OpenAI o1/o3, Anthropic Opus 4.x
thinking, DeepSeek R1, Qwen QwQ, xAI Grok reasoning) routinely exceed
the 180s / 90s chat-model stale-timeout defaults during their
thinking phase.  Hermes's default cloud-stream stale detector
(``HERMES_STREAM_STALE_TIMEOUT`` = 180s) and non-stream detector
(``HERMES_API_CALL_STALE_TIMEOUT`` = 90s) both fire before the
upstream proxy's idle timeout on a healthy reasoning stream.  Result:
the user sees ``API call failed after 3 retries: [Errno 32] Broken
pipe`` for every Nemotron 3 Ultra turn.

These tests pin the floor's behavior:

1. ``get_reasoning_stale_timeout_floor`` returns the right floor for
   every key in the allowlist, ``None`` for every negative case
   (gpt-4o, olmo-1, etc.), and longest-substring-first wins on
   shared prefixes (``o3-mini-`` > ``o3-``).
2. The non-stream resolver at
   ``run_agent.py:AIAgent._resolved_api_call_stale_timeout_base``
   consults the floor at priority 4 (after explicit user config,
   provider config, and env var; before the 90s default), and
   keeps it implicit so the local-endpoint short-circuit in
   ``_compute_non_stream_stale_timeout`` remains active. Explicitly configured
   local timeouts and cloud reasoning-model floors remain finite.
3. The stream stale-timeout resolution (mirrored here as in
   ``test_stream_read_timeout_floor.py`` because the real builder
   lives inside a worker thread) consults the floor after the
   context-size scaling block, raising the timeout for reasoning
   models without lowering it for non-reasoning models.
"""

from __future__ import annotations

from pathlib import Path

import pytest



# ── pure-function resolver ────────────────────────────────────────────────


@pytest.mark.parametrize("model,expected", [
    # NVIDIA Nemotron reasoning family (longest keys first).
    ("nvidia/nemotron-3.5-lightning-30b-a3b", 300.0),
    ("nvidia/nemotron-3-ultra-550b-a55b", 600.0),
    ("nvidia/nemotron-3-super-120b-a12b", 600.0),
    ("nvidia/nemotron-3-nano-30b-a3b", 300.0),
    # DeepSeek R1 + DeepSeek reasoner + V4 reasoning series.
    # R1/reasoner genuinely need the extended thinking phase (600s).
    # V4 turns in this fleet complete in 3-9s (agent.log latency), so the
    # 600s floor only made a hung provider call stall the whole turn —
    # evolution issue #81: v4-flash floor lowered to the stream
    # stale-detector default (180s), v4-pro keeps headroom at 300s.
    ("deepseek/deepseek-r1", 600.0),
    ("deepseek/deepseek-r1-distill-llama-70b", 600.0),
    ("deepseek/deepseek-reasoner", 600.0),
    ("deepseek/deepseek-v4-flash", 180.0),
    ("deepseek/deepseek-v4-pro", 300.0),
    ("deepseek-v4-flash-free", 180.0),   # catalog -free variant inherits via separator anchor
    # Version-less canonical Flash id from the 2026-09 Flash refresh —
    # ``deepseek-v4-flash`` still aliases onto it server-side.
    ("deepseek/deepseek-flash", 180.0),
    ("deepseek-flash", 180.0),
    # Qwen QwQ + Qwen3 thinking variants (qwen3 family entry matches all).
    ("qwen/qwq-32b-preview", 300.0),
    ("qwen/qwen3-235b-a22b-thinking", 180.0),
    ("qwen/qwen3-32b", 180.0),
    # OpenAI o-series — each variant enumerated explicitly.
    # Longest match wins (o3-mini beats o3 on shared prefix).
    ("openai/o1", 600.0),
    ("openai/o1-mini", 600.0),
    ("openai/o1-pro", 600.0),
    ("openai/o1-preview", 600.0),
    ("openai/o3", 600.0),
    ("openai/o3-pro", 600.0),
    ("openai/o3-mini", 300.0),
    ("openai/o4-mini", 300.0),
    # Anthropic Claude 4.x thinking variants.
    ("anthropic/claude-opus-4-6", 240.0),
    ("anthropic/claude-opus-4-20250514", 240.0),
    ("anthropic/claude-sonnet-4.5", 180.0),
    ("anthropic/claude-sonnet-4.6", 180.0),
    # xAI Grok reasoning variants — explicit, not bare `grok`.
    ("x-ai/grok-4-fast-reasoning", 300.0),
    ("x-ai/grok-4.20-reasoning", 300.0),
    ("x-ai/grok-4.5", 300.0),
    ("x-ai/grok-4.6", 300.0),
    ("x-ai/grok-4-fast-non-reasoning", 180.0),
    # Thinking Machines Inkling — family entry covers -small and the
    # OpenRouter :free / :batch SKU suffixes (":" is a slug separator
    # in the right anchor, same as "-").
    ("thinkingmachines/inkling", 300.0),
    ("thinkingmachines/inkling:free", 300.0),
    ("thinkingmachines/inkling-small:free", 300.0),
])
def test_reasoning_stale_timeout_floor_positive_cases(model, expected):
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor
    assert get_reasoning_stale_timeout_floor(model) == expected, (
        f"get_reasoning_stale_timeout_floor({model!r}) should return "
        f"{expected}; bare substrings and shared prefixes must not "
        f"over-match community derivatives."
    )


@pytest.mark.parametrize("model", [
    # Non-reasoning chat models — no floor.
    "gpt-4o",
    "gpt-5",
    "claude-3-5-sonnet-20240620",
    "llama-3.3-70b-instruct",
    "gemini-2.5-pro",
    # Start-of-slug anchor traps — the slug must be at the START of
    # the bare model name (after aggregator-prefix strip).  Bare
    # substring matching would over-match these.
    "olmo-1",
    "olmo-13b",
    "llama-4-70b-o1-preview",     # embedded `o1-preview`, NOT start of slug
    "some-model-o3-mini-fork",    # embedded `o3-mini`, NOT start of slug
    # Bare "grok" must not over-match non-reasoning Grok SKUs.
    "x-ai/grok-3",
    "x-ai/grok-4",
    "x-ai/grok-4-0709",
    "x-ai/grok-code-fast-1",
    # Qwen2 must not match Qwen3 (different family).
    "qwen2-72b-instruct",
    # Non-reasoning DeepSeek chat must not match the v4 reasoning entries.
    "deepseek-chat",
    "deepseek/deepseek-chat",
    "some-deepseek-v4-flash",     # embedded v4 slug, NOT start of slug
    # Empty / None / non-string inputs — must return None, not raise.
    "",
    None,
    12345,
    [],
])
def test_reasoning_stale_timeout_floor_negative_cases(model):
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor
    assert get_reasoning_stale_timeout_floor(model) is None, (
        f"get_reasoning_stale_timeout_floor({model!r}) must return None "
        f"for non-reasoning models and start-of-slug-anchor traps."
    )


def test_longest_substring_wins_on_shared_prefix():
    """`o3-mini` must beat `o3` so the smaller floor applies."""
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor
    # o3-mini (7 chars) wins over o3 (2 chars) on shared prefix.
    assert get_reasoning_stale_timeout_floor("openai/o3-mini") == 300.0
    assert get_reasoning_stale_timeout_floor("openai/o3") == 600.0
    # Even with deep aggregator prefix chains the model name resolves
    # correctly (start-of-slug anchor + rsplit('/') strip).
    assert get_reasoning_stale_timeout_floor("openrouter/openai/o3-mini") == 300.0
    assert get_reasoning_stale_timeout_floor("openrouter/anthropic/claude-opus-4-6") == 240.0



def test_nemotron_super_reasoning_floor_matches_existing_super_family():
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor as floor

    assert floor("nvidia/nemotron-3.5-super-vl-120b-a12b") == floor("nvidia/nemotron-3-super-120b-a12b") is not None


def test_floor_matching_is_vendor_prefix_and_variant_suffix_transparent():
    """A routed/vendor-prefixed or -variant/:sku slug resolves to its family's floor,
    while a look-alike community derivative does not match at all."""
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor as floor

    assert floor("openai/o3-mini") == floor("o3-mini") is not None
    assert floor("gpt-5.6-sol-900k") == floor("gpt-5.6-sol") is not None
    assert floor("thinkingmachines/inkling:free") == floor("thinkingmachines/inkling") is not None
    assert floor("openai/gpt-4o") is None


def test_minimax_m2_reasoning_models_get_floor_but_non_reasoning_minimax_does_not():
    """MiniMax M2.x thinks >180s before first content (#62353); VL/chat variants don't."""
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor as floor

    assert floor("minimax/minimax-m2.7") == floor("minimax-m2.5") == 300.0
    for slug in ("minimax/minimax-vl", "minimax-chat", "some-minimax-m2-fork"):
        assert floor(slug) is None, slug


def test_mythos_models_get_their_fable_twins_floor():
    """Mythos models have the same specs as their Fable twins, so they need the same floor."""
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor as floor

    for mythos in ("claude-mythos-5-2", "anthropic/claude-mythos-5.2", "claude-mythos-5-1"):
        assert floor(mythos) == floor(mythos.replace("mythos", "fable")) is not None, mythos


# ── integration: _resolved_api_call_stale_timeout_base ─────────────────────


def _write_config(tmp_path: Path, body: str) -> None:
    (tmp_path / "config.yaml").write_text(body or "{}\n", encoding="utf-8")


def _make_agent(tmp_path: Path, **overrides):
    from run_agent import AIAgent
    kwargs = dict(
        model="gpt-5.5",
        provider="openai-codex",
        api_key="sk-dummy",
        base_url="https://chatgpt.com/backend-api/codex",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        platform="cli",
    )
    kwargs.update(overrides)
    return AIAgent(**kwargs)


def test_reasoning_floor_applies_to_nemotron_3_ultra(monkeypatch, tmp_path):
    """Nemotron 3 Ultra without explicit config gets the 600s floor."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, "")

    # Clear any cached config from prior tests in this session.
    import importlib
    from hermes_cli import config as cfg_mod, timeouts as to_mod
    importlib.reload(cfg_mod)
    importlib.reload(to_mod)

    agent = _make_agent(
        tmp_path,
        provider="nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        model="nvidia/nemotron-3-ultra-550b-a55b",
    )
    base, implicit = agent._resolved_api_call_stale_timeout_base()
    assert base == 600.0
    assert implicit is False, (
        "Reasoning-model floor must return uses_implicit_default=False "
        "so the local-endpoint short-circuit in "
        "_compute_non_stream_stale_timeout does not disable detection "
        "for users running reasoning models on a local NIM endpoint."
    )


def test_reasoning_floor_applies_to_opus_4_thinking(monkeypatch, tmp_path):
    """Anthropic Opus 4.x thinking gets the 240s floor without explicit config."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, "")

    import importlib
    from hermes_cli import config as cfg_mod, timeouts as to_mod
    importlib.reload(cfg_mod)
    importlib.reload(to_mod)

    agent = _make_agent(
        tmp_path,
        provider="anthropic",
        base_url="https://api.anthropic.com",
        model="claude-opus-4-6",
    )
    base, implicit = agent._resolved_api_call_stale_timeout_base()
    assert base == 240.0
    assert implicit is False


def test_reasoning_floor_never_overrides_explicit_user_config(monkeypatch, tmp_path):
    """Explicit per-model stale_timeout_seconds wins over the floor.

    Regression guard for the invariant: explicit user config > reasoning
    floor > env var > default. If a user sets stale_timeout_seconds: 60
    on Nemotron 3 Ultra, that's what fires — even though the floor
    would otherwise be 600s.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    _write_config(tmp_path, """\
providers:
  nvidia:
    models:
      nvidia/nemotron-3-ultra-550b-a55b:
        stale_timeout_seconds: 60
""")
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)

    import importlib
    from hermes_cli import config as cfg_mod, timeouts as to_mod
    importlib.reload(cfg_mod)
    importlib.reload(to_mod)

    agent = _make_agent(
        tmp_path,
        provider="nvidia",
        base_url="https://integrate.api.nvidia.com/v1",
        model="nvidia/nemotron-3-ultra-550b-a55b",
    )
    base, implicit = agent._resolved_api_call_stale_timeout_base()
    assert base == 60.0, (
        "Explicit user stale_timeout_seconds must override the "
        "reasoning-model floor; the user knows their environment."
    )
    assert implicit is False


def test_reasoning_floor_loses_to_env_var_when_no_floor_match(monkeypatch, tmp_path):
    """For a non-reasoning model, env var still wins over the 90s default."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMES_API_CALL_STALE_TIMEOUT", "300")
    _write_config(tmp_path, "")

    import importlib
    from hermes_cli import config as cfg_mod, timeouts as to_mod
    importlib.reload(cfg_mod)
    importlib.reload(to_mod)

    agent = _make_agent(
        tmp_path,
        provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-5.5",  # not in the floor allowlist
    )
    base, implicit = agent._resolved_api_call_stale_timeout_base()
    assert base == 300.0
    assert implicit is False


def test_non_reasoning_model_keeps_default(monkeypatch, tmp_path):
    """GPT-5 (non-reasoning) without env var / config -> 90s default, implicit."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, "")

    import importlib
    from hermes_cli import config as cfg_mod, timeouts as to_mod
    importlib.reload(cfg_mod)
    importlib.reload(to_mod)

    agent = _make_agent(
        tmp_path,
        provider="openai",
        base_url="https://api.openai.com/v1",
        model="gpt-5.5",
    )
    base, implicit = agent._resolved_api_call_stale_timeout_base()
    assert base == 90.0
    assert implicit is True


def test_automatic_reasoning_floor_preserves_local_nonstream_opt_out(
    monkeypatch, tmp_path
):
    """Local endpoint + automatic floor: fork semantics keep detection ON.

    The fork deliberately reports a reasoning-model floor as
    uses_implicit_default=False (a deliberate per-model mitigation, not a
    fallback default), which means the local-endpoint short-circuit does NOT
    disable stale detection for floor models — a user running a reasoning
    model on a local NIM endpoint keeps the finite watchdog instead of the
    legacy inf opt-out. Non-floor models on local endpoints keep the opt-out.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, "")

    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)

    agent = _make_agent(
        tmp_path,
        provider="openai-api",
        base_url="http://localhost:5001/v1",
        model="Qwen3.8-27B",
    )

    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor
    floor = get_reasoning_stale_timeout_floor("Qwen3.8-27B")
    base, implicit = agent._resolved_api_call_stale_timeout_base()
    if floor is not None:
        # Floor model: finite detection, floor value, explicit-like flag.
        assert base == floor
        assert implicit is False
        assert agent._compute_non_stream_stale_timeout(
            {"messages": [{"role": "user", "content": "analyze this program"}]}
        ) == floor
    else:
        assert base == 90.0
        assert implicit is True
        assert agent._compute_non_stream_stale_timeout(
            {"messages": [{"role": "user", "content": "analyze this program"}]}
        ) == float("inf")


def test_automatic_reasoning_floor_remains_finite_for_cloud_endpoint(
    monkeypatch, tmp_path
):
    """The local opt-out must not disable the same floor for hosted models."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, "")

    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)

    agent = _make_agent(
        tmp_path,
        provider="openai-api",
        base_url="https://models.example.com/v1",
        model="Qwen3.8-27B",
    )

    assert agent._compute_non_stream_stale_timeout({"messages": []}) == 180.0


def test_explicit_local_reasoning_timeout_remains_finite(monkeypatch, tmp_path):
    """A user-configured local timeout must continue to override the opt-out."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, "")

    import run_agent
    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: 420.0)

    agent = _make_agent(
        tmp_path,
        provider="openai-api",
        base_url="http://localhost:5001/v1",
        model="Qwen3.8-27B",
    )

    assert agent._compute_non_stream_stale_timeout({"messages": []}) == 420.0


def test_gpt_5_6_floor_reaches_non_stream_and_stream_resolvers(monkeypatch, tmp_path):
    """Small GPT-5.6 requests get the reasoning floor on both request paths."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_API_CALL_STALE_TIMEOUT", raising=False)
    _write_config(tmp_path, "")

    import run_agent
    from agent.chat_completion_helpers import _cloud_stale_timeout
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor

    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: None)
    agent = _make_agent(tmp_path, model="gpt-5.6-sol")

    assert agent._resolved_api_call_stale_timeout_base() == (600.0, False)
    assert _cloud_stale_timeout(180.0, {"model": "gpt-5.6-sol", "input": "small"}) == 600.0
    assert get_reasoning_stale_timeout_floor("vendor/my-gpt-5.6-sol") is None
    assert get_reasoning_stale_timeout_floor("gpt-5.60-sol") is None
    # Non-reasoning OpenAI chat line stays on the defaults (#103802 control case).
    for chat_model in ("gpt-4.1", "gpt-4o", "gpt-5.1-chat-latest"):
        assert get_reasoning_stale_timeout_floor(chat_model) is None
        assert _cloud_stale_timeout(180.0, {"model": chat_model, "input": "small"}) == 180.0

    monkeypatch.setattr(run_agent, "get_provider_stale_timeout", lambda *a, **k: 900.0)
    assert agent._resolved_api_call_stale_timeout_base() == (900.0, False)
    assert _cloud_stale_timeout(900.0, {"model": "gpt-5.6-sol", "input": "small"}) == 900.0


def test_explicit_provider_stale_timeout_wins_over_context_tier_and_reasoning_floor(monkeypatch, tmp_path):
    """``providers.<id>.stale_timeout_seconds`` must be able to SHORTEN patience (#115024):
    a 60s explicit value on a >50k-token request for a reasoning model stays 60s, while the
    same request with no explicit value still gets the 240s tier / 600s floor (control)."""
    from types import SimpleNamespace

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_STREAM_STALE_TIMEOUT", raising=False)
    from agent.chat_completion_helpers import _derive_stream_stale_timeout

    api_kwargs = {"model": "gpt-5.6-sol", "messages": [{"role": "user", "content": "word " * 60_000}]}
    agent = SimpleNamespace(provider="custom", model="gpt-5.6-sol", base_url="https://api.example.invalid/v1")

    _write_config(tmp_path, "providers:\n  custom:\n    stale_timeout_seconds: 60\n")
    assert _derive_stream_stale_timeout(agent, api_kwargs) == 60.0

    _write_config(tmp_path, "")
    assert _derive_stream_stale_timeout(agent, api_kwargs) == 600.0

# ── stream-side mirror (the real builder lives in a worker thread) ────────


def _resolve_stream_stale_timeout(
    model: str | None,
    base_url: str,
    est_tokens: int,
    stale_base: float = 180.0,
) -> float:
    """Mirror of the stale-stream resolution in agent/chat_completion_helpers.py.

    Kept in lockstep with the production code at lines 2539-2575 of
    agent/chat_completion_helpers.py.  When that block changes, this
    mirror must change too — the failing-test signal is the divergence.
    """
    from agent.model_metadata import is_local_endpoint
    from agent.reasoning_timeouts import get_reasoning_stale_timeout_floor

    # Provider-configured stale timeout wins (mirrors get_provider_stale_timeout).
    if stale_base != 180.0:
        pass  # In production this is sourced from config; here we parameterize.

    if stale_base == 180.0 and base_url and is_local_endpoint(base_url):
        return float("inf")

    if est_tokens > 100_000:
        timeout = max(stale_base, 300.0)
    elif est_tokens > 50_000:
        timeout = max(stale_base, 240.0)
    else:
        timeout = stale_base

    # Reasoning-model floor (the new branch this PR adds).
    floor = get_reasoning_stale_timeout_floor(model)
    if floor is not None:
        timeout = max(timeout, floor)
    return timeout


def test_stream_stale_timeout_floor_for_nemotron_3_ultra():
    """Small-context Nemotron 3 Ultra without explicit config -> 600s floor.

    Without the floor, this would be 180s (the default), which is shorter
    than NVIDIA NIM's ~120s upstream idle kill — guaranteeing broken pipe.
    """
    timeout = _resolve_stream_stale_timeout(
        model="nvidia/nemotron-3-ultra-550b-a55b",
        base_url="https://integrate.api.nvidia.com/v1",
        est_tokens=10_000,
    )
    assert timeout == 600.0


def test_stream_stale_timeout_floor_never_lowers_existing():
    """The floor raises; it never lowers the existing context-size tier."""
    # 120k-token conversation on a reasoning model -> context tier already
    # raises to 300s; floor (600s) takes it to 600s.
    timeout = _resolve_stream_stale_timeout(
        model="nvidia/nemotron-3-ultra-550b-a55b",
        base_url="https://integrate.api.nvidia.com/v1",
        est_tokens=120_000,
    )
    assert timeout == 600.0

    # 60k tokens on Opus 4 -> context tier raises to 240s; floor keeps 240s.
    timeout = _resolve_stream_stale_timeout(
        model="anthropic/claude-opus-4-6",
        base_url="https://api.anthropic.com",
        est_tokens=60_000,
    )
    assert timeout == 240.0


def test_stream_stale_timeout_unchanged_for_non_reasoning_models():
    """gpt-4o on a small context still gets the 180s default — no behavior change."""
    timeout = _resolve_stream_stale_timeout(
        model="gpt-4o",
        base_url="https://api.openai.com/v1",
        est_tokens=5_000,
    )
    assert timeout == 180.0
