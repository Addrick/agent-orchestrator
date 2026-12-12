# tests/persona/test_persona.py

import pytest
from src.persona import Persona
from config import global_config
from src.tools.definitions import get_all_tool_definitions

# Use known values for the default limits in tests
TEST_DEFAULT_HISTORY_MESSAGES = 15
TEST_DEFAULT_TOKEN_LIMIT = 4096


@pytest.fixture(autouse=True)
def patch_global_config(monkeypatch):
    """Fixture to ensure consistent default limits for all tests."""
    monkeypatch.setattr(global_config, 'DEFAULT_HISTORY_MESSAGES', TEST_DEFAULT_HISTORY_MESSAGES)
    monkeypatch.setattr(global_config, 'DEFAULT_TOKEN_LIMIT', TEST_DEFAULT_TOKEN_LIMIT)


@pytest.fixture
def base_persona_args():
    """Provides a dictionary of basic arguments to create a Persona."""
    return {
        "persona_name": "tester",
        "model_name": "test_model",
        "prompt": "You are a test persona."
    }


@pytest.fixture
def persona(base_persona_args):
    """Provides a standard Persona instance for tests."""
    return Persona(**base_persona_args)


# --- Initialization Tests ---

def test_persona_initialization_with_all_values(base_persona_args):
    """Tests that a Persona is created correctly when all values are provided."""
    p = Persona(
        **base_persona_args,
        history_messages=10,
        display_name_in_chat=True
    )
    assert p.get_name() == "tester"
    assert p.get_history_messages() == 10
    assert p.should_display_name_in_chat() is True


def test_persona_initialization_defaults_context_length(base_persona_args):
    """
    Tests that context_length defaults to the global config if the argument is None.
    This is a critical test for our new logic.
    """
    p = Persona(**base_persona_args, history_messages=None)
    assert p.get_history_messages() == TEST_DEFAULT_HISTORY_MESSAGES


def test_persona_initialization_uses_provided_zero_context(base_persona_args):
    """Tests that an explicit context_length of 0 is respected during initialization."""
    p = Persona(**base_persona_args, history_messages=0)
    assert p.get_history_messages() == 0


def test_persona_initialization_sanitizes_token_limit(base_persona_args):
    """Tests that the constructor sanitizes invalid or missing token_limit values."""
    # Test initialization with an invalid string like "none"
    p_invalid_str = Persona(**base_persona_args, token_limit="none")
    assert p_invalid_str.get_response_token_limit() == TEST_DEFAULT_TOKEN_LIMIT

    # Test initialization with None
    p_none = Persona(**base_persona_args, token_limit=None)
    assert p_none.get_response_token_limit() == TEST_DEFAULT_TOKEN_LIMIT


# --- Setter Tests for context_length ---

def test_set_context_length_valid(persona):
    """Tests setting a valid, non-zero context length."""
    result = persona.set_history_messages(5)
    assert result == 5
    assert persona.get_history_messages() == 5


def test_set_context_length_zero(persona):
    """Tests that setting context length to 0 is a valid operation."""
    result = persona.set_history_messages(0)
    assert result == 0
    assert persona.get_history_messages() == 0


def test_set_context_length_invalid(persona):
    """
    Tests that setting an invalid context length (e.g., a string) causes it to
    revert to the global default.
    """
    persona.set_history_messages(99)  # Start with a known value
    result = persona.set_history_messages("invalid_string")
    assert result == TEST_DEFAULT_HISTORY_MESSAGES
    assert persona.get_history_messages() == TEST_DEFAULT_HISTORY_MESSAGES


# --- Setter Tests for Other Attributes ---


def test_set_display_name(persona):
    """Tests the setter for display_name_in_chat."""
    assert persona.should_display_name_in_chat() is False
    persona.set_display_name_in_chat(True)
    assert persona.should_display_name_in_chat() is True


def test_set_prompt(persona):
    """Tests the setter for the prompt."""
    new_prompt = "This is a new prompt."
    persona.set_prompt(new_prompt)
    assert persona.get_prompt() == new_prompt


def test_set_model_name(persona):
    """Tests the setter for the model name."""
    new_model = "gpt-5"
    persona.set_model_name(new_model)
    assert persona.get_model_name() == new_model


def test_default_model_sentinel_resolves(base_persona_args, monkeypatch):
    """A persona authored with model_name="default" inherits DEFAULT_MODEL_NAME
    at runtime, while the raw value (for save + UI) stays the sentinel."""
    monkeypatch.setattr(global_config, "DEFAULT_MODEL_NAME", "gemini-3.1-flash-lite")
    args = {**base_persona_args, "model_name": "default"}
    p = Persona(**args)
    assert p.get_raw_model_name() == "default"
    assert p.get_model_name() == "gemini-3.1-flash-lite"
    # The engine config carries the resolved id (never the sentinel).
    assert p.get_config_for_engine()["model_name"] == "gemini-3.1-flash-lite"
    # Tracks the global default if it changes.
    monkeypatch.setattr(global_config, "DEFAULT_MODEL_NAME", "gemini-2.5-flash")
    assert p.get_model_name() == "gemini-2.5-flash"


def test_concrete_model_name_not_resolved(base_persona_args):
    """A concrete id passes through untouched — only the "default" literal is a
    sentinel."""
    p = Persona(**{**base_persona_args, "model_name": "gemini-2.5-flash"})
    assert p.get_raw_model_name() == "gemini-2.5-flash"
    assert p.get_model_name() == "gemini-2.5-flash"


def test_set_response_token_limit(persona):
    """Tests valid, invalid, and edge cases for setting token limit."""
    assert persona.set_response_token_limit(500) == 500
    assert persona.get_response_token_limit() == 500
    # Test the minimum value enforcement
    assert persona.set_response_token_limit(50) == 100
    assert persona.get_response_token_limit() == 100
    # Test invalid value falls back to default, not None
    assert persona.set_response_token_limit("invalid") == TEST_DEFAULT_TOKEN_LIMIT
    assert persona.get_response_token_limit() == TEST_DEFAULT_TOKEN_LIMIT


def test_set_temperature(persona):
    """Tests valid and invalid values for temperature."""
    assert persona.set_temperature(0.8) == 0.8
    assert persona.get_temperature() == 0.8
    assert persona.set_temperature("invalid") is None
    assert persona.get_temperature() is None


def test_set_top_p(persona):
    """Tests valid and invalid values for top_p."""
    assert persona.set_top_p(0.9) == 0.9
    assert persona.get_top_p() == 0.9
    assert persona.set_top_p("invalid") is None
    assert persona.get_top_p() is None


def test_set_top_k(persona):
    """Tests valid and invalid values for top_k."""
    assert persona.set_top_k(40) == 40
    assert persona.get_top_k() == 40
    assert persona.set_top_k("invalid") is None
    assert persona.get_top_k() is None


# --- Utility Method Tests ---

def test_append_to_prompt(persona):
    """Tests appending text to the existing prompt."""
    initial_prompt = persona.get_prompt()
    persona.append_to_prompt(" More text.")
    assert persona.get_prompt() == initial_prompt + " More text."


def test_get_config_for_engine(base_persona_args):
    """Tests that the engine config dictionary is assembled correctly."""
    p = Persona(
        **base_persona_args,
        token_limit=1024,
        temperature=0.8,
        top_p=0.9,
        top_k=40
    )
    expected_config = {
        "persona_name": "tester",
        "model_name": "test_model",
        "max_output_tokens": 1024,
        "temperature": 0.8,
        "top_p": 0.9,
        "top_k": 40,
        "max_context_tokens": p.get_max_context_tokens(),
    }
    assert p.get_config_for_engine() == expected_config


# --- Ambient Memory Tests ---

def test_include_ambient_memory_default(base_persona_args):
    """include_ambient_memory defaults to True."""
    p = Persona(**base_persona_args)
    assert p.get_include_ambient_memory() is True


def test_include_ambient_memory_explicit_false(base_persona_args):
    """include_ambient_memory can be set to False."""
    p = Persona(**base_persona_args, include_ambient_memory=False)
    assert p.get_include_ambient_memory() is False


def test_include_ambient_memory_absent_in_config(base_persona_args):
    """When loading from config without the field, defaults to True (backward compat)."""
    # Simulates old config without include_ambient_memory key
    p = Persona(**base_persona_args)
    assert p.get_include_ambient_memory() is True


# --- DP-118: ingest_bank ---

def test_ingest_bank_default_is_none(base_persona_args):
    p = Persona(**base_persona_args)
    assert p.get_ingest_bank() is None


def test_ingest_bank_explicit(base_persona_args):
    p = Persona(**base_persona_args, ingest_bank="custom_bank")
    assert p.get_ingest_bank() == "custom_bank"


def test_ingest_bank_empty_string_normalized_to_none(base_persona_args):
    p = Persona(**base_persona_args, ingest_bank="")
    assert p.get_ingest_bank() is None


# --- Phase 3: max_context_tokens ---

def test_max_context_tokens_default(base_persona_args, monkeypatch):
    monkeypatch.setattr(global_config, 'DEFAULT_MAX_CONTEXT_TOKENS', 131072)
    p = Persona(**base_persona_args)
    assert p.get_max_context_tokens() == 131072


def test_max_context_tokens_explicit(base_persona_args):
    p = Persona(**base_persona_args, max_context_tokens=8192)
    assert p.get_max_context_tokens() == 8192


def test_max_context_tokens_invalid_uses_default(base_persona_args, monkeypatch):
    monkeypatch.setattr(global_config, 'DEFAULT_MAX_CONTEXT_TOKENS', 131072)
    p = Persona(**base_persona_args, max_context_tokens="not-a-number")
    assert p.get_max_context_tokens() == 131072


def test_set_max_context_tokens_clamps_low(base_persona_args):
    p = Persona(**base_persona_args, max_context_tokens=8192)
    p.set_max_context_tokens(50)
    assert p.get_max_context_tokens() == 100


def test_set_max_context_tokens_invalid_resets(base_persona_args, monkeypatch):
    monkeypatch.setattr(global_config, 'DEFAULT_MAX_CONTEXT_TOKENS', 131072)
    p = Persona(**base_persona_args, max_context_tokens=8192)
    p.set_max_context_tokens("garbage")
    assert p.get_max_context_tokens() == 131072



# --- DP-428: max_tool_calls ---

def test_max_tool_calls_unset_follows_global_default(base_persona_args, monkeypatch):
    p = Persona(**base_persona_args)
    assert p.get_max_tool_calls() is None
    monkeypatch.setattr(global_config, 'MAX_TOOL_CALLS', 7)
    assert p.get_effective_max_tool_calls() == 7


def test_max_tool_calls_explicit(base_persona_args):
    p = Persona(**base_persona_args, max_tool_calls=40)
    assert p.get_max_tool_calls() == 40
    assert p.get_effective_max_tool_calls() == 40


def test_max_tool_calls_has_no_upper_cap(base_persona_args):
    """DP-513: the old 100 cap is gone; the runaway guard scales with it."""
    p = Persona(**base_persona_args, max_tool_calls=5000)
    assert p.get_effective_max_tool_calls() == 5000
    assert p.set_max_tool_calls(250) == 250


@pytest.mark.parametrize("bad", ["lots", 0, -3, True, 2.5j])
def test_max_tool_calls_invalid_clears_to_default(base_persona_args, bad):
    p = Persona(**base_persona_args, max_tool_calls=40)
    assert p.set_max_tool_calls(bad) is None
    assert p.get_max_tool_calls() is None


def test_max_tool_calls_none_clears(base_persona_args):
    p = Persona(**base_persona_args, max_tool_calls=40)
    assert p.set_max_tool_calls(None) is None
    assert p.get_effective_max_tool_calls() == global_config.MAX_TOOL_CALLS


# --- DP-491: LTM recall knobs ---

def test_ltm_unset_follows_global_default(base_persona_args, monkeypatch):
    p = Persona(**base_persona_args)
    assert (p.get_ltm_max_items(), p.get_ltm_max_tokens(), p.get_ltm_budget()) == (None, None, None)
    monkeypatch.setattr(global_config, 'MEMORY_MAX_SUMMARIES_IN_CONTEXT', 3)
    assert p.get_effective_ltm_max_items() == 3


@pytest.mark.parametrize("kwargs, getter, expected", [
    ({"ltm_max_items": 1}, "get_ltm_max_items", 1),
    ({"ltm_max_items": 50}, "get_ltm_max_items", 50),
    ({"ltm_max_items": 500}, "get_ltm_max_items", 500),  # DP-513: no upper cap
    ({"ltm_max_items": "12"}, "get_ltm_max_items", 12),
    ({"ltm_max_tokens": 100}, "get_ltm_max_tokens", 100),
    ({"ltm_max_tokens": 32000}, "get_ltm_max_tokens", 32000),
    ({"ltm_max_tokens": 200000}, "get_ltm_max_tokens", 200000),
    ({"ltm_budget": "MID "}, "get_ltm_budget", "mid"),
])
def test_ltm_valid_values_load(base_persona_args, kwargs, getter, expected):
    assert getattr(Persona(**base_persona_args, **kwargs), getter)() == expected


@pytest.mark.parametrize("kwargs, getter", [
    ({"ltm_max_items": 0}, "get_ltm_max_items"),
    ({"ltm_max_items": True}, "get_ltm_max_items"),
    ({"ltm_max_items": "abc"}, "get_ltm_max_items"),
    ({"ltm_max_tokens": 99}, "get_ltm_max_tokens"),
    ({"ltm_budget": "turbo"}, "get_ltm_budget"),
    ({"ltm_budget": 3}, "get_ltm_budget"),
])
def test_ltm_invalid_saved_value_loads_as_default_and_warns(base_persona_args, kwargs, getter, caplog):
    with caplog.at_level("WARNING"):
        p = Persona(**base_persona_args, **kwargs)
    assert getattr(p, getter)() is None
    assert "invalid" in caplog.text


@pytest.mark.parametrize("setter, getter, good, bad", [
    ("set_ltm_max_items", "get_ltm_max_items", 12, 0),
    ("set_ltm_max_items", "get_ltm_max_items", 12, "7.5"),
    ("set_ltm_max_tokens", "get_ltm_max_tokens", 4000, 5),
    ("set_ltm_budget", "get_ltm_budget", "high", "hgih"),
])
def test_ltm_invalid_set_keeps_current_value(base_persona_args, setter, getter, good, bad):
    """A typo never wipes a saved override (unlike max_tool_calls)."""
    p = Persona(**base_persona_args)
    assert getattr(p, setter)(good) is True
    assert getattr(p, setter)(bad) is False
    assert getattr(p, getter)() == good
    assert getattr(p, setter)(None) is True
    assert getattr(p, getter)() is None


# --- provider_extras helpers (Phase E) ---

def test_provider_extra_set_and_get(persona):
    persona.set_provider_extra("kobold", "mirostat", 2)
    assert persona.get_provider_extra("kobold", "mirostat") == 2
    assert persona.get_generation_params().provider_extras == {"kobold": {"mirostat": 2}}


def test_provider_extra_get_unset_returns_none(persona):
    assert persona.get_provider_extra("kobold", "missing") is None
    assert persona.get_provider_extra("nonexistent", "anything") is None


def test_provider_extra_clear_existing_and_prunes_empty_block(persona):
    persona.set_provider_extra("kobold", "rep_pen", 1.1)
    assert persona.clear_provider_extra("kobold", "rep_pen") is True
    assert persona.get_provider_extra("kobold", "rep_pen") is None
    # block pruned when empty
    assert "kobold" not in persona.get_generation_params().provider_extras


def test_provider_extra_clear_missing_returns_false(persona):
    assert persona.clear_provider_extra("kobold", "never_set") is False


def test_provider_extra_clear_keeps_other_keys(persona):
    persona.set_provider_extra("kobold", "a", 1)
    persona.set_provider_extra("kobold", "b", 2)
    persona.clear_provider_extra("kobold", "a")
    assert persona.get_provider_extra("kobold", "b") == 2
    assert persona.get_generation_params().provider_extras == {"kobold": {"b": 2}}


# --- meta_visible (DP-111 / Sprint 4 fan-out) ---

def test_meta_visible_default_false(persona):
    assert persona.get_meta_visible() is False


def test_meta_visible_explicit_true(base_persona_args):
    p = Persona(**base_persona_args, meta_visible=True)
    assert p.get_meta_visible() is True


def test_meta_visible_setter(persona):
    persona.set_meta_visible(True)
    assert persona.get_meta_visible() is True
    persona.set_meta_visible(False)
    assert persona.get_meta_visible() is False


def test_meta_visible_round_trip_save_load(base_persona_args, tmp_path):
    """Round-trip meta_visible through save_personas_to_file → load_personas_from_file."""
    from src.personas.store import save_personas_to_file, load_personas_from_file

    p_visible = Persona(**{**base_persona_args, "persona_name": "visible"}, meta_visible=True)
    p_hidden = Persona(**{**base_persona_args, "persona_name": "hidden"}, meta_visible=False)
    save_file = str(tmp_path / "personas.json")
    save_personas_to_file({"visible": p_visible, "hidden": p_hidden}, set(), file_path_override=save_file)

    loaded = load_personas_from_file(file_path_override=save_file)
    assert loaded["visible"].get_meta_visible() is True
    assert loaded["hidden"].get_meta_visible() is False


def test_meta_visible_absent_in_legacy_config_defaults_false(base_persona_args, tmp_path):
    """A persona JSON without meta_visible (old config file) loads as False."""
    import json
    from src.personas.store import load_personas_from_file

    save_file = tmp_path / "personas.json"
    save_file.write_text(json.dumps({
        "personas": [{
            "name": "legacy",
            "model_name": "m",
            "prompt": "p",
        }],
    }))
    loaded = load_personas_from_file(file_path_override=str(save_file))
    assert loaded["legacy"].get_meta_visible() is False


# --- DP-128: security quarantine (load-but-block) ---

# An insecure tool composition: allow-all exposes web/agent/zammad tools at once,
# tripping the network:read+local:write and pii:read+foreign-egress rules.
# Every tool by name (DP-497 retired '*'): an insecure composition.
_INSECURE_POLICY = {"default": "deny", "ask": [],
                    "allow": [t["function"]["name"] for t in get_all_tool_definitions()
                              if t.get("function", {}).get("name")]}
# Zammad-only is the documented same-origin clean set.
_SECURE_ZAMMAD_TOOLS = [
    "get_ticket_details", "create_ticket", "update_ticket", "search_tickets",
    "add_note_to_ticket", "search_user", "create_user", "update_user",
    "delete_user", "merge_tickets",
]


def test_persona_not_security_blocked_by_default(persona):
    """A persona built without block reasons is not quarantined."""
    assert persona.is_security_blocked() is False
    assert persona.get_security_block_reasons() == []


def test_persona_security_blocked_via_constructor(base_persona_args):
    """security_block_reasons passed at construction quarantines the persona."""
    reasons = ["Insecure composition: network:read + local:write"]
    p = Persona(**base_persona_args, security_block_reasons=reasons)
    assert p.is_security_blocked() is True
    assert p.get_security_block_reasons() == reasons
    # Returned list is a copy — callers can't mutate internal state.
    p.get_security_block_reasons().append("x")
    assert p.get_security_block_reasons() == reasons


def test_revalidate_security_trips_block_on_insecure_policy(base_persona_args):
    """revalidate_persona_security flags an insecure composition even if loaded clean."""
    from src.tools.composition import revalidate_persona_security
    p = Persona(**base_persona_args, service_bindings=["zammad", "agents"],
                tool_policy=_INSECURE_POLICY)
    assert p.is_security_blocked() is False  # constructor does not auto-validate
    assert revalidate_persona_security(p) is True
    assert p.is_security_blocked() is True
    assert p.get_security_block_reasons()


def test_set_enabled_tools_is_a_pure_mutator(base_persona_args):
    """The raw setter does NOT re-validate (internal callers use it freely);
    re-validation is an explicit, operator-edit-boundary concern (DP-128)."""
    p = Persona(**base_persona_args, service_bindings=["zammad", "agents"])
    p.set_enabled_tools(["*"], get_all_tool_definitions())  # insecure composition, but setter stays quiet
    assert p.is_security_blocked() is False


def test_revalidate_clears_quarantine_after_scoping_tools(base_persona_args):
    """A quarantined persona is repaired by scoping tools then re-validating —
    the sequence the `set tools` dev command runs (no restart)."""
    p = Persona(**base_persona_args, service_bindings=["zammad", "agents"],
                tool_policy=_INSECURE_POLICY,
                security_block_reasons=["Insecure composition: network:read + local:write"])
    from src.tools.composition import revalidate_persona_security
    assert p.is_security_blocked() is True
    p.set_enabled_tools(_SECURE_ZAMMAD_TOOLS, get_all_tool_definitions())
    assert revalidate_persona_security(p) is False
    assert p.is_security_blocked() is False
    assert p.get_security_block_reasons() == []


def test_revalidate_trips_block_on_insecure_edit(base_persona_args):
    """Editing a clean persona into an insecure policy then re-validating
    quarantines it."""
    from src.tools.composition import revalidate_persona_security
    p = Persona(**base_persona_args, service_bindings=["zammad"],
                enabled_tools=_SECURE_ZAMMAD_TOOLS, tool_definitions=get_all_tool_definitions())
    assert p.is_security_blocked() is False
    p.set_tool_policy(_INSECURE_POLICY)
    assert revalidate_persona_security(p) is True
    assert p.is_security_blocked() is True


def test_insecure_persona_loads_quarantined_not_dropped(tmp_path):
    """DP-128: an insecure persona LOADS (quarantined) instead of being dropped."""
    import json
    from src.personas.store import load_personas_from_file

    save_file = tmp_path / "personas.json"
    save_file.write_text(json.dumps({"personas": [
        {"name": "bad", "model_name": "m", "prompt": "p",
         "enabled_tools": ["*"], "service_bindings": ["zammad", "agents"]},
        {"name": "good", "model_name": "m", "prompt": "p",
         "enabled_tools": _SECURE_ZAMMAD_TOOLS, "service_bindings": ["zammad"]},
    ]}))
    loaded = load_personas_from_file(file_path_override=str(save_file))
    assert "bad" in loaded, "insecure persona must still load (quarantined), not be dropped"
    assert loaded["bad"].is_security_blocked() is True
    assert loaded["bad"].get_security_block_reasons()
    assert loaded["good"].is_security_blocked() is False


# --- inject_timestamp tests ---

def test_inject_timestamp_default_true(base_persona_args):
    """inject_timestamp defaults to True for user/chat personas."""
    p = Persona(**base_persona_args)
    assert p.get_inject_timestamp() is True


def test_inject_timestamp_explicit_false(base_persona_args):
    """inject_timestamp can be explicitly initialized to False."""
    p = Persona(**base_persona_args, inject_timestamp=False)
    assert p.get_inject_timestamp() is False


def test_inject_timestamp_setter(persona):
    """inject_timestamp has a working setter."""
    assert persona.get_inject_timestamp() is True
    persona.set_inject_timestamp(False)
    assert persona.get_inject_timestamp() is False
    persona.set_inject_timestamp(True)
    assert persona.get_inject_timestamp() is True


def test_inject_timestamp_round_trip_save_load(base_persona_args, tmp_path):
    """Round-trip inject_timestamp through save_personas_to_file → load_personas_from_file."""
    from src.personas.store import save_personas_to_file, load_personas_from_file

    p_inject = Persona(**{**base_persona_args, "persona_name": "inject"}, inject_timestamp=True)
    p_no_inject = Persona(**{**base_persona_args, "persona_name": "no_inject"}, inject_timestamp=False)
    save_file = str(tmp_path / "personas.json")
    save_personas_to_file({"inject": p_inject, "no_inject": p_no_inject}, set(), file_path_override=save_file)

    loaded = load_personas_from_file(file_path_override=save_file)
    assert loaded["inject"].get_inject_timestamp() is True
    assert loaded["no_inject"].get_inject_timestamp() is False


def test_inject_timestamp_absent_in_legacy_config_defaults_true(base_persona_args, tmp_path):
    """A persona JSON without inject_timestamp (old config file) loads as True."""
    import json
    from src.personas.store import load_personas_from_file

    save_file = tmp_path / "personas.json"
    save_file.write_text(json.dumps({
        "personas": [{
            "name": "legacy",
            "model_name": "m",
            "prompt": "p",
        }],
    }))
    loaded = load_personas_from_file(file_path_override=str(save_file))
    assert loaded["legacy"].get_inject_timestamp() is True


@pytest.mark.parametrize("inject", [True, False])
def test_build_wire_messages_system_prompt_carries_no_time(base_persona_args, inject):
    """DP-431: the time moved onto user turns. A clock in the system prompt
    changed token 0 every minute and defeated the local prompt cache."""
    from src.tools.tool_loop import build_wire_messages
    p = Persona(**base_persona_args, inject_timestamp=inject)
    history = [{"role": "user", "content": "hello"}]
    messages = build_wire_messages(p, history)
    assert messages == [
        {"role": "system", "content": "You are a test persona."},
        {"role": "user", "content": "hello"},
    ]




# --- DP-255: Hindsight retain-tuning fields ---

def test_persona_retain_fields_default_to_none(persona):
    """Old persona JSON has none of these fields; they must default to None/neutral."""
    assert persona.get_retain_mission() is None
    assert persona.get_reflect_mission() is None
    assert persona.get_observations_mission() is None
    assert persona.get_enable_observations() is None
    assert persona.get_disposition() is None


def test_persona_retain_fields_present(base_persona_args):
    """When supplied (new config), the fields are stored and readable."""
    p = Persona(
        **base_persona_args,
        retain_mission="Extract durable signal only.",
        reflect_mission="Reason over durable preferences.",
        observations_mission="Consolidate beliefs.",
        enable_observations=True,
        disposition={"skepticism": 4, "literalism": 2, "empathy": 3},
    )
    assert p.get_retain_mission() == "Extract durable signal only."
    assert p.get_reflect_mission() == "Reason over durable preferences."
    assert p.get_observations_mission() == "Consolidate beliefs."
    assert p.get_enable_observations() is True
    assert p.get_disposition() == {"skepticism": 4, "literalism": 2, "empathy": 3}


def test_persona_disposition_sanitizes_and_clamps(base_persona_args):
    """Out-of-range ints clamp to 1-5; unknown keys and bad values are dropped."""
    p = Persona(
        **base_persona_args,
        disposition={"skepticism": 9, "literalism": 0, "empathy": "x", "bogus": 5},
    )
    assert p.get_disposition() == {"skepticism": 5, "literalism": 1}


def test_persona_disposition_empty_is_none(base_persona_args):
    p = Persona(**base_persona_args, disposition={})
    assert p.get_disposition() is None


def test_persona_retain_field_setters(persona):
    persona.set_retain_mission("new mission")
    assert persona.get_retain_mission() == "new mission"
    persona.set_retain_mission(None)
    assert persona.get_retain_mission() is None
    persona.set_enable_observations(False)
    assert persona.get_enable_observations() is False
    persona.set_disposition({"empathy": 7})
    assert persona.get_disposition() == {"empathy": 5}
    persona.set_disposition(None)
    assert persona.get_disposition() is None


def test_persona_retain_fields_roundtrip_through_store(tmp_path, base_persona_args):
    """to_dict -> load preserves the fields; a persona without them omits the keys."""
    from src.personas import store

    tuned = Persona(
        **base_persona_args,
        retain_mission="Tuned retain.",
        disposition={"skepticism": 4},
        enable_observations=True,
    )
    plain = Persona(persona_name="plain", model_name="m", prompt="p")

    serialized = store.to_dict({"tester": tuned, "plain": plain})
    by_name = {e["name"]: e for e in serialized}
    # tuned persona carries the keys
    assert by_name["tester"]["retain_mission"] == "Tuned retain."
    assert by_name["tester"]["disposition"] == {"skepticism": 4}
    assert by_name["tester"]["enable_observations"] is True
    # plain persona (old-style) omits all of them
    assert "retain_mission" not in by_name["plain"]
    assert "disposition" not in by_name["plain"]
    assert "enable_observations" not in by_name["plain"]

    # Round-trip back through the loader.
    save_file = tmp_path / "personas.json"
    save_file.write_text(__import__("json").dumps({"personas": serialized, "models": {}}))
    loaded = store.load_personas_from_file(str(save_file))
    assert loaded["tester"].get_retain_mission() == "Tuned retain."
    assert loaded["tester"].get_disposition() == {"skepticism": 4}
    assert loaded["plain"].get_retain_mission() is None
    assert loaded["plain"].get_disposition() is None


def test_load_persona_json_without_retain_fields(tmp_path):
    """An old persona JSON entry (no retain fields at all) still loads cleanly."""
    from src.personas import store

    old_entry = {
        "personas": [
            {"name": "legacy", "model_name": "m", "prompt": "hello"}
        ],
        "models": {},
    }
    save_file = tmp_path / "old.json"
    save_file.write_text(__import__("json").dumps(old_entry))
    loaded = store.load_personas_from_file(str(save_file))
    assert loaded is not None
    p = loaded["legacy"]
    assert p.get_retain_mission() is None
    assert p.get_enable_observations() is None
    assert p.get_disposition() is None


# --- DP-327: the hypr infra-operator persona (opt-in, not seeded) -----------

HYPR_FILE = "optional_personas/hypr.json"


def _hypr_entry():
    """The hypr definition as it ships — deliberately NOT in the seed file."""
    import json
    import os

    path = os.path.join(global_config.CONFIG_DIR, HYPR_FILE)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)["personas"][0]


def test_hypr_is_not_seeded_into_fresh_deployments():
    """Opt-in on purpose: seeding it would put node power ops on every deploy.

    hypr is the only persona holding the `proxmox` binding, and a park is
    approved by whoever raised it — so persona reachability *is* the authz
    boundary. An operator adds it to a live instance by hand.
    """
    import json
    import os

    path = os.path.join(global_config.CONFIG_DIR, "default_personas.json")
    with open(path, "r", encoding="utf-8") as fh:
        seed = json.load(fh)
    assert not [p for p in seed["personas"] if p.get("name") == "hypr"]


def test_hypr_declares_the_proxmox_binding_and_matching_policy():
    hypr = _hypr_entry()
    assert hypr["name"] == "hypr"
    # DP-265 added the second binding: hf_search/hf_files/install_model/
    # install_status provision a model onto the same node. Ordered pin, because
    # both are deliberate and a third would be a widening nobody reviewed.
    assert hypr["service_bindings"] == ["proxmox", "huggingface"]
    # Binding and tool list are two independent gates (request_builder filters on
    # the binding, ToolPolicy on the names) — a persona with only one of them
    # loads fine and then silently has no tools, so pin both.
    assert hypr["tool_policy"]["default"] == "deny"
    policy = hypr["tool_policy"]
    assert set(policy["allow"]) | set(policy["ask"]) == set(hypr["enabled_tools"])
    # DP-497: the destructive writes ship under ask, so they park.
    assert set(policy["ask"]) == {
        "start_guest", "stop_guest", "reboot_guest", "reboot_node",
        "set_active_model", "install_model",
    }


def test_hypr_enabled_tools_are_all_real_tools_of_its_bindings():
    """Guards the rename/typo case: a tool name that no longer exists is inert.

    Both binding's toolsets, exactly — not a subset. hypr is the only persona
    holding either, so a tool added to one of those modules and not listed here
    is a tool nothing can reach, and one listed here but deleted from the module
    is a silently dead name in the allow list. The portal's LOGS panel reads
    (DP-540) are the exception: the panel reaches them, no persona does.
    """
    from src.tools.tool_defs.huggingface import HUGGINGFACE_TOOLS
    from src.tools.tool_defs.proxmox import PROXMOX_TOOLS

    hypr = _hypr_entry()
    real = {t["function"]["name"] for t in PROXMOX_TOOLS + HUGGINGFACE_TOOLS}
    panel_only = {"list_containers", "container_logs"}
    assert panel_only <= real
    assert set(hypr["enabled_tools"]) == real - panel_only


def test_hypr_holds_no_binding_beyond_the_box_it_operates():
    """Blast radius: the box operator must not also reach zammad/fixr/agents.

    DP-265 widened this by one binding on purpose — `huggingface` provisions
    models onto the very node `proxmox` operates, so it is the same blast
    radius, not a new one. Everything that would cross into another subsystem
    (tickets, code edits, subagents, arbitrary MCP servers) stays out.
    """
    hypr = _hypr_entry()
    assert set(hypr["service_bindings"]) == {"proxmox", "huggingface"}
    assert not set(hypr["service_bindings"]) & {
        "zammad", "fixr", "agents", "voice", "mcp", "proposals",
    }
    assert "*" not in hypr["enabled_tools"]


def test_hypr_prompt_warns_that_it_operates_its_own_host():
    """It operates the node it lives on: stopping the guest derpr runs in kills
    derpr *and* the approval gate that parks its own writes. The prompt has to
    say so, because nothing in the toolset refuses a self-directed power-off."""
    prompt = _hypr_entry()["prompt"]
    assert "YOU RUN ON THE MACHINE YOU OPERATE" in prompt
    assert "approval gate" in prompt
    assert "reboot_node" in prompt


def test_hypr_template_names_no_real_guest_and_keeps_the_operator_slots():
    """The template ships in a public repo, so it must describe roles, not any
    deployment's actual topology — the operator fills the two `<unset>` slots in
    their own instance. A concrete name creeping back in is the regression."""
    prompt = _hypr_entry()["prompt"]
    assert prompt.count("<unset>") == 2
    assert "OPERATOR NOTE" in prompt
    # The lookup is live-state driven, so the template needs no example names at
    # all — and every name that appeared here previously was a real guest.
    assert "pve_status" in prompt


def test_hypr_template_leaves_the_vram_arithmetic_to_the_tool_layer():
    """DP-337. The prompt is the weakest home for a mechanical fact: it is
    unversioned relative to the code, untestable, per-persona — and in this
    deployment hand-maintained in `data/personas.json` on a docker volume, so
    it does not ship with the merge that changes the tools it describes.

    ⚠️ DP-360 REVERSED the destination, not the rule. There is no budget
    equation on `install_model.contextsize` any more and no arithmetic in
    `install_status`'s result: the equation needed a bytes-per-element term
    nothing can source, so all three tool descriptions now point at the
    `gpu_status` measurement instead. What DP-337 established and DP-360 kept
    is that whatever the answer is, it lives with the code that produces it.

    What stays here is the cross-tool routine and the tone, which no single
    tool owns.
    """
    prompt = _hypr_entry()["prompt"]
    assert "VRAM BUDGET." not in prompt
    for gone in ("1010 MiB", "500 MiB", "bytes per element", "n_kv_head"):
        assert gone not in prompt, gone
    # The routine survives: four tools in order, and the tone that makes the
    # choice reviewable by the human who approves it.
    assert "INSTALLING A MODEL." in prompt
    for tool in ("hf_search", "hf_files", "gpu_status", "install_model"):
        assert tool in prompt
    assert "which quant you chose" in prompt
    # DP-360: and it must not ALSO demand the derivation it forbids two
    # sentences later. The prompt asked hypr to say "what it leaves for the KV
    # cache" while telling it not to multiply the header shape into a VRAM
    # figure — one instruction requiring what the other bans, in one paragraph.
    assert "what it leaves for the KV cache" not in prompt
    assert "Do not multiply the header shape" in prompt


def test_hypr_prompt_states_the_free_vs_total_trap_exactly_once():
    """It was in AUDIT FIRST *and* in VRAM BUDGET *and* on the `gpu_status`
    tool — three copies of the subtlest rule in the section, which is how a
    prompt rots into a place facts go to be forgotten. The tool description is
    the copy that ships with the code; the prompt keeps one, in AUDIT FIRST."""
    prompt = _hypr_entry()["prompt"]
    assert prompt.count("Free MiB is the headroom") == 1
    assert "AUDIT FIRST." in prompt


def test_hypr_loads_unquarantined():
    """DP-128 loads a composition-violating persona quarantined rather than
    dropping it — so 'it loaded' is not evidence it works. Assert the empty
    block-reason list explicitly."""
    import os

    from src.personas import store

    loaded = store.load_personas_from_file(
        os.path.join(global_config.CONFIG_DIR, HYPR_FILE)
    )
    assert loaded is not None and "hypr" in loaded
    assert loaded["hypr"].get_security_block_reasons() == []
    assert loaded["hypr"].get_service_bindings() == ["proxmox", "huggingface"]


# --- DP-448: codr, the persistent opencode agent (opt-in, not seeded) --------

CODR_FILE = "optional_personas/codr.json"


def test_codr_loads_unquarantined_on_the_opencode_route_with_no_derpr_tools():
    """opencode runs its own tools on the sandbox, so codr holds none of
    derpr's: a binding or allowed tool here would be offered and never run."""
    import os

    from src.personas import store

    loaded = store.load_personas_from_file(
        os.path.join(global_config.CONFIG_DIR, CODR_FILE)
    )
    assert loaded is not None and "codr" in loaded
    codr = loaded["codr"]
    assert codr.get_security_block_reasons() == []
    assert codr.get_model_name() == "opencode"
    assert codr.get_service_bindings() == []
    assert codr.get_config_for_engine()["persona_name"] == "codr"


def test_codr_is_not_seeded_into_fresh_deployments():
    """It needs a sandbox host and OPENCODE_SERVER_URL; seeded, it would be a
    persona that errors on every message wherever neither exists."""
    import json
    import os

    path = os.path.join(global_config.CONFIG_DIR, "default_personas.json")
    with open(path, "r", encoding="utf-8") as fh:
        seed = json.load(fh)
    assert not [p for p in seed["personas"] if p.get("name") == "codr"]


# --- DP-330: persona origin allowlist --------------------------------------
#
# Config-schema change, so per CLAUDE.md both states are pinned: the key ABSENT
# (every persona file that predates this field) and the key PRESENT.

def _origin(transport="discord", server=None, channel=None, author=None,
            operator=False):
    from src.origin import Origin

    return Origin(transport=transport, server_id=server, channel_id=channel,
                  author_id=author, operator=operator)


def test_origin_allowlist_absent_is_unrestricted(persona):
    """The field's default must leave every existing persona reachable — this
    is what makes the gate a no-op for personas that never opt in."""
    from src.origin import ANONYMOUS

    assert persona.get_origin_allowlist() == []
    assert persona.is_addressable_from(ANONYMOUS) is True
    assert persona.is_addressable_from(_origin(server="999")) is True
    assert persona.is_addressable_from(_origin(transport="portal")) is True


def test_origin_allowlist_present_gates_by_guild(base_persona_args):
    p = Persona(**base_persona_args, origin_allowlist=["12345"])
    assert p.get_origin_allowlist() == ["12345"]
    # bare guild id = whole server, any channel, any author
    assert p.is_addressable_from(
        _origin(server="12345", channel="c1", author="a1")) is True
    assert p.is_addressable_from(
        _origin(server="99999", channel="c1", author="a1")) is False


def test_origin_allowlist_refuses_dms_and_non_discord_transports(base_persona_args):
    """Everything without a gateway-asserted guild fails closed: DMs, the
    portal, gmail/zammad bodies, and internal agent-initiated turns."""
    from src.origin import ANONYMOUS

    p = Persona(**base_persona_args, origin_allowlist=["12345"])
    assert p.is_addressable_from(_origin(server=None, author="a1")) is False
    assert p.is_addressable_from(ANONYMOUS) is False
    for transport in ("portal", "gmail", "zammad", "internal", "test"):
        assert p.is_addressable_from(
            _origin(transport=transport, channel="portal")) is False
    # A forged server_id on a non-Discord transport must not pass either: the
    # portal takes server_id from a caller-supplied request body.
    assert p.is_addressable_from(
        _origin(transport="portal", server="12345")) is False


def test_origin_allowlist_portal_keyword_needs_operator(base_persona_args):
    """DP-439: `portal` admits the web portal, but only an operator-token
    origin. The caller-supplied channel/author/server on a portal origin carry
    no authority, so an anonymous portal call is refused with it listed."""
    p = Persona(**base_persona_args, origin_allowlist=["12345", "portal"])
    assert p.get_origin_allowlist() == ["12345", "portal"]
    assert p.origin_allowlist_is_malformed() is False
    assert p.is_addressable_from(
        _origin(transport="portal", channel="web_ui", operator=True)) is True
    assert p.is_addressable_from(
        _origin(transport="portal", channel="web_ui", operator=False)) is False
    assert p.is_addressable_from(
        _origin(transport="portal", server="12345", operator=False)) is False
    # Discord still gated by guild; the keyword grants nothing there.
    assert p.is_addressable_from(_origin(server="12345")) is True
    assert p.is_addressable_from(_origin(server="portal")) is False
    # Other non-Discord transports stay refused even when operator-flagged.
    for transport in ("gmail", "zammad", "internal", "test"):
        assert p.is_addressable_from(
            _origin(transport=transport, operator=True)) is False


def test_origin_allowlist_portal_only_is_not_unrestricted(base_persona_args):
    """A list of just `portal` closes Discord — it is a restriction, not a
    blank, and it parsed, so it is neither malformed nor unreachable."""
    p = Persona(**base_persona_args, origin_allowlist=["PORTAL"])
    assert p.origin_allowlist_is_unreachable() is False
    assert p.is_addressable_from(_origin(server="12345")) is False
    assert p.is_addressable_from(_origin(transport="portal", operator=True)) is True


def test_origin_allowlist_portal_with_path_is_malformed(base_persona_args):
    """`portal/123` is not a guild called "portal" and not the keyword."""
    p = Persona(**base_persona_args, origin_allowlist=["portal/123"])
    assert p.origin_allowlist_is_unreachable() is True
    assert p.is_addressable_from(_origin(transport="portal", operator=True)) is False
    assert p.is_addressable_from(_origin(server="portal", channel="123")) is False


def test_operator_allowlist_does_not_honour_portal_keyword():
    """The keyword is persona-allowlist grammar only; OPERATOR_ALLOWLIST still
    parses it as an (unmatchable) server id, never as the portal sentinel."""
    from src.origin import PORTAL_ORIGIN_ENTRY, parse_operator_allowlist

    assert PORTAL_ORIGIN_ENTRY not in parse_operator_allowlist("portal")


def test_origin_allowlist_narrows_to_channel_and_author(base_persona_args):
    p = Persona(**base_persona_args, origin_allowlist=["12345/678", "999/*/42"])
    assert p.is_addressable_from(_origin(server="12345", channel="678")) is True
    assert p.is_addressable_from(_origin(server="12345", channel="000")) is False
    assert p.is_addressable_from(
        _origin(server="999", channel="anything", author="42")) is True
    assert p.is_addressable_from(
        _origin(server="999", channel="anything", author="43")) is False


def test_origin_allowlist_drops_malformed_entries(base_persona_args):
    """Fail closed: a wildcard server would grant every guild the bot is in, so
    the shared parser drops it rather than honouring it."""
    p = Persona(**base_persona_args, origin_allowlist=["*", "12345/1/2/3", "77"])
    assert p.get_origin_allowlist() == ["*", "12345/1/2/3", "77"]  # as authored
    assert p.is_addressable_from(_origin(server="12345", channel="1")) is False
    assert p.is_addressable_from(_origin(server="anything")) is False
    assert p.is_addressable_from(_origin(server="77")) is True


def test_set_origin_allowlist_normalizes_and_clears(persona):
    assert persona.set_origin_allowlist(["12345", "9/8/7"]) == ["12345", "9/8/7"]
    assert persona.is_addressable_from(_origin(server="12345")) is True
    # A list whose entries are ALL malformed must not collapse to empty, which
    # means unrestricted — the persona fails closed instead, and says so.
    assert persona.set_origin_allowlist(["*"]) == ["*"]
    assert persona.origin_allowlist_is_malformed() is True
    assert persona.is_addressable_from(_origin(server="12345")) is False
    assert persona.set_origin_allowlist([]) == []
    assert persona.origin_allowlist_is_malformed() is False
    assert persona.get_origin_allowlist() == []


def test_set_and_load_report_the_same_allowlist(base_persona_args, persona):
    """Both write paths run one normalizer, so the field reads back identically
    however it was last written — a persona's on-disk shape must not depend on
    whether it was last edited or last loaded."""
    authored = ["12345/*", "9//7"]
    persona.set_origin_allowlist(authored)
    loaded = Persona(**base_persona_args, origin_allowlist=authored)
    assert persona.get_origin_allowlist() == loaded.get_origin_allowlist()


def test_origin_allowlist_accepts_unquoted_guild_ids(base_persona_args):
    """A Discord guild id is a number, so the natural JSON authoring is
    unquoted. It must not raise — the exception was swallowed by
    load_personas_from_file's blanket except, which dropped EVERY user persona
    and let the next mutating dev command save an empty list over the file."""
    p = Persona(**base_persona_args, origin_allowlist=[347812763093172225])
    assert p.get_origin_allowlist() == ["347812763093172225"]
    assert p.is_addressable_from(_origin(server="347812763093172225")) is True
    assert p.is_addressable_from(_origin(server="99999")) is False


def test_persona_file_with_unquoted_guild_id_still_loads(tmp_path):
    """The end-to-end version of the above: one unquoted number in the file
    must not take the whole persona set down with it."""
    import json

    from src.personas import store

    save_file = tmp_path / "personas.json"
    save_file.write_text(json.dumps({"personas": [
        {"name": "gated", "model_name": "m", "prompt": "p",
         "origin_allowlist": [347812763093172225]},
        {"name": "other", "model_name": "m", "prompt": "p"},
    ], "models": {}}))
    loaded = store.load_personas_from_file(str(save_file))
    assert loaded is not None, "a bad allowlist must not drop every persona"
    assert set(loaded) == {"gated", "other"}
    assert loaded["gated"].is_addressable_from(
        _origin(server="347812763093172225")) is True


def test_origin_allowlist_bare_string_is_one_entry(base_persona_args):
    """`"origin_allowlist": "12345"` (a one-character JSON typo) must not
    explode into one entry per character, which bricked the persona from every
    origin including the intended one."""
    p = Persona(**base_persona_args, origin_allowlist="12345")
    assert p.get_origin_allowlist() == ["12345"]
    assert p.is_addressable_from(_origin(server="12345")) is True
    assert p.is_addressable_from(_origin(server="1")) is False


def test_origin_allowlist_comma_inside_an_entry_never_widens(base_persona_args):
    """Entries are parsed one at a time. Joining them with ',' first let a
    comma pasted INSIDE one entry grant a guild the operator never listed —
    a typo that widens reachability, which this field must never do."""
    p = Persona(**base_persona_args, origin_allowlist=["12345,99999"])
    assert p.is_addressable_from(_origin(server="12345")) is False
    assert p.is_addressable_from(_origin(server="99999")) is False
    assert p.origin_allowlist_is_malformed() is True


def test_origin_allowlist_rejects_non_list_values(base_persona_args):
    """Anything that is not a list/tuple/str fails closed rather than being
    coerced into a policy nobody wrote."""
    p = Persona(**base_persona_args, origin_allowlist={"guild": "12345"})
    assert p.origin_allowlist_is_malformed() is True
    assert p.is_addressable_from(_origin(server="12345")) is False


def test_declared_empty_origin_allowlist_survives_a_save(base_persona_args):
    """A persona shipped with `"origin_allowlist": []` keeps the key on save —
    it is the operator's only in-file hint that the knob exists, and erasing it
    leaves the persona unrestricted with nothing suggesting it could be
    otherwise."""
    from src.personas import store

    declared = Persona(**base_persona_args, origin_allowlist=[])
    never_set = Persona(persona_name="plain", model_name="m", prompt="p")
    assert declared.origin_allowlist_is_declared() is True
    assert never_set.origin_allowlist_is_declared() is False

    by_name = {e["name"]: e for e in
               store.to_dict({"tester": declared, "plain": never_set})}
    assert by_name["tester"]["origin_allowlist"] == []
    assert "origin_allowlist" not in by_name["plain"]


def test_origin_allowlist_roundtrips_through_store(tmp_path, base_persona_args):
    import json

    from src.personas import store

    gated = Persona(**base_persona_args, origin_allowlist=["12345"])
    plain = Persona(persona_name="plain", model_name="m", prompt="p")
    serialized = store.to_dict({"tester": gated, "plain": plain})
    by_name = {e["name"]: e for e in serialized}
    assert by_name["tester"]["origin_allowlist"] == ["12345"]
    # An unrestricted persona keeps its on-disk shape — no new key appears.
    assert "origin_allowlist" not in by_name["plain"]

    save_file = tmp_path / "personas.json"
    save_file.write_text(json.dumps({"personas": serialized, "models": {}}))
    loaded = store.load_personas_from_file(str(save_file))
    assert loaded["tester"].get_origin_allowlist() == ["12345"]
    assert loaded["tester"].is_addressable_from(_origin(server="12345")) is True
    assert loaded["tester"].is_addressable_from(_origin(server="1")) is False
    assert loaded["plain"].get_origin_allowlist() == []
    assert loaded["plain"].is_addressable_from(_origin(server="1")) is True


def test_load_persona_json_without_origin_allowlist(tmp_path):
    """A persona file written before DP-330 loads unrestricted, not blocked."""
    import json

    from src.personas import store

    save_file = tmp_path / "old.json"
    save_file.write_text(json.dumps(
        {"personas": [{"name": "legacy", "model_name": "m", "prompt": "hi"}],
         "models": {}}))
    loaded = store.load_personas_from_file(str(save_file))
    assert loaded["legacy"].get_origin_allowlist() == []
    assert loaded["legacy"].is_addressable_from(_origin(server="1")) is True


def test_system_persona_load_accepts_origin_allowlist(tmp_path, monkeypatch):
    """The system-persona loader is a second, independently maintained call
    into Persona() — a field wired into only one of them is the classic miss."""
    import json

    from src.personas import store

    sys_file = tmp_path / "system.json"
    sys_file.write_text(json.dumps({"personas": [
        {"name": "sysgated", "model_name": "m", "prompt": "p",
         "origin_allowlist": ["12345"]},
        {"name": "sysplain", "model_name": "m", "prompt": "p"},
    ]}))
    monkeypatch.setattr(global_config, "SYSTEM_PERSONA_FILE", str(sys_file))
    loaded = store.load_system_personas_from_file()
    assert loaded["sysgated"].get_origin_allowlist() == ["12345"]
    assert loaded["sysgated"].is_addressable_from(_origin(server="1")) is False
    assert loaded["sysplain"].is_addressable_from(_origin(server="1")) is True


def test_hypr_ships_with_an_empty_origin_allowlist():
    """DP-330: the guild id is the operator's, and this template lives in a
    public repo — it ships with the field present but empty, and the operator
    fills it in their own data/personas.json. `to_dict` keys off the field
    being DECLARED so that empty list survives the first mutating dev
    command."""
    assert _hypr_entry()["origin_allowlist"] == []


def test_hypr_prompt_tells_it_to_anchor_on_an_installed_unit():
    """DP-344. The prompt is where a CROSS-TOOL routine belongs (DP-337's rule),
    and "check what already runs before deriving what might" spans list_models
    and install_model, so no single tool owns it.

    The failure it exists to stop: hypr computed a context budget from a header,
    concluded 32k was the maximum, and never looked at the unit on the same card
    that had been serving 163840 for a fortnight. The mechanical halves of that
    answer are fixed in the tool layer; this is the habit that would have caught
    it anyway.
    """
    prompt = _hypr_entry()["prompt"]
    assert "ANCHOR BEFORE YOU DERIVE." in prompt
    assert "list_models" in prompt
    # The precedence has to be explicit: a running unit outranks an estimate.
    assert "the unit is right and your" in prompt


def test_hypr_prompt_requires_saying_which_numbers_were_read_vs_derived():
    """Asked "are you coming up with that math on the spot or is it in your
    prompt?", hypr answered that it read three architecture values from a tool
    — which it had — without saying that the ~3,500 MiB of "system overhead"
    doing the actual work in its conclusion came from nowhere at all.

    Where each number came from is the question a human asks when they are
    deciding whether to trust the conclusion, so the prompt has to require the
    distinction be volunteered rather than merely not lied about.
    """
    prompt = _hypr_entry()["prompt"]
    assert "which numbers you read from a tool" in prompt
    assert "never present a derived number as something you measured" in prompt


def test_hypr_template_still_leaves_the_arithmetic_itself_to_the_tools():
    """DP-344 added a routine to the prompt, not facts. The guard from DP-337
    stays green: no equation, no constants, no header field names.

    ⚠️ Do not read this as "the constants live on the tools" — DP-360 deleted
    them everywhere, and a reader who takes this test as licence for the
    ~1010/~500 MiB figures in a tool description is reinstating the estimate
    the ticket removed. `install_status` ships the header shape it MEASURED;
    the tools that used to carry the equation now carry the reason there is
    not one. See `test_no_model_facing_string_names_a_flag_no_tool_can_pass`
    for the invariant that covers the tool descriptions themselves.
    """
    prompt = _hypr_entry()["prompt"]
    for gone in ("1010 MiB", "500 MiB", "bytes per element", "n_kv_head",
                 "n_layer", "block_count", "34/32", "sliding-window"):
        assert gone not in prompt, gone


# --- DP-497: the one-time stored-policy migration ---------------------------
#
# Before DP-497 allow/ask was mostly ignored at call time: a write asked
# whatever it was listed under (except stagr's queue_codr_task/copy_from_codr
# under allow, DP-496) and a read ran even under ask. The loader rewrites an
# unversioned policy to what it actually did, saves it stamped
# `policy_version: 2`, and never migrates a stamped one again.

import json as _json  # noqa: E402
import logging as _logging  # noqa: E402

# A realistic pre-DP-497 personas.json: the shape prod writes (to_dict), with
# writes under allow (hypr / joy-style), stagr's four gated tools under allow
# as prod had them, a read under ask, a legacy enabled_tools-only entry with
# the wildcard, overrides still inside tool_policy, and one malformed entry
# the loader skips but must not erase.
_OLD_SAVE = {
    "personas": [
        {"name": "hypr", "model_name": "m", "prompt": "p",
         "enabled_tools": ["pve_status", "reboot_node", "set_active_model"],
         "service_bindings": ["proxmox"],
         "tool_policy": {"default": "deny",
                         "allow": ["pve_status", "reboot_node", "set_active_model"],
                         "ask": [], "capabilities_required": []}},
        {"name": "stagr", "model_name": "m", "prompt": "p",
         "service_bindings": ["stagr"],
         "tool_policy": {"default": "deny",
                         "allow": ["stagr_shell", "queue_codr_task", "copy_from_codr",
                                   "request_network", "request_web_access"],
                         "ask": ["list_web_access"], "capabilities_required": []}},
        {"name": "joy", "model_name": "m", "prompt": "p",
         "service_bindings": ["zammad"],
         "tool_policy": {"default": "deny",
                         "allow": ["search_tickets", "create_ticket", "update_ticket"],
                         "ask": ["merge_tickets"], "capabilities_required": [],
                         "explicit_overrides": ["untrusted_read_network_write"]}},
        {"name": "legacy", "model_name": "m", "prompt": "p", "enabled_tools": ["*"]},
        {"model_name": "m", "prompt": "an entry with no name"},
    ],
    "models": {"keep": "me"},
}


def _write_old(tmp_path, data=None):
    path = tmp_path / "personas.json"
    path.write_text(_json.dumps(data or _OLD_SAVE), encoding="utf-8")
    return path


def _load(path):
    from src.personas.store import load_personas_from_file
    loaded = load_personas_from_file(file_path_override=str(path))
    assert loaded is not None
    return loaded


def test_migration_moves_each_tool_to_what_it_did(tmp_path):
    loaded = _load(_write_old(tmp_path))

    hypr = loaded["hypr"].get_tool_policy()
    assert (hypr.allow, hypr.ask) == (["pve_status"], ["reboot_node", "set_active_model"])

    stagr = loaded["stagr"].get_tool_policy()
    # DP-496 let exactly these two run unprompted; the network requests asked.
    assert stagr.allow == ["stagr_shell", "queue_codr_task", "copy_from_codr", "list_web_access"]
    assert stagr.ask == ["request_network", "request_web_access"]

    joy = loaded["joy"].get_tool_policy()
    assert joy.allow == ["search_tickets"]
    assert joy.ask == ["merge_tickets", "create_ticket", "update_ticket"]
    assert loaded["joy"].get_explicit_overrides() == ["untrusted_read_network_write"]


def test_migration_expands_a_stored_wildcard_at_defaults(tmp_path):
    legacy = _load(_write_old(tmp_path))["legacy"].get_tool_policy()
    assert "*" not in legacy.allow + legacy.ask
    assert "web_search" in legacy.allow and "delete_user" in legacy.ask
    assert not [n for n in legacy.allow + legacy.ask if n.startswith("mcp__")]


def test_migration_is_logged_per_persona(tmp_path, caplog):
    with caplog.at_level(_logging.WARNING, logger="src.personas.store"):
        _load(_write_old(tmp_path))
    text = caplog.text
    assert "Persona 'hypr' tool policy migrated (DP-497): reboot_node: allow -> ask" in text
    assert "Persona 'stagr' tool policy migrated (DP-497): request_network: allow -> ask" in text
    assert "Persona 'stagr' tool policy migrated (DP-497): list_web_access: ask -> allow" in text
    assert "queue_codr_task:" not in text  # unchanged, not logged


def test_migration_is_saved_stamped_and_loses_nothing(tmp_path):
    path = _write_old(tmp_path)
    _load(path)
    saved = _json.loads(path.read_text(encoding="utf-8"))

    entries = {e.get("name"): e for e in saved["personas"]}
    assert None in entries, "the skipped entry survives the rewrite"
    assert saved["models"] == {"keep": "me"}
    for name in ("hypr", "stagr", "joy", "legacy"):
        assert entries[name]["tool_policy"]["policy_version"] == 2
    assert entries["hypr"]["tool_policy"]["ask"] == ["reboot_node", "set_active_model"]
    # overrides that lived inside tool_policy move to the top-level key
    assert entries["joy"]["explicit_overrides"] == ["untrusted_read_network_write"]
    assert "explicit_overrides" not in entries["joy"]["tool_policy"]


def test_migration_runs_once(tmp_path, caplog):
    """Idempotent: a second load changes nothing and writes nothing."""
    path = _write_old(tmp_path)
    first = {n: p.get_tool_policy().to_dict() for n, p in _load(path).items()}
    after_first = path.read_bytes()

    caplog.clear()
    with caplog.at_level(_logging.WARNING, logger="src.personas.store"):
        second = {n: p.get_tool_policy().to_dict() for n, p in _load(path).items()}
    assert second == first
    assert path.read_bytes() == after_first
    assert "migrated" not in caplog.text


def test_an_ask_on_a_read_set_after_migration_is_kept(tmp_path):
    """The point of the version stamp: a later ask on a read is Adam's
    choice, not a v1 policy that never prompted."""
    path = _write_old(tmp_path)
    _load(path)
    saved = _json.loads(path.read_text(encoding="utf-8"))
    stagr = next(e for e in saved["personas"] if e.get("name") == "stagr")
    stagr["tool_policy"]["allow"].remove("stagr_shell")
    stagr["tool_policy"]["ask"].append("stagr_shell")
    path.write_text(_json.dumps(saved), encoding="utf-8")

    policy = _load(path)["stagr"].get_tool_policy()
    assert policy.state_of("stagr_shell") == "ask"


def test_a_stamped_policy_is_not_migrated(tmp_path):
    """Key present (policy_version 2): a write under allow stays allow."""
    data = {"personas": [{"name": "p", "model_name": "m", "prompt": "p",
                          "tool_policy": {"allow": ["create_ticket"], "ask": ["web_search"],
                                          "policy_version": 2}}]}
    path = _write_old(tmp_path, data)
    before = path.read_bytes()
    policy = _load(path)["p"].get_tool_policy()
    assert (policy.allow, policy.ask) == (["create_ticket"], ["web_search"])
    assert path.read_bytes() == before


def test_an_unregistered_tool_is_left_as_stored_and_recorded(tmp_path):
    """An MCP tool registers after personas load, so the migration cannot
    read it: it stays exactly as stored, recorded in `unmigrated`, and is
    classified when its server registers (tests/tools/test_mcp_client.py).
    Guessing would be wrong either way."""
    data = {"personas": [{"name": "p", "model_name": "m", "prompt": "p",
                          "tool_policy": {"allow": ["mcp__home__do_thing", "create_ticket"],
                                          "ask": []}}]}
    path = _write_old(tmp_path, data)
    policy = _load(path)["p"].get_tool_policy()
    assert policy.allow == ["mcp__home__do_thing"] and policy.ask == ["create_ticket"]
    assert policy.unmigrated == ["mcp__home__do_thing"]
    stored = _json.loads(path.read_text(encoding="utf-8"))["personas"][0]["tool_policy"]
    assert stored["unmigrated"] == ["mcp__home__do_thing"] and stored["policy_version"] == 2

    # A second load (server still down) keeps it as stored and writes nothing.
    before = path.read_bytes()
    again = _load(path)["p"].get_tool_policy()
    assert again.unmigrated == ["mcp__home__do_thing"] and path.read_bytes() == before


def test_an_unclassified_name_is_gated_by_what_it_did_before():
    """Belt and braces: the gate never trusts a stale allow on an unclassified
    name. A registered write still asks; a read runs; unregistered asks (and
    is not offered anyway)."""
    from src.tool_policy import ToolPolicy
    write = {"is_write": True, "function": {"name": "mcp__s__w"}, "capabilities": {}}
    read = {"is_write": False, "function": {"name": "mcp__s__r"}, "capabilities": {}}
    policy = ToolPolicy(allow=["mcp__s__w", "mcp__s__r"], unmigrated=["mcp__s__w", "mcp__s__r"])
    assert policy.requires_approval("mcp__s__w", write)
    assert not policy.requires_approval("mcp__s__r", read)
    assert policy.requires_approval("mcp__s__w", None)
    assert [t[0] for t in policy.classify_unmigrated([write, read])] == ["mcp__s__w", "mcp__s__r"]
    assert (policy.allow, policy.ask, policy.unmigrated) == (["mcp__s__r"], ["mcp__s__w"], [])


def test_system_personas_migrate_in_memory_only(tmp_path, monkeypatch):
    """The system file ships in the image and is never saved."""
    from src.personas.store import load_system_personas_from_file
    data = {"personas": [{"name": "sys", "model_name": "m", "prompt": "p",
                          "enabled_tools": ["web_search", "create_ticket"]}]}
    path = _write_old(tmp_path, data)
    before = path.read_bytes()
    monkeypatch.setattr(global_config, "SYSTEM_PERSONA_FILE", str(path))
    policy = load_system_personas_from_file()["sys"].get_tool_policy()
    assert (policy.allow, policy.ask) == (["web_search"], ["create_ticket"])
    assert path.read_bytes() == before


def test_the_shipped_persona_configs_are_current():
    """config/ carries the corrected states (DP-497): every tool_policy is
    stamped, nothing uses '*', and loading changes nothing."""
    from pathlib import Path
    from src.personas.policy_migration import resolve_stored_policy
    root = Path(__file__).resolve().parents[1] / "config"
    files = [root / "default_personas.json", root / "system_personas.json",
             *sorted((root / "optional_personas").glob("*.json"))]
    for f in files:
        data = _json.loads(f.read_text(encoding="utf-8"))
        for entry in (data if isinstance(data, list) else data["personas"]):
            assert "*" not in (entry.get("enabled_tools") or []), (f.name, entry["name"])
            policy = entry.get("tool_policy")
            if policy is None:
                continue
            assert policy.get("policy_version") == 2, (f.name, entry["name"])
            _, changes, needs_save = resolve_stored_policy(entry, get_all_tool_definitions())
            assert changes == [] and not needs_save, (f.name, entry["name"], changes)


def test_a_shipped_template_is_migrated_in_memory_only(tmp_path, monkeypatch):
    """A file under CONFIG_DIR seeds the save file and is loaded directly by
    tests: migrating it must never rewrite the repo's own config."""
    monkeypatch.setattr(global_config, "CONFIG_DIR", str(tmp_path))
    path = _write_old(tmp_path)
    before = path.read_bytes()
    policy = _load(path)["hypr"].get_tool_policy()
    assert policy.ask == ["reboot_node", "set_active_model"]
    assert path.read_bytes() == before


def test_loading_the_real_default_personas_leaves_it_untouched():
    import os
    path = os.path.join(global_config.CONFIG_DIR, "default_personas.json")
    with open(path, "rb") as f:
        before = f.read()
    _load(path)
    with open(path, "rb") as f:
        assert f.read() == before
