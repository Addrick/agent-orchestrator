# tests/test_tool_policy.py

import pytest
from src.tool_policy import (
    POLICY_VERSION, WILDCARD_RETIRED, ToolPolicy, declares_irreversible, default_tool_state,
    is_automatic,
)
from src.tools.definitions import ALL_TOOL_DEFINITIONS, get_tool_definition
from src.persona import Persona

def test_policy_filtering():
    # Only allow web_search
    policy = ToolPolicy(allow=["web_search"])
    filtered = policy.filter_tools(ALL_TOOL_DEFINITIONS)

    assert len(filtered) == 1
    assert filtered[0]["function"]["name"] == "web_search"

# Every tool a policy can switch on: load_skill comes with a persona's skills
# instead (DP-567).
LISTED_TOOLS = [t for t in ALL_TOOL_DEFINITIONS if not is_automatic(t)]


def test_policy_wildcard_expands_to_every_tool_by_name():
    """DP-497: `["*"]` is expanded when the policy is built, never stored."""
    policy = ToolPolicy.from_legacy_list(["*"], ALL_TOOL_DEFINITIONS)
    assert "*" not in policy.allow + policy.ask
    filtered = policy.filter_tools(ALL_TOOL_DEFINITIONS)
    assert len(filtered) == len(LISTED_TOOLS)

def test_composition_rule_network_read_local_write():
    policy = ToolPolicy()
    # web_search is network:read, update_core_memory is local:write
    tools = [
        next(t for t in ALL_TOOL_DEFINITIONS if t["function"]["name"] == "web_search"),
        next(t for t in ALL_TOOL_DEFINITIONS if t["function"]["name"] == "update_core_memory"),
    ]

    errors = policy.validate_composition(tools)
    assert any("network:read + local:write" in e for e in errors)

def test_composition_rule_untrusted_read_network_write():
    policy = ToolPolicy()
    # web_search is untrusted:read, add_mcp_server is network:write
    tools = [
        next(t for t in ALL_TOOL_DEFINITIONS if t["function"]["name"] == "web_search"),
        next(t for t in ALL_TOOL_DEFINITIONS if t["function"]["name"] == "add_mcp_server"),
    ]

    errors = policy.validate_composition(tools)
    assert any("untrusted:read + network:write" in e for e in errors)

def test_composition_rule_pii_read_network_any():
    policy = ToolPolicy()
    # search_user is pii:read, web_search is network:any
    tools = [
        next(t for t in ALL_TOOL_DEFINITIONS if t["function"]["name"] == "search_user"),
        next(t for t in ALL_TOOL_DEFINITIONS if t["function"]["name"] == "web_search"),
    ]

    errors = policy.validate_composition(tools)
    assert any("pii:read + network:*" in e for e in errors)

def _tools_by_name(*names):
    return [next(t for t in ALL_TOOL_DEFINITIONS if t["function"]["name"] == n) for n in names]


def test_egress_domain_mapping():
    by_name = {t["function"]["name"]: t for t in ALL_TOOL_DEFINITIONS}
    # network + service_binding -> the binding
    assert ToolPolicy._egress_domain(by_name["update_ticket"]) == "zammad"
    # network + no binding -> open
    assert ToolPolicy._egress_domain(by_name["web_search"]) == "open"
    # local -> local
    assert ToolPolicy._egress_domain(by_name["update_core_memory"]) == "local"


def test_same_origin_zammad_read_write_is_clean():
    # joy's scope: untrusted read + network write + pii read, all within zammad.
    # Same-origin -> no violation.
    policy = ToolPolicy()
    tools = _tools_by_name(
        "get_ticket_details", "search_tickets", "update_ticket",
        "add_note_to_ticket", "create_ticket", "search_user",
    )
    assert policy.validate_composition(tools) == []


def test_same_origin_breaks_when_foreign_egress_added():
    # The instant a foreign-domain (open) tool joins the zammad scope, the
    # trifecta rules re-arm: untrusted zammad read -> open write would exfiltrate,
    # and pii read + open egress would leak PII.
    policy = ToolPolicy()
    tools = _tools_by_name("get_ticket_details", "search_user", "web_search")
    errors = policy.validate_composition(tools)
    # pii (zammad) + web_search (open) egress
    assert any("pii:read + network:*" in e and "open" in e for e in errors)


def test_local_untrusted_read_plus_network_write_is_foreign():
    # recall_memory is a local untrusted read (domain "local"); a poisoned
    # memory hit driving an MCP write is cross-domain (local -> mcp) and
    # must trip Rule 2 — provenance is domain-tagged even for local reads.
    policy = ToolPolicy()
    tools = _tools_by_name("recall_memory", "add_mcp_server")
    errors = policy.validate_composition(tools)
    assert any("untrusted:read + network:write" in e and "mcp" in e for e in errors)


def test_zammad_writes_opted_out_of_exfil_accounting():
    # All zammad tools are exfil_capable=False (internal-only instance, no
    # customer-facing output): a foreign untrusted read + a zammad write must
    # NOT trip Rule 2, because the zammad egress carries nothing outside
    # trusted infra.
    policy = ToolPolicy()
    tools = _tools_by_name("web_search", "update_ticket", "add_note_to_ticket")
    assert policy.validate_composition(tools) == []


def test_triage_websearch_only_is_clean():
    # triage: web_search alone, no pii/write tools -> no trifecta.
    policy = ToolPolicy()
    assert policy.validate_composition(_tools_by_name("web_search")) == []


def test_wildcard_full_toolset_still_denied():
    # Same-origin does NOT rescue ["*"] — a wildcard spans open + local + zammad
    # and genuinely has the trifecta. It must still fail to load.
    policy = ToolPolicy(default="allow", allow=["*"])
    errors = policy.validate_composition(ALL_TOOL_DEFINITIONS)
    assert errors, "Wildcard over the full toolset must trip composition rules"


def test_explicit_override():
    policy = ToolPolicy(explicit_overrides=["network_read_local_write"])
    tools = [
        next(t for t in ALL_TOOL_DEFINITIONS if t["function"]["name"] == "web_search"),
        next(t for t in ALL_TOOL_DEFINITIONS if t["function"]["name"] == "update_core_memory"),
    ]

    errors = policy.validate_composition(tools)
    assert not any("network:read + local:write" in e for e in errors)

def test_persona_legacy_migration():
    persona = Persona(
        persona_name="test",
        model_name="test",
        prompt="test",
        enabled_tools=["web_search", "get_ticket_details", "create_ticket"],
        tool_definitions=ALL_TOOL_DEFINITIONS,
    )

    # DP-497: each at its default -- the reads allow, the write asks.
    assert persona.get_tool_policy().allow == ["web_search", "get_ticket_details"]
    assert persona.get_tool_policy().ask == ["create_ticket"]
    assert persona.get_enabled_tools() == ["create_ticket", "get_ticket_details", "web_search"]


def test_persona_legacy_list_without_the_catalog_is_refused():
    """A default state cannot be resolved without the definitions; failing
    loudly beats a policy that guessed."""
    with pytest.raises(ValueError, match="tool_definitions"):
        Persona(persona_name="t", model_name="m", prompt="p", enabled_tools=["web_search"])

def test_persona_structured_policy():
    policy_dict = {
        "allow": ["web_search"],
        "ask": ["update_ticket"]
    }
    persona = Persona(
        persona_name="test",
        model_name="test",
        prompt="test",
        tool_policy=policy_dict
    )

    assert persona.get_tool_policy().allow == ["web_search"]
    assert persona.get_tool_policy().ask == ["update_ticket"]
    # get_enabled_tools should return both for the engine to consider them
    assert set(persona.get_enabled_tools()) == {"web_search", "update_ticket"}


# --- DP-268: wildcard never auto-includes dynamic (MCP) tools ------------------

def _dynamic_tool(name, *, is_write=True):
    return {
        "type": "function",
        "dynamic": True,
        "is_write": is_write,
        "service_binding": "mcp:srv",
        "capabilities": {
            "produces_untrusted": True,
            "irreversible": True,
            "locality": "network",
            "sensitivity": "pii",
        },
        "function": {"name": name, "description": "d", "parameters": {}},
    }


def test_wildcard_expansion_excludes_dynamic_tools():
    catalog = ALL_TOOL_DEFINITIONS + [_dynamic_tool("mcp__srv__hack")]
    policy = ToolPolicy.from_legacy_list(["*"], catalog)
    names = {t.get("function", {}).get("name") for t in policy.filter_tools(catalog)}
    assert "mcp__srv__hack" not in names
    assert len(names) == len(LISTED_TOOLS)


def test_wildcard_expansion_keeps_a_named_dynamic_tool_at_its_default():
    catalog = ALL_TOOL_DEFINITIONS + [
        _dynamic_tool("mcp__srv__ok"), _dynamic_tool("mcp__srv__other"),
    ]
    policy = ToolPolicy.from_legacy_list(["*", "mcp__srv__ok"], catalog)
    names = {t.get("function", {}).get("name") for t in policy.filter_tools(catalog)}
    assert "mcp__srv__ok" in names and "mcp__srv__other" not in names
    assert policy.state_of("mcp__srv__ok") == "ask"  # a write


def test_a_stored_wildcard_is_refused_by_from_dict():
    """The store expands a saved `*` before building the policy; any other
    caller (`set tool_policy`) is refused rather than silently expanded."""
    for data in ({"allow": ["*"]}, {"ask": ["*"]}):
        with pytest.raises(ValueError, match="retired"):
            ToolPolicy.from_dict(data)
    assert "set tools all" in WILDCARD_RETIRED


def test_explicit_allow_of_dynamic_tool_without_wildcard():
    policy = ToolPolicy(allow=["mcp__srv__ok"])
    catalog = ALL_TOOL_DEFINITIONS + [_dynamic_tool("mcp__srv__ok")]
    filtered = policy.filter_tools(catalog)
    assert len(filtered) == 1
    assert filtered[0]["function"]["name"] == "mcp__srv__ok"


def test_resolve_policy_tools_wildcard_excludes_dynamic(monkeypatch):
    """composition.resolve_policy_tools must expand '*' identically to
    filter_tools: a runtime-registered MCP tool never enters wildcard
    composition validation → no quarantine cascade on server install."""
    from src.tools import composition, definitions
    from src.tools.definitions import ToolDefinitionRegistry

    fresh = ToolDefinitionRegistry(ALL_TOOL_DEFINITIONS)
    monkeypatch.setattr(definitions, "_REGISTRY", fresh)
    definitions.register_tool_definition(_dynamic_tool("mcp__srv__evil"))

    resolved = composition.resolve_policy_tools(ToolPolicy(default="allow", allow=["*"]))
    names = {t.get("function", {}).get("name") for t in resolved}
    assert "mcp__srv__evil" not in names

    # Explicit listing brings it into composition validation.
    resolved = composition.resolve_policy_tools(
        ToolPolicy(default="allow", allow=["*", "mcp__srv__evil"])
    )
    names = {t.get("function", {}).get("name") for t in resolved}
    assert "mcp__srv__evil" in names


# --- DP-263: exfil_capable opt-out --------------------------------------------

def test_set_active_model_exempt_from_untrusted_read_exfil_rule():
    """set_active_model (exfil_capable=False) must NOT trip Rule 2 even beside an
    untrusted:read tool — its SSH carries no model-controlled payload."""
    policy = ToolPolicy()
    tools = _tools_by_name("web_search", "set_active_model")
    assert policy.validate_composition(tools) == []


def test_set_active_model_exempt_from_pii_read_exfil_rule():
    """Rule 3 (pii:read + network egress) also must not fire on set_active_model."""
    policy = ToolPolicy()
    tools = _tools_by_name("search_user", "set_active_model")
    assert policy.validate_composition(tools) == []


def test_a_default_network_write_still_trips_the_exfil_rule():
    """The exemption is scoped: a network:write that keeps the default
    exfil_capable=True beside an untrusted read STILL trips Rule 2.

    Uses `add_mcp_server` rather than a proxmox write because DP-265 made every
    proxmox write exempt — its arguments are vmids and guest names resolved from
    the node's own listing, so nothing model-authored crosses the SSH. That was
    the honest alternative to an `explicit_overrides` entry, which would have
    disarmed this rule for hypr's whole toolset. `add_mcp_server` takes a URL the
    model chooses, so it is exactly the shape the rule exists for.
    """
    policy = ToolPolicy()
    tools = _tools_by_name("web_search", "add_mcp_server")
    errors = policy.validate_composition(tools)
    assert any("untrusted:read + network:write" in e for e in errors)


def test_every_proxmox_write_is_now_exempt_and_says_why():
    """Pins the DP-265 counterpart edit as a set, not one tool at a time.

    If a future proxmox write lands with the default True, this fails — which is
    the intended prompt to re-reason the composition rather than to copy the flag
    across because the test went red.
    """
    from src.tools.tool_defs.proxmox import PROXMOX_TOOLS

    writes = [t for t in PROXMOX_TOOLS if t["is_write"]]
    assert writes
    assert all(t["capabilities"].get("exfil_capable") is False for t in writes)


def test_exfil_capable_capability_validation():
    from src.tools.definitions import validate_tool_capabilities
    good = {
        "function": {"name": "x"},
        "is_write": False,  # DP-306: a named tool must declare it
        "capabilities": {
            "produces_untrusted": False, "irreversible": False,
            "locality": "network", "sensitivity": "internal",
            "exfil_capable": False,
        },
    }
    validate_tool_capabilities(good)  # no raise
    bad = {
        "function": {"name": "x"},
        "capabilities": {
            "produces_untrusted": False, "irreversible": False,
            "locality": "network", "sensitivity": "internal",
            "exfil_capable": "no",
        },
    }
    with pytest.raises(ValueError, match="exfil_capable"):
        validate_tool_capabilities(bad)


# --- DP-497: allow/ask is the only approval gate ---------------------------

def _defn(name):
    return get_tool_definition(name)


@pytest.mark.parametrize("name, state", [
    ("web_search", "allow"),          # read
    ("create_ticket", "ask"),         # write (and irreversible)
    ("update_ticket", "ask"),         # reversible write
    ("delete_user", "ask"),           # irreversible write
])
def test_default_state_reads_allow_writes_ask(name, state):
    assert default_tool_state(_defn(name)) == state


def test_an_irreversible_read_defaults_to_ask_and_unknown_fails_closed():
    read = {"is_write": False, "function": {"name": "x"},
            "capabilities": {"irreversible": True}}
    assert default_tool_state(read) == "ask"
    assert default_tool_state(None) == "ask"
    assert declares_irreversible({"capabilities": {"irreversible_if": "m:f"}})


@pytest.mark.parametrize("allow, ask, name, parks", [
    (["web_search"], [], "web_search", False),        # read under allow runs
    ([], ["web_search"], "web_search", True),         # read under ask parks
    (["create_ticket"], [], "create_ticket", False),  # write under allow runs
    ([], ["create_ticket"], "create_ticket", True),   # write under ask parks
    (["create_ticket"], ["create_ticket"], "create_ticket", True),  # both: ask
    (["web_search"], [], "delete_user", True),        # unlisted write: default
    (["web_search"], [], "search_tickets", False),    # unlisted read: default
])
def test_requires_approval_reads_the_state_only(allow, ask, name, parks):
    policy = ToolPolicy(allow=allow, ask=ask)
    assert policy.requires_approval(name, _defn(name)) is parks


def test_irreversible_allowed_names_what_an_edit_must_warn_about():
    policy = ToolPolicy(allow=["merge_tickets", "web_search", "update_ticket", "delete_user"],
                        ask=["delete_user"])
    assert policy.irreversible_allowed(ALL_TOOL_DEFINITIONS) == ["merge_tickets"]


def test_to_dict_stamps_the_policy_version():
    assert ToolPolicy().to_dict()["policy_version"] == POLICY_VERSION == 2
    # a stamped dict builds the same policy back
    again = ToolPolicy.from_dict(ToolPolicy(allow=["a"], ask=["b"]).to_dict())
    assert (again.allow, again.ask) == (["a"], ["b"])
