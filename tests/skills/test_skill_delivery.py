# tests/skills/test_skill_delivery.py
"""How an enabled skill reaches the model: the index at the end of the system
prompt, and the `load_skill` tool offered only to personas that can use it."""

import pytest

from src.persona import Persona
from src.persona_fields import cli_what_handlers
from src.skills.delivery import skill_delivery, skills_block
from src.tool_policy import ToolPolicy, callable_tool_names, default_tool_state
from src.tools.definitions import get_tool_definition
from src.tools.tool_loop import build_wire_messages
from src.tools.turn_context import TurnContext, turn_scope
from tests.helpers import make_chat_system
from tests.skills.fake_remotes import skill_md

PDF, TONE = "uploads/pdf", "uploads/tone"


@pytest.fixture
def installed(library):
    library.add_upload(skill_md("pdf", "Work with PDF files.", "Use pypdf.").encode())
    library.add_upload(skill_md("tone", "House style.", "Be brief.").encode())
    return library


def make_persona(*skills, model="local", **kwargs):
    return Persona(persona_name="p", model_name=model, prompt="You are p.", skills=list(skills), **kwargs)


def system_prompt(persona):
    return build_wire_messages(persona, [{"role": "user", "content": "hi"}])[0]["content"]


def offered(persona):
    chat = make_chat_system(personas={"p": persona})
    return callable_tool_names(chat.request_builder.filter_tools_for_persona(persona))


async def call(persona, **args):
    chat = make_chat_system(personas={"p": persona})
    with turn_scope(TurnContext(persona_name="p", user_identifier="u", channel="c", server_id=None)):
        return await chat.tool_manager.execute_tool("load_skill", {"load_skill"}, **args)


# -- which models get skills, and how ----------------------------------------

@pytest.mark.parametrize("model,delivery", [
    ("local", "tool"), ("gpt-5", "tool"), ("claude-opus-4", "tool"), ("gemini-2.5-flash", "tool"),
    ("agy-gemini-3-pro", "tool"), ("cc-sonnet", "path"), ("opencode-openai/gpt-5", "none"),
])
def test_delivery_by_model(model, delivery):
    assert skill_delivery(model) == delivery


# -- the index ---------------------------------------------------------------

def test_no_skills_leaves_the_prompt_untouched(installed):
    assert system_prompt(make_persona()) == "You are p."


def test_index_lists_only_the_enabled_skills(installed):
    prompt = system_prompt(make_persona(PDF))
    assert prompt.startswith("You are p.\n\n<skills>\n")
    assert prompt.endswith("</skills>")
    assert "- uploads/pdf: Work with PDF files." in prompt
    assert "load_skill" in prompt
    assert "tone" not in prompt
    assert "pypdf" not in prompt  # the instructions are loaded on demand


def test_index_is_the_same_every_turn(installed):
    """The system prompt is a cached prefix (DP-431): order must not move."""
    assert skills_block([PDF, TONE], "local") == skills_block([TONE, PDF], "local")


def test_an_empty_prompt_still_gets_the_index(installed):
    persona = Persona(persona_name="p", model_name="local", prompt="", skills=[PDF])
    assert system_prompt(persona).startswith("<skills>")


def test_a_long_description_is_cut_to_one_line(library):
    library.add_upload(skill_md("big", "word " * 1000).encode())
    [line] = [x for x in system_prompt(make_persona("uploads/big")).splitlines() if x.startswith("- ")]
    assert len(line) < 1100
    assert line.endswith("…")


def test_a_skill_that_is_not_installed_is_left_out(installed):
    assert "gone" not in system_prompt(make_persona("gone/x", PDF))
    assert system_prompt(make_persona("gone/x")) == "You are p."


def test_claude_code_gets_paths_instead_of_the_tool(installed):
    prompt = system_prompt(make_persona(PDF, model="cc-sonnet"))
    assert str(installed.skills()[PDF].path / "SKILL.md") in prompt
    assert "load_skill" not in prompt


def test_opencode_gets_no_index(installed):
    assert system_prompt(make_persona(PDF, model="opencode-openai/gpt-5")) == "You are p."


@pytest.mark.asyncio
async def test_the_inspector_shows_what_is_sent(installed):
    chat = make_chat_system(personas={"p": make_persona(PDF)})
    request = await chat.assemble_request("p", "u", "web_ui", "hi")
    assert "<skills>" in request.messages[0]["content"]
    assert request.sources[0] == "persona.prompt+skills"
    chat.personas["p"].set_skills([])
    request = await chat.assemble_request("p", "u", "web_ui", "hi")
    assert request.sources[0] == "persona.prompt"


# -- load_skill is offered with the skills, not by the tool policy -----------

def test_tool_is_offered_when_a_skill_is_on(installed):
    assert offered(make_persona(PDF)) == {"load_skill"}


@pytest.mark.parametrize("persona", [
    lambda: make_persona(),
    lambda: make_persona("gone/x"),
    lambda: make_persona(PDF, model="cc-sonnet"),
    lambda: make_persona(PDF, model="opencode-openai/gpt-5"),
    # naming it in the policy does not switch it on
    lambda: make_persona(tool_policy=ToolPolicy(allow=["load_skill"])),
])
def test_tool_is_not_offered_otherwise(installed, persona):
    assert "load_skill" not in offered(persona())


def test_tool_is_not_offered_twice(installed):
    persona = make_persona(PDF, tool_policy=ToolPolicy(allow=["load_skill"]))
    chat = make_chat_system(personas={"p": persona})
    names = [t["function"]["name"] for t in chat.request_builder.filter_tools_for_persona(persona)]
    assert names.count("load_skill") == 1


def test_tool_runs_without_approval():
    definition = get_tool_definition("load_skill")
    assert default_tool_state(definition) == "allow"
    assert not ToolPolicy().requires_approval("load_skill", definition)


@pytest.mark.asyncio
async def test_tool_is_not_listed_with_the_ordinary_tools(installed):
    chat = make_chat_system(personas={"p": make_persona(PDF)})
    persona = chat.personas["p"]
    text, _ = chat.bot_logic._what_tools(["tools"], persona)
    assert "load_skill" not in text
    await chat.bot_logic._set_tools(["tools", "all"], persona)
    assert persona.get_enabled_tools()
    assert "load_skill" not in persona.get_enabled_tools()


def test_the_retired_wildcard_does_not_expand_to_it():
    policy = ToolPolicy.from_legacy_list(["*"], [get_tool_definition("load_skill"), get_tool_definition("web_search")])
    assert policy.allow + policy.ask == ["web_search"]


def test_a_saved_wildcard_does_not_migrate_to_it():
    from src.personas.policy_migration import resolve_stored_policy
    from src.tools.definitions import get_all_tool_definitions
    policy, _, _ = resolve_stored_policy({"enabled_tools": ["*"]}, get_all_tool_definitions())
    assert "web_search" in policy.allow
    assert "load_skill" not in policy.allow + policy.ask


# -- calling it --------------------------------------------------------------

@pytest.mark.asyncio
async def test_load_skill_returns_the_instructions(installed):
    result = await call(make_persona(PDF), skill=PDF)
    assert result["result"]["content"] == "Use pypdf.\n"


@pytest.mark.asyncio
async def test_load_skill_accepts_the_bare_name(installed):
    """Small models drop the source prefix."""
    assert (await call(make_persona(PDF), skill="pdf"))["result"]["skill"] == PDF


@pytest.mark.asyncio
@pytest.mark.parametrize("skill", [TONE, "tone", "gone/x", ""])
async def test_load_skill_reads_only_the_personas_own_skills(installed, skill):
    result = await call(make_persona(PDF), skill=skill)
    assert "Be brief" not in str(result)
    assert PDF in result["result"]["error"]  # says what it may load


@pytest.mark.asyncio
async def test_load_skill_refuses_paths_outside_the_skill(installed):
    result = await call(make_persona(PDF), skill=PDF, file="../../../skills.json")
    assert "error" in result["result"]


@pytest.mark.asyncio
async def test_load_skill_needs_a_turn(installed):
    chat = make_chat_system(personas={"p": make_persona(PDF)})
    result = await chat.tool_manager.execute_tool("load_skill", {"load_skill"}, skill=PDF)
    assert "error" in result["result"]


def test_what_skills_says_when_the_model_cannot_use_them(installed):
    what = cli_what_handlers()["skills"]
    assert "opencode" in what(["skills"], make_persona(PDF, model="opencode-openai/gpt-5"))[0]
    assert "opencode" not in what(["skills"], make_persona(PDF))[0]
