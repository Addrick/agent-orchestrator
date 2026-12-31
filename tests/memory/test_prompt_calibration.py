# tests/memory/test_prompt_calibration.py
"""DP-565: the prompt budget counts real tokens once a server has reported some."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.chat_system import ChatSystem
from src.engine import TextEngine
from src.memory.context_budget import estimate_tool_tokens, message_tokens
from src.memory.prompt_calibration import PromptCalibration
from tests.provider_stream_mocks import AsyncIterList, openai_chunk


def _history(chars, prompt="", image=None):
    return {"persona_prompt": prompt, "message_history": [{"role": "user", "content": "x" * chars}],
            "current_message": {"text": "", "image_url": image}}


def test_unknown_persona_keeps_the_plain_budget():
    assert PromptCalibration().history_budget("p", "m", 1000) == 1000


def test_low_estimate_shrinks_the_budget_at_once():
    cal = PromptCalibration()
    cal.record("p", "m", _history(40_000), None, 10_000)  # estimate was right
    cal.record("p", "m", _history(40_000), None, 15_000)  # now 1.5 real per estimated
    assert cal.history_budget("p", "m", 150_000) == 100_000


def test_high_estimate_frees_room_gradually():
    cal = PromptCalibration()
    cal.record("p", "m", _history(40_000), None, 20_000)
    cal.record("p", "m", _history(40_000), None, 10_000)  # 2.0 -> 1.7, not 1.0
    assert cal.history_budget("p", "m", 170_000) == 100_000


def test_system_prompt_and_tools_come_off_the_history_budget():
    cal = PromptCalibration()
    tools = [{"name": "t", "description": "d" * 2600}]
    fixed = 1000 + estimate_tool_tokens(json.dumps(tools))
    cal.record("p", "m", _history(40_000, prompt="y" * 4000), tools, 10_000 + fixed)
    assert cal.history_budget("p", "m", 50_000) == 50_000 - fixed


def test_budget_never_reaches_zero():
    """`truncate_messages_to_budget` treats a budget of 0 or less as no limit."""
    cal = PromptCalibration()
    cal.record("p", "m", _history(4, prompt="y" * 40_000), None, 10_001)
    assert cal.history_budget("p", "m", 500) == 1


@pytest.mark.parametrize("history, tokens", [(_history(40_000, image="http://x/i.png"), 10_000), (_history(400), 900)])
def test_prompts_that_say_nothing_about_the_text_are_ignored(history, tokens):
    cal = PromptCalibration()
    cal.record("p", "m", history, None, tokens)
    assert cal.history_budget("p", "m", 1000) == 1000


def test_personas_and_models_are_learned_apart():
    cal = PromptCalibration()
    cal.record("p", "m", _history(40_000), None, 20_000)
    assert cal.history_budget("p", "other", 1000) == 1000
    assert cal.history_budget("other", "m", 1000) == 1000


def test_tool_output_costs_more_than_prose():
    text = "x" * 2600
    assert message_tokens({"role": "tool", "content": text}) == 1000
    assert message_tokens({"role": "user", "content": text}) == 650


@pytest.mark.asyncio
async def test_server_count_reaches_the_prompt_budget(monkeypatch):
    """The whole path through a real ChatSystem: usage chunk -> engine -> prompt
    budget, and no `usage` event leaks to whoever reads the stream."""
    usage = SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=20_000))
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=AsyncIterList([openai_chunk(content="ok"), usage]))
    monkeypatch.setattr("src.engine.providers.local.get_local_client", AsyncMock(return_value=client))
    engine = TextEngine()
    system = ChatSystem(memory_manager=MagicMock(), text_engine=engine, personas={},
                        system_persona_names=set(), tool_manager=MagicMock())

    events = [ev async for ev in engine._stream_response(
        {"persona_name": "p", "model_name": "local"}, _history(40_000))]

    assert [ev["type"] for ev in events] == ["api_payload", "text_delta", "done"]
    persona = MagicMock()
    persona.get_name.return_value, persona.get_model_name.return_value = "p", "local"
    persona.get_max_context_tokens.return_value, persona.get_response_token_limit.return_value = 104_000, 4_000
    assert system.request_builder.prompt_budget(persona) == 50_000
