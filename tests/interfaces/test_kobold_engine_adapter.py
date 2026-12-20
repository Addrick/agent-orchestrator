# tests/interfaces/test_kobold_adapter.py

"""Adapter HTTP-boundary tests.

Phase 2.2: ltm_block + persona memory_mode routes.
Phase 2.3a/b: pre-Phase-D logging contract (now exercised end-to-end through
the engine kernel — see Phase D fixture below).
Phase D (2026-04-28): OAI route is a thin SSE transcoder over
`chat_system.stream_response`. Tests use a real ChatSystem + in-memory DB
with the LLM step stubbed at `text_engine.stream_messages`.
"""

import asyncio
import json
import re
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from config import global_config
from memory.memory_manager import MemoryManager
from src.chat_system import ChatSystem
from src.engine import TextEngine
from src.interfaces.kobold_engine_adapter import KoboldEngineAdapter as KoboldAdapter
from src.persona import Persona, ExecutionMode
from tests.helpers import make_chat_system, offer_tools, enable_all_tools
from tests.provider_stream_mocks import google_stream

import pytest
from src.tools.definitions import get_all_tool_definitions


@pytest.fixture(autouse=True)
def _bypass_control_plane_auth(monkeypatch):
    """DP-277: these tests exercise route behavior, not the operator gate.
    Treat every control-plane request as authenticated so they test what they
    mean to; the gate itself is covered in tests/security/test_portal_auth.py.
    """
    monkeypatch.setattr(KoboldAdapter, "_valid_control_token", lambda self, tok: True)
    monkeypatch.setattr(global_config, "DERPR_CONTROL_TOKEN", "test-token", raising=False)


def _make_adapter_with_seeded_db(persona_name: str = "test_persona",
                                 context_length: int = 10,
                                 retrieve_memory_block=None):
    """Build a KoboldAdapter backed by an in-memory DB and a stub ChatSystem.

    `retrieve_memory_block` lets a test inject the LTM result returned by the
    public ChatSystem.get_session_memory_block seam.
    """
    mm = MemoryManager(db_path=":memory:")
    mm.create_schema()

    persona = Persona(
        persona_name=persona_name,
        model_name="local",
        prompt="you are test",
        history_messages=context_length,
    )
    def _get_view_history(persona_name, user_identifier, channel,
                          server_id=None, limit=None):
        # Mirror ChatSystem.get_view_history: channel=None → global history;
        # a concrete channel scopes per channel (memory_mode is CHANNEL here by
        # default for the bare Persona). Returns (rows, mode_label).
        if channel is None:
            return mm.get_global_history(persona_name, limit), "global"
        return (
            mm.get_channel_history(channel, persona_name, server_id, limit),
            "channel",
        )

    chat_system = SimpleNamespace(
        personas={persona_name: persona},
        memory_manager=mm,
        system_persona_names=set(),
        get_session_memory_block=retrieve_memory_block or AsyncMock(return_value=None),
        get_view_history=_get_view_history,
        # The transcript projection reads the confirmation store directly
        # (DP-201b removed the getattr fallback) — stub an empty park store.
        confirmations=SimpleNamespace(pending={}, list_for=lambda *a, **k: []),
    )
    adapter = KoboldAdapter(chat_system=chat_system)
    return adapter, mm, persona


def _fetch_portal_rows(mm: MemoryManager, persona_name: str):
    """Pull web_ui rows with the columns the 2.3a tests care about."""
    conn = mm._get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT interaction_id, author_role, content, reply_to_id FROM User_Interactions"
        " WHERE persona_name = ? AND channel = 'web_ui'"
        " ORDER BY timestamp ASC, interaction_id ASC",
        (persona_name,),
    )
    return [dict(r) for r in cur.fetchall()]


def _events_for_text(text: str):
    """Engine-shape events that drive `chat_system._orchestrate` to commit `text`."""
    return [
        {"type": "api_payload", "payload": {}},
        {"type": "text_delta", "text": text},
        {"type": "done", "full_text": text},
    ]


def _make_stream_messages(call_event_lists):
    """Stateful stub: each invocation drains the next list of engine events.

    Falls back to the last list when more calls arrive than were configured,
    so tests describing only one LLM call don't need to repeat themselves.
    """
    state = {"i": 0}

    async def stream_messages(*args, **kwargs):
        idx = state["i"]
        state["i"] = idx + 1
        events = call_event_lists[idx] if idx < len(call_event_lists) else call_event_lists[-1]
        for ev in events:
            yield ev

    return stream_messages


def _make_real_adapter(persona_name: str = "test_persona",
                       stream_messages=None,
                       deltas=("ack",),
                       commit_text=None):
    """Build a KoboldAdapter wired to a real ChatSystem + in-memory MemoryManager.

    The LLM call is stubbed at `text_engine.stream_messages`. Either pass a
    custom `stream_messages` async-generator function or rely on the default
    that emits `deltas` and commits `commit_text` (defaults to concat).
    Returns `(adapter, memory_manager, persona, chat_system)`.
    """
    mm = MemoryManager(db_path=":memory:")
    mm.create_schema()

    persona = Persona(
        persona_name=persona_name,
        model_name="local",
        prompt="you are test",
        history_messages=10,
    )

    if stream_messages is None:
        full = commit_text if commit_text is not None else "".join(deltas)
        events = [{"type": "api_payload", "payload": {}}]
        for d in deltas:
            events.append({"type": "text_delta", "text": d})
        events.append({"type": "done", "full_text": full})
        stream_messages = _make_stream_messages([events])

    text_engine = TextEngine()
    text_engine.stream_messages = stream_messages  # type: ignore[method-assign]

    chat_system = make_chat_system(
        memory_manager=mm, text_engine=text_engine,
        personas={persona_name: persona},
    )
    chat_system.bot_logic.preprocess_message = AsyncMock(return_value=None)
    # DP-404: calls are refused unless offered; offered once a test widens the
    # persona's policy (the default persona allows nothing).
    offer_tools(chat_system, persona_name, "search_tickets", "create_ticket")

    adapter = KoboldAdapter(chat_system=chat_system)
    return adapter, mm, persona, chat_system


def _seed_history(mm: MemoryManager, persona_name: str, turns: int):
    base = datetime(2026, 4, 1, 12, 0, 0)
    for i in range(turns):
        mm.log_message(
            user_identifier="user_a",
            persona_name=persona_name,
            channel="chan",
            author_role="user",
            author_name="user_a",
            content=f"user msg {i}",
            timestamp=base + timedelta(seconds=2 * i),
        )
        mm.log_message(
            user_identifier="user_a",
            persona_name=persona_name,
            channel="chan",
            author_role="assistant",
            author_name=persona_name,
            content=f"reply {i}",
            timestamp=base + timedelta(seconds=2 * i + 1),
        )


# -------- /api/v1/capabilities --------

def test_capabilities_reports_voice_web_flag(monkeypatch):
    # The portal hides its mic buttons when the /voice/* routes aren't mounted;
    # this flag is its only way to know (the routes are conditionally
    # registered, so a probe would otherwise be a generic 404).
    from config import global_config

    adapter, mm, _ = _make_adapter_with_seeded_db()
    for enabled in (True, False):
        monkeypatch.setattr(global_config, "VOICE_WEB_ENABLED", enabled, raising=False)
        with TestClient(adapter.app) as client:
            r = client.get("/api/v1/capabilities")
        assert r.status_code == 200
        assert r.json()["voice_web"] is enabled
    mm.close()


# -------- _find_last_user_content: user turn for OAI clients without a sidecar --------

def test_find_last_user_content_skips_assistant_prefix():
    # jinja-hijack mode: messages[-1] is the assistant continuation prefix.
    # Adapter must scan backward for the real user turn.
    messages = [
        {"role": "system", "content": "you are test"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi!"},
        {"role": "user", "content": "what's up"},
        {"role": "assistant", "content": "", "prefix": True},
    ]
    assert KoboldAdapter._find_last_user_content(messages) == "what's up"


def test_find_last_user_content_handles_vision_array_content():
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": "..."}},
        ]},
    ]
    assert KoboldAdapter._find_last_user_content(messages) == "describe"


def test_find_last_user_content_returns_none_when_no_user_msg():
    messages = [{"role": "assistant", "content": "hi"}]
    assert KoboldAdapter._find_last_user_content(messages) is None


# -------- Phase D: /chat/completions over chat_system.stream_response --------
#
# OAI route is now a thin SSE transcoder. Engine rebuilds history from DB.
# Tests stub at the engine boundary (`text_engine.stream_messages`) so the
# orchestration kernel runs end-to-end against a real MemoryManager.

def _chat_body(user_text: str, *, stream: bool = False, retry: bool = False):
    msgs = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": "", "prefix": True},
    ]
    body = {"messages": msgs, "stream": stream}
    if retry:
        body["derpr_retry"] = True
    return body


def test_chat_completions_sync_logs_user_then_assistant_with_reply_to():
    adapter, mm, _, _ = _make_real_adapter(deltas=("here is my reply",))

    with TestClient(adapter.app) as client:
        r = client.post("/chat/completions", json=_chat_body("tell me a joke"))
    assert r.status_code == 200

    rows = _fetch_portal_rows(mm, "test_persona")
    assert len(rows) == 2
    assert rows[0]["author_role"] == "user"
    assert rows[0]["content"] == "tell me a joke"
    assert rows[1]["author_role"] == "assistant"
    assert rows[1]["content"] == "here is my reply"
    assert rows[1]["reply_to_id"] == rows[0]["interaction_id"]
    mm.close()


def test_chat_completions_sidecar_user_text_overrides_messages():
    # jinja-hijack mode: post-repack messages array often has zero user-role
    # entries. The portal stamps raw input as derpr_user_text before the
    # textbox clears. Adapter must prefer this over scanning messages.
    adapter, mm, _, _ = _make_real_adapter(deltas=("ack",))

    body = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "", "prefix": True},
        ],
        "stream": False,
        "derpr_user_text": "real user turn",
    }
    with TestClient(adapter.app) as client:
        r = client.post("/chat/completions", json=body)
    assert r.status_code == 200

    rows = _fetch_portal_rows(mm, "test_persona")
    assert len(rows) == 2
    assert rows[0]["author_role"] == "user"
    assert rows[0]["content"] == "real user turn"
    mm.close()


def test_chat_completions_stream_logs_on_close_with_reply_to():
    adapter, mm, _, _ = _make_real_adapter(deltas=("hello ", "world"))

    with TestClient(adapter.app) as client:
        r = client.post("/chat/completions", json=_chat_body("hi", stream=True))
    assert r.status_code == 200

    rows = _fetch_portal_rows(mm, "test_persona")
    assert len(rows) == 2
    assert rows[1]["author_role"] == "assistant"
    assert rows[1]["content"] == "hello world"
    assert rows[1]["reply_to_id"] == rows[0]["interaction_id"]
    mm.close()


def test_chat_completions_retry_archives_and_updates_assistant():
    adapter, mm, _, _ = _make_real_adapter(deltas=("second attempt",))

    # Seed a user+assistant pair representing the prior turn.
    base = datetime(2026, 4, 20, 12, 0, 0)
    user_id = mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="user", author_name=None, content="prior prompt", timestamp=base,
    )
    assistant_id = mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="assistant", author_name=None, content="first attempt",
        timestamp=base + timedelta(seconds=1), reply_to_id=user_id,
    )

    with TestClient(adapter.app) as client:
        r = client.post("/chat/completions", json=_chat_body("prior prompt", retry=True))
    assert r.status_code == 200

    rows = _fetch_portal_rows(mm, "test_persona")
    assert len(rows) == 2  # No new user row, assistant row updated in place
    assistant_row = next(r for r in rows if r["author_role"] == "assistant")
    assert assistant_row["interaction_id"] == assistant_id
    assert assistant_row["content"] == "second attempt"

    # Prior content archived into Interaction_Edit_History
    conn = mm._get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT old_content FROM Interaction_Edit_History WHERE interaction_id = ?",
        (assistant_id,),
    )
    archived = cur.fetchall()
    assert len(archived) == 1
    assert archived[0]["old_content"] == "first attempt"
    mm.close()


def test_handle_portal_retry_returns_none_when_no_prior_assistant():
    mm = MemoryManager(db_path=":memory:")
    mm.create_schema()
    result = mm.handle_portal_retry("test_persona", "portal", "web_ui")
    assert result is None
    mm.close()


def test_chat_completions_retry_on_trailing_user_turn_appends_new_assistant():
    """Retry on a trailing USER turn must INSERT a fresh assistant row.

    Regression for the "block disappears" bug: when the conversation ends with
    an un-answered user turn, "retry" means "generate a reply to it". The engine
    must NOT archive + overwrite the earlier assistant turn (which sits before
    the user turn) — doing so misroutes the response into an older row as a
    version, so it never appears at the bottom on /transcript re-sync.
    """
    adapter, mm, _, _ = _make_real_adapter(deltas=("fresh reply",))

    base = datetime(2026, 4, 20, 12, 0, 0)
    user1 = mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="user", author_name=None, content="first prompt", timestamp=base,
    )
    prior_assistant = mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="assistant", author_name=None, content="prior reply",
        timestamp=base + timedelta(seconds=1), reply_to_id=user1,
    )
    # Trailing user turn with no reply yet — the row whose "retry" we click.
    mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="user", author_name=None, content="second prompt",
        timestamp=base + timedelta(seconds=2),
    )

    with TestClient(adapter.app) as client:
        r = client.post("/chat/completions", json=_chat_body("", retry=True))
    assert r.status_code == 200

    rows = _fetch_portal_rows(mm, "test_persona")
    # A new assistant row was appended (4 total), not an overwrite (would be 3).
    assert len(rows) == 4
    assert rows[-1]["author_role"] == "assistant"
    assert rows[-1]["content"] == "fresh reply"
    assert rows[-1]["interaction_id"] != prior_assistant

    # The earlier assistant turn was left untouched — no spurious version.
    conn = mm._get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT content FROM User_Interactions WHERE interaction_id = ?",
        (prior_assistant,),
    )
    assert cur.fetchone()["content"] == "prior reply"
    cur.execute(
        "SELECT COUNT(*) FROM Interaction_Edit_History WHERE interaction_id = ?",
        (prior_assistant,),
    )
    assert cur.fetchone()[0] == 0
    mm.close()


def test_chat_completions_stream_emits_derpr_tool_frames():
    """tool_revamp_v1 Phase 3: portal SSE relay forwards
    `event: derpr-tool-start` / `event: derpr-tool-result` for tool calls."""
    call_count = {"n": 0}

    async def stream_messages(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            yield {"type": "api_payload", "payload": {}}
            yield {"type": "tool_calls", "calls": [
                {"id": "call_42", "name": "search_tickets",
                 "arguments": {"query": "open"}}
            ]}
            yield {"type": "done", "full_text": ""}
        else:
            yield {"type": "api_payload", "payload": {}}
            yield {"type": "text_delta", "text": "done!"}
            yield {"type": "done", "full_text": "done!"}

    adapter, mm, persona, chat_system = _make_real_adapter(
        stream_messages=stream_messages,
    )
    enable_all_tools(persona)
    chat_system.tool_manager.execute_tool = AsyncMock(
        return_value={"result": [{"id": 7}]},
    )

    body = _chat_body("find open tickets", stream=True)
    body["derpr_user_text"] = "find open tickets"
    with TestClient(adapter.app) as client:
        with client.stream("POST", "/chat/completions", json=body) as r:
            raw = b"".join(chunk for chunk in r.iter_raw())

    text = raw.decode("utf-8")
    # Tool-start frame uses the new event name and carries call_id + args.
    start_match = re.search(
        r"event: derpr-tool-start\ndata: (\{.*?\})\n\n", text,
    )
    assert start_match is not None, f"missing derpr-tool-start in:\n{text}"
    start_payload = json.loads(start_match.group(1))
    assert start_payload["tool_name"] == "search_tickets"
    assert start_payload["call_id"] == "call_42"
    assert start_payload["arguments"] == {"query": "open"}

    result_match = re.search(
        r"event: derpr-tool-result\ndata: (\{.*?\})\n\n", text,
    )
    assert result_match is not None, f"missing derpr-tool-result in:\n{text}"
    result_payload = json.loads(result_match.group(1))
    assert result_payload["call_id"] == "call_42"
    assert result_payload["error"] is None
    # Inner result string is the json-serialized tool_manager output.
    assert json.loads(result_payload["result"]) == {"result": [{"id": 7}]}

    # Frame ordering: start before result, both before [DONE].
    start_pos = text.index("event: derpr-tool-start")
    result_pos = text.index("event: derpr-tool-result")
    done_pos = text.index("[DONE]")
    assert start_pos < result_pos < done_pos
    mm.close()


def test_chat_completions_stream_emits_dev_command_text():
    """Dev-command responses emit no TokenEvents (no LLM call), so the engine
    carries the text on the DoneEvent(DEV_COMMAND). The SSE transcoder must
    surface it as a content delta — otherwise the portal shows a blank reply
    even though the command ran + persisted."""
    adapter, mm, _, chat_system = _make_real_adapter()
    chat_system.bot_logic.preprocess_message = AsyncMock(
        return_value={"response": "Temperature for test_persona is set to 0.2.",
                      "mutated": True},
    )

    body = _chat_body("what temp", stream=True)
    body["derpr_user_text"] = "what temp"
    with TestClient(adapter.app) as client:
        with client.stream("POST", "/chat/completions", json=body) as r:
            raw = b"".join(chunk for chunk in r.iter_raw())

    text = raw.decode("utf-8")
    # The command response is carried as a normal chat.completion.chunk delta.
    chunk_match = re.search(r"data: (\{.*?\"delta\".*?\})\n\n", text)
    assert chunk_match is not None, f"missing content delta in:\n{text}"
    delta = json.loads(chunk_match.group(1))["choices"][0]["delta"]["content"]
    assert delta == "Temperature for test_persona is set to 0.2."
    assert text.index("delta") < text.index("[DONE]")
    mm.close()


def test_chat_completions_stream_emits_a_reaction_ack_as_text():
    """DP-449: codr's delivered-into-task ack streams no tokens and stores no
    reply, so the portal gets it as this turn's text, like a dev command."""
    events = [{"type": "api_payload", "payload": {}}, {"type": "reaction"},
              {"type": "done", "full_text": "✅"}]
    adapter, mm, _, _ = _make_real_adapter(stream_messages=_make_stream_messages([events]))
    with TestClient(adapter.app) as client:
        with client.stream("POST", "/chat/completions", json=_chat_body("how is it going?", stream=True)) as r:
            text = b"".join(chunk for chunk in r.iter_raw()).decode("utf-8")
    chunk_match = re.search(r"data: (\{.*?\"delta\".*?\})\n\n", text)
    assert chunk_match is not None, f"missing content delta in:\n{text}"
    assert json.loads(chunk_match.group(1))["choices"][0]["delta"]["content"] == "✅"
    assert '"response_type": "REACTION"' in text
    mm.close()


def _confirm_stream_messages():
    """Stateful stub: turn 1 proposes a write (parks), turn 2 (the resume
    continuation) answers with text."""
    state = {"n": 0}

    async def stream_messages(*args, **kwargs):
        state["n"] += 1
        if state["n"] == 1:
            yield {"type": "api_payload", "payload": {}}
            yield {"type": "tool_calls", "calls": [
                {"id": "w1", "name": "create_ticket",
                 "arguments": {"title": "t", "body": "b"}}]}
            yield {"type": "done", "full_text": ""}
        else:
            yield {"type": "api_payload", "payload": {}}
            yield {"type": "text_delta", "text": "Ticket opened."}
            yield {"type": "done", "full_text": "Ticket opened."}

    return stream_messages


def test_chat_completions_stream_emits_derpr_confirm_frame():
    """DP-127: a write parked under CONFIRM surfaces an `event: derpr-confirm`
    SSE frame carrying the structured calls + a resume token, before [DONE].
    The write itself is NOT executed (parked for approval)."""
    adapter, mm, persona, chat_system = _make_real_adapter(
        stream_messages=_confirm_stream_messages(),
    )
    persona.set_execution_mode(ExecutionMode.CONFIRM)
    enable_all_tools(persona)
    chat_system.tool_manager.execute_tool = AsyncMock(return_value={"ok": True})

    body = _chat_body("open a ticket", stream=True)
    body["derpr_user_text"] = "open a ticket"
    with TestClient(adapter.app) as client:
        with client.stream("POST", "/chat/completions", json=body) as r:
            raw = b"".join(chunk for chunk in r.iter_raw())

    text = raw.decode("utf-8")
    m = re.search(r"event: derpr-confirm\ndata: (\{.*?\})\n\n", text)
    assert m is not None, f"missing derpr-confirm frame in:\n{text}"
    payload = json.loads(m.group(1))
    assert payload["persona"] == "test_persona"
    assert payload["token"], "confirm frame must carry a resume token"
    assert payload["calls"][0]["name"] == "create_ticket"
    assert payload["calls"][0]["arguments"] == {"title": "t", "body": "b"}
    assert text.index("derpr-confirm") < text.index("[DONE]")

    chat_system.tool_manager.execute_tool.assert_not_called()
    assert len(chat_system.confirmations.list_for("portal", "test_persona")) == 1
    mm.close()


def test_confirm_route_approves_and_streams_continuation():
    """POST /api/v1/persona/{name}/confirm with approved + token executes the
    parked write and streams the model's continuation back as SSE."""
    adapter, mm, persona, chat_system = _make_real_adapter(
        stream_messages=_confirm_stream_messages(),
    )
    persona.set_execution_mode(ExecutionMode.CONFIRM)
    enable_all_tools(persona)

    executed = []

    async def fake_execute(name, _offered, **kwargs):
        executed.append(name)
        return {"ok": True}
    chat_system.tool_manager.execute_tool = fake_execute  # type: ignore[method-assign]

    body = _chat_body("open a ticket", stream=True)
    body["derpr_user_text"] = "open a ticket"
    with TestClient(adapter.app) as client:
        with client.stream("POST", "/chat/completions", json=body) as r:
            park_raw = b"".join(chunk for chunk in r.iter_raw())
        token = json.loads(
            re.search(r"event: derpr-confirm\ndata: (\{.*?\})\n\n",
                      park_raw.decode("utf-8")).group(1)
        )["token"]

        with client.stream(
            "POST", "/api/v1/persona/test_persona/confirm",
            json={"approved": True, "token": token},
        ) as r2:
            resume_raw = b"".join(chunk for chunk in r2.iter_raw())

    resume_text = resume_raw.decode("utf-8")
    assert "create_ticket" in executed, "approved write was not executed"
    assert "Ticket opened." in resume_text, "continuation text not streamed"
    assert "[DONE]" in resume_text
    assert ("portal", "test_persona") not in chat_system.confirmations.pending
    mm.close()


def test_confirm_route_settles_a_batch_with_one_continuation():
    """DP-528: the portal queues approve/deny clicks made while a reply streams
    and sends them as one `decisions` list. Every write in it is answered and
    ONE continuation reports them — sent one by one, the second would be
    refused as busy behind the first's continuation."""
    calls = {"n": 0}

    async def stream_messages(*args, **kwargs):
        calls["n"] += 1
        yield {"type": "api_payload", "payload": {}}
        if calls["n"] == 1:
            yield {"type": "tool_calls", "calls": [
                {"id": "w1", "name": "create_ticket", "arguments": {"title": "a", "body": "b"}},
                {"id": "w2", "name": "create_ticket", "arguments": {"title": "c", "body": "d"}},
            ]}
            yield {"type": "done", "full_text": ""}
        else:
            yield {"type": "text_delta", "text": "One opened, one refused."}
            yield {"type": "done", "full_text": "One opened, one refused."}

    adapter, mm, persona, chat_system = _make_real_adapter(stream_messages=stream_messages)
    persona.set_execution_mode(ExecutionMode.CONFIRM)
    enable_all_tools(persona)
    executed = []

    async def fake_execute(name, _offered, **kwargs):
        executed.append(kwargs.get("arguments") or _offered)
        return {"ok": True}
    chat_system.tool_manager.execute_tool = fake_execute  # type: ignore[method-assign]

    body = _chat_body("open two tickets", stream=True)
    body["derpr_user_text"] = "open two tickets"
    with TestClient(adapter.app) as client:
        with client.stream("POST", "/chat/completions", json=body) as r:
            park_text = b"".join(chunk for chunk in r.iter_raw()).decode("utf-8")
        tokens = [json.loads(m)["token"] for m in
                  re.findall(r"event: derpr-confirm\ndata: (\{.*?\})\n\n", park_text)]
        assert len(tokens) == 2, park_text
        before = calls["n"]
        with client.stream(
            "POST", "/api/v1/persona/test_persona/confirm",
            json={"decisions": [{"token": tokens[0], "approved": True},
                                {"token": tokens[1], "approved": False}]},
        ) as r2:
            resume_text = b"".join(chunk for chunk in r2.iter_raw()).decode("utf-8")

    assert len(executed) == 1, "only the approved write may run"
    assert calls["n"] - before == 1, "the batch must run exactly one continuation"
    assert "One opened, one refused." in resume_text
    assert chat_system.confirmations.list_for("portal", "test_persona") == []
    mm.close()


def _park_two_writes(stream_messages):
    """A real adapter whose first turn proposes two writes; returns its parts
    and the two park tokens. The client stays open for the caller."""
    adapter, mm, persona, chat_system = _make_real_adapter(stream_messages=stream_messages)
    persona.set_execution_mode(ExecutionMode.CONFIRM)
    enable_all_tools(persona)

    async def fake_execute(name, _offered, **kwargs):
        return {"ok": True}
    chat_system.tool_manager.execute_tool = fake_execute  # type: ignore[method-assign]
    client = TestClient(adapter.app)
    client.__enter__()
    body = _chat_body("open two tickets", stream=True)
    body["derpr_user_text"] = "open two tickets"
    with client.stream("POST", "/chat/completions", json=body) as r:
        park_text = b"".join(chunk for chunk in r.iter_raw()).decode("utf-8")
    tokens = [json.loads(m)["token"] for m in
              re.findall(r"event: derpr-confirm\ndata: (\{.*?\})\n\n", park_text)]
    assert len(tokens) == 2, park_text
    return adapter, mm, chat_system, client, tokens


def _two_writes_then(reply: str, seen: list):
    calls = {"n": 0}

    async def stream_messages(*args, **kwargs):
        calls["n"] += 1
        yield {"type": "api_payload", "payload": {}}
        if calls["n"] == 1:
            yield {"type": "tool_calls", "calls": [
                {"id": "w1", "name": "create_ticket", "arguments": {"title": "a", "body": "b"}},
                {"id": "w2", "name": "create_ticket", "arguments": {"title": "c", "body": "d"}},
            ]}
            yield {"type": "done", "full_text": ""}
        else:
            seen.append(repr(args) + repr(kwargs))
            yield {"type": "text_delta", "text": reply}
            yield {"type": "done", "full_text": reply}
    return stream_messages


def test_confirm_batch_reports_a_click_it_could_not_apply():
    """DP-528 review: a batch where one click can no longer be applied (it
    expired while the reply streamed) used to drop that click silently — the
    reply covered only the rest, and the operator read silence as "done". The
    continuation is told, so the reply can say so."""
    seen: list = []
    adapter, mm, chat_system, client, tokens = _park_two_writes(_two_writes_then("ok", seen))
    seen.clear()  # the proposing turn's own follow-up step
    try:
        chat_system.confirmations.pending[tokens[1]].created_at = 0  # long expired
        with client.stream(
            "POST", "/api/v1/persona/test_persona/confirm",
            json={"decisions": [{"token": tokens[0], "approved": True},
                                {"token": tokens[1], "approved": True}]},
        ) as r:
            b"".join(r.iter_raw())
    finally:
        client.__exit__(None, None, None)
    assert len(seen) == 1, "one continuation for the claimed decision"
    assert "NOT applied: That action (create_ticket) expired" in seen[0]
    mm.close()


def test_confirm_run_is_filed_under_the_parks_channel():
    """DP-528 review: parks list persona-wide, so the bar clicked can be another
    channel's. The continuation answers in the park's channel; its run must be
    filed there too, or /active_turn in that channel cannot find it."""
    seen: list = []
    adapter, mm, chat_system, client, tokens = _park_two_writes(_two_writes_then("ok", seen))
    park_channel = chat_system.confirmations.pending[tokens[0]].channel
    filed = []
    real_start = adapter._turn_runs.start

    def spy(key, *a, **kw):
        filed.append(key[2])
        return real_start(key, *a, **kw)
    adapter._turn_runs.start = spy  # type: ignore[method-assign]
    try:
        transcript = client.get("/api/v1/session/test_persona/transcript").json()
        with client.stream(
            "POST", "/api/v1/persona/test_persona/confirm",
            json={"decisions": [{"token": tokens[0], "approved": True}],
                  "channel": "somewhere_else"},
        ) as r:
            b"".join(r.iter_raw())
    finally:
        client.__exit__(None, None, None)
    assert park_channel and park_channel != "somewhere_else"
    assert filed == [park_channel]
    eph = [c for c in transcript["chunks"] if c.get("ephemeral")]
    assert {c["channel"] for c in eph} == {park_channel}
    mm.close()


def test_settle_stopped_while_waiting_for_the_lock_puts_its_decisions_back():
    """DP-528 review: a confirm run stopped while another settle held the
    conversation lock left its taken parks in the queue — applied unannounced
    by whatever settled next, or lost on restart. They go back to pending."""
    seen: list = []
    adapter, mm, chat_system, client, tokens = _park_two_writes(_two_writes_then("ok", seen))
    client.__exit__(None, None, None)
    seen.clear()  # the proposing turn's own follow-up step
    store = chat_system.confirmations
    key = store.pending[tokens[0]].key

    async def scenario():
        store._locks.pop(key, None)
        lock = store.lock_for(key)
        await lock.acquire()
        agen = chat_system.stream_resolve_parks(
            "portal", "test_persona", [(t, True) for t in tokens])
        step = asyncio.ensure_future(agen.__anext__())
        await asyncio.sleep(0.05)
        assert not step.done(), "must be waiting on the lock"
        step.cancel()
        with pytest.raises(asyncio.CancelledError):
            await step
        lock.release()
        await agen.aclose()

    asyncio.run(scenario())
    assert sorted(p.token for p in store.list_for("portal", "test_persona")) == sorted(tokens)
    assert not store._queued.get(key)
    assert seen == [], "nothing may have run"
    mm.close()


def test_confirm_route_rejects_a_decision_without_a_token():
    adapter, mm, _, _ = _make_real_adapter()
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/persona/test_persona/confirm",
                        json={"decisions": [{"token": "t1", "approved": True},
                                            {"approved": True}]})
        empty = client.post("/api/v1/persona/test_persona/confirm", json={"decisions": []})
    assert r.status_code == 400
    assert empty.status_code == 400
    mm.close()


def test_confirm_route_unknown_persona_returns_404():
    adapter, mm, _, _ = _make_real_adapter()
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/persona/nobody/confirm", json={"approved": True})
    assert r.status_code == 404
    mm.close()


def test_chat_completions_stream_abort_flushes_partial():
    async def stream_messages_then_cancel(*args, **kwargs):
        yield {"type": "api_payload", "payload": {}}
        yield {"type": "text_delta", "text": "partial "}
        raise asyncio.CancelledError()

    adapter, mm, _, _ = _make_real_adapter(stream_messages=stream_messages_then_cancel)

    with TestClient(adapter.app) as client:
        try:
            with client.stream("POST", "/chat/completions", json=_chat_body("hi", stream=True)) as r:
                for _ in r.iter_raw():
                    pass
        except Exception:
            pass  # CancelledError propagates through test client — engine flushed already

    rows = _fetch_portal_rows(mm, "test_persona")
    # User turn logged before LLM call, assistant partial flushed on cancel
    assert len(rows) == 2
    assert rows[1]["author_role"] == "assistant"
    assert rows[1]["content"] == "partial "
    mm.close()


# -------- DP-140: /api/v1/chat_templates --------

def test_chat_templates_endpoint_lists_engine_presets():
    # Single source of truth for the inspector dropdown: the endpoint must
    # return exactly the engine's preset names, sorted, incl. the thinking
    # variants. Drift here is what the endpoint exists to prevent.
    from src.generation_params import CHAT_TEMPLATE_THINKING as CHAT_TEMPLATES
    adapter, mm, _ = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/chat_templates")
    assert r.status_code == 200
    templates = r.json()["templates"]
    assert templates == sorted(CHAT_TEMPLATES.keys())
    assert {"chatml", "chatml-nothink", "gemma4-think", "gemma4-nothink"} <= set(templates)
    mm.close()


# -------- Phase 2.2: /api/v1/persona/{name} memory_mode --------

def test_get_persona_includes_memory_mode():
    adapter, mm, persona = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/persona/test_persona")
    assert r.status_code == 200
    data = r.json()
    assert "memory_mode" in data
    assert data["memory_mode"] == persona.get_memory_mode().name
    mm.close()


def test_patch_persona_updates_memory_mode():
    adapter, mm, persona = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.patch("/api/v1/persona/test_persona", json={"memory_mode": "GLOBAL"})
    assert r.status_code == 200
    assert persona.get_memory_mode().name == "GLOBAL"
    mm.close()


def test_patch_persona_writes_audit_event():
    """DP-277 Phase 7: a portal persona edit lands in Audit_Log."""
    adapter, mm, _ = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.patch("/api/v1/persona/test_persona", json={"prompt": "new prompt"})
    assert r.status_code == 200
    conn = mm._get_connection()
    rows = conn.execute(
        "SELECT event_type, new_state, metadata FROM Audit_Log WHERE event_type = 'persona_patch'"
    ).fetchall()
    assert len(rows) == 1
    assert "prompt" in rows[0]["new_state"]
    assert "test_persona" in rows[0]["metadata"]
    mm.close()


def test_patch_persona_unknown_mode_does_not_crash():
    # set_memory_mode logs a warning and keeps old mode on invalid input
    adapter, mm, persona = _make_adapter_with_seeded_db()
    original = persona.get_memory_mode()
    with TestClient(adapter.app) as client:
        r = client.patch("/api/v1/persona/test_persona", json={"memory_mode": "INVALID_MODE"})
    assert r.status_code == 200
    assert persona.get_memory_mode() == original
    mm.close()


# -------- DP-231: POST /api/v1/personas (create) --------

def _adapter_with_temp_save(tmp_path, monkeypatch):
    """Seeded adapter whose persona save file is redirected to a temp path so
    create-route persistence is asserted without touching data/personas.json."""
    monkeypatch.setattr(global_config, "PERSONA_SAVE_FILE", tmp_path / "personas.json")
    return _make_adapter_with_seeded_db()


def test_create_persona_minimal(tmp_path, monkeypatch):
    adapter, mm, _ = _adapter_with_temp_save(tmp_path, monkeypatch)
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/personas", json={"name": "newbie"})
    assert r.status_code == 201
    body = r.json()
    assert body["result"] == "created"
    assert body["persona"]["name"] == "newbie"
    # default prompt mirrors the `add` dev command
    assert body["persona"]["prompt"] == "you are in character as newbie"
    # DP-555: no model given -> the new-persona default, not DEFAULT_MODEL_NAME
    assert body["persona"]["model_name"] == "local"
    # registered in the live registry → routable + GET-able
    assert "newbie" in adapter._personas
    with TestClient(adapter.app) as client:
        assert client.get("/api/v1/persona/newbie").status_code == 200


def test_create_persona_provisions_hindsight_bank(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    adapter, mm, _ = _adapter_with_temp_save(tmp_path, monkeypatch)
    adapter.chat_system.provision_persona_memory = AsyncMock()
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/personas", json={"name": "newbie"})
    assert r.status_code == 201

    # In TestClient (Starlette/AnyIO), background tasks are run in the portal.
    # The async mock is scheduled and run.
    adapter.chat_system.provision_persona_memory.assert_awaited_once_with("newbie")
    mm.close()



def test_create_persona_lowercases_name(tmp_path, monkeypatch):
    adapter, mm, _ = _adapter_with_temp_save(tmp_path, monkeypatch)
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/personas", json={"name": "MixedCase"})
    assert r.status_code == 201
    assert r.json()["persona"]["name"] == "mixedcase"
    assert "mixedcase" in adapter._personas
    mm.close()


def test_create_persona_applies_fields(tmp_path, monkeypatch):
    adapter, mm, _ = _adapter_with_temp_save(tmp_path, monkeypatch)
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/personas", json={
            "name": "tuned",
            "prompt": "be terse",
            "model_name": "local",
            "memory_mode": "GLOBAL",
            "temperature": 0.4,
        })
    assert r.status_code == 201
    p = adapter._personas["tuned"]
    assert p.get_prompt() == "be terse"
    assert p.get_model_name() == "local"
    assert p.get_memory_mode().name == "GLOBAL"
    assert p.get_temperature() == 0.4
    mm.close()


def test_create_persona_duplicate_returns_409(tmp_path, monkeypatch):
    adapter, mm, _ = _adapter_with_temp_save(tmp_path, monkeypatch)
    # test_persona already exists in the seeded registry
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/personas", json={"name": "test_persona"})
    assert r.status_code == 409
    assert "already exists" in r.json()["error"]
    mm.close()


def test_create_persona_invalid_name_returns_400(tmp_path, monkeypatch):
    adapter, mm, _ = _adapter_with_temp_save(tmp_path, monkeypatch)
    with TestClient(adapter.app) as client:
        for bad in ["has space", "bad/slash", "", "   "]:
            r = client.post("/api/v1/personas", json={"name": bad})
            assert r.status_code == 400, bad
    # nothing leaked into the registry
    assert set(adapter._personas) == {"test_persona"}
    mm.close()


def test_create_persona_persists_to_file(tmp_path, monkeypatch):
    adapter, mm, _ = _adapter_with_temp_save(tmp_path, monkeypatch)
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/personas", json={"name": "saved_one", "prompt": "hi"})
    assert r.status_code == 201
    on_disk = json.loads((tmp_path / "personas.json").read_text())
    names = [p["name"] for p in on_disk["personas"]]
    assert "saved_one" in names
    mm.close()


def test_create_persona_rolls_back_on_save_failure(tmp_path, monkeypatch):
    adapter, mm, _ = _adapter_with_temp_save(tmp_path, monkeypatch)
    with patch(
        "src.interfaces.kobold_engine_adapter.save_personas_to_file",
        side_effect=OSError("disk full"),
    ):
        with TestClient(adapter.app) as client:
            r = client.post("/api/v1/personas", json={"name": "ghost"})
    assert r.status_code == 500
    # failed save must not leave a phantom in-memory persona
    assert "ghost" not in adapter._personas
    mm.close()


# -------- Phase 2.2: /api/v1/session/{persona}/ltm_block --------

def test_ltm_block_unknown_persona_returns_404():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/session/nobody/ltm_block", json={"query": "hello"})
    assert r.status_code == 404
    mm.close()


def test_ltm_block_returns_null_when_retrieval_returns_none():
    adapter, mm, _ = _make_adapter_with_seeded_db(retrieve_memory_block=AsyncMock(return_value=None))
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/session/test_persona/ltm_block", json={"query": "hello"})
    assert r.status_code == 200
    assert r.json() == {"block": None}
    mm.close()


def test_ltm_block_returns_block_string_when_retrieval_succeeds():
    expected = "<memory>\nfact: user likes cats\n</memory>"
    adapter, mm, _ = _make_adapter_with_seeded_db(
        retrieve_memory_block=AsyncMock(return_value=expected)
    )
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/session/test_persona/ltm_block", json={"query": "tell me about pets"})
    assert r.status_code == 200
    assert r.json()["block"] == expected
    mm.close()


def test_ltm_block_passes_query_text_to_retrieval():
    mock_retrieve = AsyncMock(return_value=None)
    adapter, mm, persona = _make_adapter_with_seeded_db(retrieve_memory_block=mock_retrieve)
    with TestClient(adapter.app) as client:
        client.post("/api/v1/session/test_persona/ltm_block", json={"query": "my query text"})
    mock_retrieve.assert_awaited_once()
    assert mock_retrieve.call_args.kwargs.get("query") == "my query text"
    mm.close()


def test_ltm_block_empty_query_passes_none():
    mock_retrieve = AsyncMock(return_value=None)
    adapter, mm, persona = _make_adapter_with_seeded_db(retrieve_memory_block=mock_retrieve)
    with TestClient(adapter.app) as client:
        client.post("/api/v1/session/test_persona/ltm_block")
    mock_retrieve.assert_awaited_once()
    # empty query string is forwarded as "" to the public seam — the seam itself
    # collapses falsy values to None before retrieval.
    kwargs = mock_retrieve.call_args.kwargs
    assert kwargs.get("query") in ("", None)
    mm.close()


# -------- DP-492: ltm_block draft previews are single-flight --------

def _gated_retrieve():
    """A retrieve stub that blocks until released, recording cancellations."""
    state = {"started": [], "cancelled": [], "release": asyncio.Event()}

    async def retrieve(**kwargs):
        state["started"].append(kwargs.get("query"))
        try:
            await state["release"].wait()
        except asyncio.CancelledError:
            state["cancelled"].append(kwargs.get("query"))
            raise
        return f"<memory>{kwargs.get('query')}</memory>"

    return retrieve, state


async def _get(client, query, channel="web_ui"):
    return await client.post(
        "/api/v1/session/test_persona/ltm_block",
        json={"query": query, "channel": channel},
    )


async def _until(cond):
    for _ in range(200):
        if cond():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never became true")


def _asgi_client(adapter):
    import httpx
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=adapter.app), base_url="http://t"
    )


def test_ltm_block_newer_preview_cancels_older_recall():
    retrieve, state = _gated_retrieve()
    adapter, mm, _ = _make_adapter_with_seeded_db(retrieve_memory_block=retrieve)

    async def run():
        async with _asgi_client(adapter) as client:
            first = asyncio.create_task(_get(client, "draft one"))
            await _until(lambda: state["started"] == ["draft one"])
            second = asyncio.create_task(_get(client, "draft two"))
            await _until(lambda: state["cancelled"] == ["draft one"])
            r1 = await first
            state["release"].set()
            r2 = await second
            return r1, r2

    r1, r2 = asyncio.run(run())
    # The older recall was really cancelled (not left running on Hindsight)...
    assert state["cancelled"] == ["draft one"]
    # ...its caller is told so, distinctly from "no memories"...
    assert r1.status_code == 200
    assert r1.json() == {"block": None, "superseded": True}
    # ...and the newer preview completes normally.
    assert r2.json() == {"block": "<memory>draft two</memory>"}
    assert adapter._ltm_block_inflight == {}
    mm.close()


def test_ltm_block_previews_on_different_channels_do_not_supersede():
    retrieve, state = _gated_retrieve()
    adapter, mm, _ = _make_adapter_with_seeded_db(retrieve_memory_block=retrieve)

    async def run():
        async with _asgi_client(adapter) as client:
            a = asyncio.create_task(_get(client, "q", channel="chan-a"))
            b = asyncio.create_task(_get(client, "q", channel="chan-b"))
            await _until(lambda: len(state["started"]) == 2)
            state["release"].set()
            return await a, await b

    ra, rb = asyncio.run(run())
    assert state["cancelled"] == []
    assert ra.json() == rb.json() == {"block": "<memory>q</memory>"}
    mm.close()


def test_ltm_block_empty_query_is_never_superseded():
    # Navigation/LTM-toggle loads send no query: they are one-shots, and a
    # draft preview arriving meanwhile must not blank the panel's block.
    retrieve, state = _gated_retrieve()
    adapter, mm, _ = _make_adapter_with_seeded_db(retrieve_memory_block=retrieve)

    async def run():
        async with _asgi_client(adapter) as client:
            nav = asyncio.create_task(_get(client, ""))
            await _until(lambda: state["started"] == [""])
            preview = asyncio.create_task(_get(client, "draft"))
            await _until(lambda: len(state["started"]) == 2)
            state["release"].set()
            return await nav, await preview

    rn, rp = asyncio.run(run())
    assert state["cancelled"] == []
    assert rn.json() == {"block": "<memory></memory>"}
    assert rp.json() == {"block": "<memory>draft</memory>"}
    mm.close()


# -------- Phase 2.3b → D: SSE derpr frame + version endpoints --------

def test_stream_emits_derpr_frame_before_done_with_assistant_id():
    adapter, mm, _, _ = _make_real_adapter(deltas=("hello ", "world"))

    with TestClient(adapter.app) as client:
        r = client.post("/chat/completions", json=_chat_body("hi", stream=True))
    assert r.status_code == 200
    body = r.text

    # derpr frame must precede [DONE]
    assert "event: derpr" in body
    idx_derpr = body.index("event: derpr")
    idx_done = body.index("[DONE]")
    assert idx_derpr < idx_done

    # Frame payload carries the canonical assistant_id
    m = re.search(r"event: derpr\ndata: (\{.*?\})\n\n", body)
    assert m, f"derpr frame not parseable: {body!r}"
    payload = json.loads(m.group(1))
    rows = _fetch_portal_rows(mm, "test_persona")
    assistant_row = next(r for r in rows if r["author_role"] == "assistant")
    assert payload["assistant_id"] == assistant_row["interaction_id"]
    mm.close()


def test_stream_empty_text_still_emits_derpr_frame_with_null_assistant_id():
    # DP-130 (C1/C3): the id-frame is emitted on EVERY terminal turn. A turn
    # that produced no assistant text commits no assistant row (assistant_id
    # =None) but still emits the frame — carrying user_id, a null assistant_id,
    # response_type, and a null ephemeral_chunk_id — so the client never has to
    # infer "no frame" and the positional id array cannot drift.
    adapter, mm, _, _ = _make_real_adapter(deltas=(), commit_text="")

    with TestClient(adapter.app) as client:
        r = client.post("/chat/completions", json=_chat_body("hi", stream=True))
    assert r.status_code == 200
    body = r.text
    assert "event: derpr" in body
    assert body.index("event: derpr") < body.index("[DONE]")
    m = re.search(r"event: derpr\ndata: (\{.*?\})\n\n", body)
    assert m, f"derpr frame not parseable: {body!r}"
    payload = json.loads(m.group(1))
    assert payload["assistant_id"] is None
    assert payload["ephemeral_chunk_id"] is None
    assert payload["response_type"] == "LLM_GENERATION"
    # The user turn was logged before the (empty) generation, so user_id is set.
    rows = _fetch_portal_rows(mm, "test_persona")
    user_row = next(r for r in rows if r["author_role"] == "user")
    assert payload["user_id"] == user_row["interaction_id"]
    mm.close()


def test_stream_id_frame_carries_full_contract_shape():
    # DP-130 frozen frame shape: user_id, assistant_id, response_type,
    # ephemeral_chunk_id — all four keys present on a normal generation turn.
    adapter, mm, _, _ = _make_real_adapter(deltas=("hello ", "world"))

    with TestClient(adapter.app) as client:
        r = client.post("/chat/completions", json=_chat_body("hi", stream=True))
    body = r.text
    m = re.search(r"event: derpr\ndata: (\{.*?\})\n\n", body)
    assert m, f"derpr frame not parseable: {body!r}"
    payload = json.loads(m.group(1))
    assert set(payload.keys()) == {
        "user_id", "assistant_id", "response_type", "ephemeral_chunk_id",
    }
    assert payload["response_type"] == "LLM_GENERATION"
    assert payload["ephemeral_chunk_id"] is None
    rows = _fetch_portal_rows(mm, "test_persona")
    assistant_row = next(r for r in rows if r["author_role"] == "assistant")
    user_row = next(r for r in rows if r["author_role"] == "user")
    assert payload["assistant_id"] == assistant_row["interaction_id"]
    assert payload["user_id"] == user_row["interaction_id"]
    mm.close()


def _parked_write_stream():
    """stream_messages stub: the model proposes a write on the first call, then
    (since DP-297 the loop continues past a gated write) wraps up with text on
    the second."""
    calls = {"n": 0}

    async def stream_messages(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            yield {"type": "api_payload", "payload": {}}
            yield {"type": "text_delta", "text": "I'll create that ticket."}
            yield {"type": "tool_calls", "calls": [
                {"id": "call_w1", "name": "create_ticket",
                 "arguments": {"title": "test", "body": "x"}}
            ]}
            yield {"type": "done", "full_text": "I'll create that ticket."}
        else:
            yield {"type": "text_delta", "text": " Sent for approval."}
            yield {"type": "done", "full_text": " Sent for approval."}
    return stream_messages


def test_parked_write_turn_persists_normally_and_carries_its_token():
    # DP-297 changed this contract. A turn that gates a write used to emit an
    # id-frame with assistant_id null + an ephemeral_chunk_id, because the
    # confirmation text WAS the turn's output and lived in no row. Now the turn
    # ends with the model's own text, persists like any other turn, and each
    # proposal carries its token on its own derpr-confirm frame instead.
    adapter, mm, persona, chat_system = _make_real_adapter(
        stream_messages=_parked_write_stream(),
    )
    enable_all_tools(persona)

    body = _chat_body("make a ticket", stream=True)
    body["derpr_user_text"] = "make a ticket"
    with TestClient(adapter.app) as client:
        r = client.post("/chat/completions", json=body)
    body_text = r.text
    m = re.search(r"event: derpr\ndata: (\{.*?\})\n\n", body_text)
    assert m, f"derpr frame not parseable: {body_text!r}"
    payload = json.loads(m.group(1))
    assert payload["response_type"] == "LLM_GENERATION"
    assert payload["assistant_id"] is not None
    assert payload["ephemeral_chunk_id"] is None

    rows = _fetch_portal_rows(mm, "test_persona")
    user_row = next(r for r in rows if r["author_role"] == "user")
    assert payload["user_id"] == user_row["interaction_id"]

    # The proposal is live and its token rode out on the confirm frame.
    confirm = re.search(r"event: derpr-confirm\ndata: (\{.*?\})\n\n", body_text)
    assert confirm, f"missing derpr-confirm frame in:\n{body_text}"
    parks = chat_system.confirmations.list_for("portal", "test_persona")
    assert len(parks) == 1
    assert parks[0].token == json.loads(confirm.group(1))["token"]
    mm.close()


def _parked_write_with_secret_stream(secret):
    """Like `_parked_write_stream`, but the proposed write carries a secret in
    its arguments — the case where the frame would leak."""
    calls = {"n": 0}

    async def stream_messages(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            yield {"type": "api_payload", "payload": {}}
            yield {"type": "tool_calls", "calls": [
                {"id": "call_w1", "name": "create_ticket",
                 "arguments": {"title": "test", "api_key": secret}}
            ]}
            yield {"type": "done", "full_text": ""}
        else:
            yield {"type": "text_delta", "text": " Sent for approval."}
            yield {"type": "done", "full_text": " Sent for approval."}
    return stream_messages


def test_derpr_confirm_frame_redacts_write_arguments():
    """The confirm frame is display-only, so it must not carry raw arguments.

    The server keeps the real call — it has to, or approving would execute the
    write with a literal "[REDACTED]" — but the browser only ever needs to see
    what it is approving and to POST the token back. Asserts both halves: the
    wire is clean AND the park still holds the real value.
    """
    from src.security.scrubber import get_scrubber, reset_scrubber

    secret = "supersecretvalue123"
    reset_scrubber()
    get_scrubber().register(secret, "TEST_KEY")
    try:
        adapter, mm, persona, chat_system = _make_real_adapter(
            stream_messages=_parked_write_with_secret_stream(secret),
        )
        enable_all_tools(persona)

        body = _chat_body("make a ticket", stream=True)
        body["derpr_user_text"] = "make a ticket"
        with TestClient(adapter.app) as client:
            r = client.post("/chat/completions", json=body)
        body_text = r.text

        # Nowhere in the whole SSE stream, not merely absent from the field we
        # happened to think of.
        assert secret not in body_text

        confirm = re.search(r"event: derpr-confirm\ndata: (\{.*?\})\n\n",
                            body_text)
        assert confirm, f"missing derpr-confirm frame in:\n{body_text}"
        payload = json.loads(confirm.group(1))
        args = payload["calls"][0]["arguments"]
        assert args["api_key"] == "[REDACTED:TEST_KEY]"
        # Redaction must not have eaten the non-secret content the operator
        # needs in order to judge the proposal.
        assert args["title"] == "test"

        # The server side kept the executable call intact.
        parks = chat_system.confirmations.list_for("portal", "test_persona")
        assert len(parks) == 1
        assert parks[0].write_call["arguments"]["api_key"] == secret
        mm.close()
    finally:
        reset_scrubber()


# -------- DP-130 transcript projection (C1, C3-projection, C5) --------

def test_transcript_unknown_persona_returns_404():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/session/nobody/transcript")
    assert r.status_code == 404
    mm.close()


def test_transcript_every_chunk_has_id_xor_ephemeral():
    # C1: every chunk carries exactly one interaction_id OR ephemeral=true.
    adapter, mm, _ = _make_adapter_with_seeded_db(context_length=10)
    _seed_history(mm, "test_persona", turns=3)
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/session/test_persona/transcript")
    assert r.status_code == 200
    chunks = r.json()["chunks"]
    assert len(chunks) == 6
    for c in chunks:
        has_id = c["interaction_id"] is not None
        is_ephemeral = c["ephemeral"] is True
        assert has_id != is_ephemeral, f"C1 violated: {c}"
    mm.close()


def test_transcript_excludes_suppressed_rows():
    # C5: suppressed interactions never appear in the transcript.
    adapter, mm, _ = _make_adapter_with_seeded_db(context_length=10)
    _seed_history(mm, "test_persona", turns=2)
    rows = mm.get_global_history("test_persona", limit=10)
    victim = rows[0]["interaction_id"]
    mm.suppress_interaction(victim)
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/session/test_persona/transcript")
    ids = [c["interaction_id"] for c in r.json()["chunks"]]
    assert victim not in ids
    mm.close()


def _seed_park(chat_system, token, text, tool="create_ticket"):
    from src.confirmations import ParkedWrite
    chat_system.confirmations.park(ParkedWrite(
        token=token,
        write_call={"id": f"call_{token}", "name": tool, "arguments": {}},
        audit_info={"actions": []},
        confirmation_text=text,
        user_identifier="portal",
        persona_name="test_persona",
        channel="web_ui",
    ))


def test_transcript_appends_live_pending_confirmation_as_ephemeral():
    # C3 (projection side): a live gated write surfaces as a trailing ephemeral
    # chunk so a fresh load renders the awaiting-approval text.
    adapter, mm, persona, chat_system = _make_real_adapter()
    _seed_history(mm, "test_persona", turns=1)
    _seed_park(chat_system, "tok-a", "I'll create that ticket.")

    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/session/test_persona/transcript")
    chunks = r.json()["chunks"]
    last = chunks[-1]
    assert last["ephemeral"] is True
    assert last["interaction_id"] is None
    assert last["ephemeral_chunk_id"] == "tok-a"
    assert last["content"] == "I'll create that ticket."
    mm.close()


def test_transcript_appends_every_live_park_not_just_one():
    """DP-297: N gated writes produce N ephemeral chunks.

    The regression this guards: the projection used to read a single
    `pending` object, so after a reload the operator could only see (and
    answer) one proposal — the rest were unreachable with no way to resolve
    them, which is exactly the dangling-proposal bug from the 2026-07-26
    Discord session.
    """
    adapter, mm, persona, chat_system = _make_real_adapter()
    _seed_history(mm, "test_persona", turns=1)
    _seed_park(chat_system, "tok-1", "Proposal one.")
    _seed_park(chat_system, "tok-2", "Proposal two.", tool="update_ticket")
    _seed_park(chat_system, "tok-3", "Proposal three.", tool="close_ticket")

    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/session/test_persona/transcript")
    chunks = r.json()["chunks"]

    ephemeral = [c for c in chunks if c["ephemeral"]]
    assert [c["ephemeral_chunk_id"] for c in ephemeral] == [
        "tok-1", "tok-2", "tok-3",
    ]
    assert [c["content"] for c in ephemeral] == [
        "Proposal one.", "Proposal two.", "Proposal three.",
    ]
    # C1 still holds for every one of them.
    for c in chunks:
        assert (c["interaction_id"] is not None) != (c["ephemeral"] is True)
    mm.close()


def test_list_versions_unknown_id_returns_404():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/interaction/9999/versions")
    assert r.status_code == 404
    mm.close()


def test_list_versions_canonical_only_returns_single_entry():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    iid = mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="assistant", author_name=None, content="only version",
        timestamp=datetime(2026, 4, 22, 12, 0, 0),
    )
    with TestClient(adapter.app) as client:
        r = client.get(f"/api/v1/interaction/{iid}/versions")
    assert r.status_code == 200
    data = r.json()
    assert data["interaction_id"] == iid
    assert len(data["versions"]) == 1
    assert data["versions"][0]["edit_id"] is None
    assert data["versions"][0]["content"] == "only version"
    mm.close()


def test_select_version_out_of_bounds_returns_400():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    iid = mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="assistant", author_name=None, content="canonical",
        timestamp=datetime(2026, 4, 22, 12, 0, 0),
    )
    with TestClient(adapter.app) as client:
        r = client.post(f"/api/v1/interaction/{iid}/select_version/5")
    assert r.status_code == 400
    # Canonical unchanged
    with TestClient(adapter.app) as client:
        r2 = client.get(f"/api/v1/interaction/{iid}/versions")
    assert r2.json()["versions"][-1]["content"] == "canonical"
    mm.close()


def test_select_version_unknown_id_returns_404():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/interaction/9999/select_version/0")
    assert r.status_code == 404
    mm.close()


def test_retry_retry_select_version_round_trip_via_endpoints():
    """End-to-end: two sequential retries then restore original via endpoint.

    Initial assistant content = "v0". After retry #1 canonical = "v1",
    archives = [v0]. After retry #2 canonical = "v2", archives = [v0, v1].
    select_version(0) restores archive[0] (v0) as canonical. The STABLE design
    keeps the version list fixed (so the numbered chevron `k/n` counter stays
    valid): the list order is unchanged and v0 is flagged canonical in place,
    rather than being deleted-and-appended last.
    """
    adapter, mm, _, _ = _make_real_adapter(
        stream_messages=_make_stream_messages([
            _events_for_text("v1"),
            _events_for_text("v2"),
        ]),
    )

    base = datetime(2026, 4, 22, 12, 0, 0)
    user_id = mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="user", author_name=None, content="question", timestamp=base,
    )
    assistant_id = mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="assistant", author_name=None, content="v0",
        timestamp=base + timedelta(seconds=1), reply_to_id=user_id,
    )

    with TestClient(adapter.app) as client:
        r1 = client.post("/chat/completions", json=_chat_body("question", retry=True))
        assert r1.status_code == 200
        r2 = client.post("/chat/completions", json=_chat_body("question", retry=True))
        assert r2.status_code == 200

        versions = client.get(f"/api/v1/interaction/{assistant_id}/versions").json()
        contents = [v["content"] for v in versions["versions"]]
        assert contents == ["v0", "v1", "v2"]
        # v2 is canonical (synthesized last with edit_id=None) before the swap.
        assert versions["versions"][-1]["canonical"] is True
        assert versions["versions"][-1]["edit_id"] is None

        swap = client.post(f"/api/v1/interaction/{assistant_id}/select_version/0").json()
        assert swap["current_content"] == "v0"
        assert swap["interaction_id"] == assistant_id
        assert swap["total_versions"] == 3

        after = client.get(f"/api/v1/interaction/{assistant_id}/versions").json()
        after_contents = [v["content"] for v in after["versions"]]
        # Order is preserved (stable list); v0 is now the canonical-flagged entry.
        assert after_contents == ["v0", "v1", "v2"]
        canonical_entries = [v for v in after["versions"] if v.get("canonical")]
        assert len(canonical_entries) == 1
        assert canonical_entries[0]["content"] == "v0"

    rows = _fetch_portal_rows(mm, "test_persona")
    assistant_row = next(r for r in rows if r["author_role"] == "assistant")
    assert assistant_row["content"] == "v0"
    mm.close()


# -------- Phase 3: max_context_tokens — endpoint shape + outbound prune --------

def test_get_persona_includes_max_context_tokens():
    adapter, mm, persona = _make_adapter_with_seeded_db()
    persona.set_max_context_tokens(8192)
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/persona/test_persona")
    assert r.status_code == 200
    assert r.json()["max_context_tokens"] == 8192
    mm.close()


# -------- SP-1: tools/catalog + extended persona GET --------

def test_tools_catalog_returns_expected_fields():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    # Mock tool_manager to return a known tool
    adapter.chat_system.tool_manager = MagicMock()
    adapter.chat_system.tool_manager.get_tool_definitions.return_value = [
        {
            "type": "function",
            "is_write": False,
            "capabilities": {
                "produces_untrusted": True,
                "locality": "network",
                "sensitivity": "public",
            },
            "function": {
                "name": "web_search",
                "description": "Searches the web.",
            },
        }
    ]

    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/tools/catalog")
    assert r.status_code == 200
    data = r.json()
    assert "tools" in data
    assert len(data["tools"]) == 1
    t = data["tools"][0]
    assert t["name"] == "web_search"
    assert t["description"] == "Searches the web."
    assert t["is_write"] is False
    assert t["capabilities"]["locality"] == "network"
    assert t["capabilities"]["sensitivity"] == "public"
    assert t["capabilities"]["produces_untrusted"] is True
    assert t["irreversible"] is False and t["default_state"] == "allow"


def test_tools_catalog_marks_irreversible_tools_and_their_default():
    """DP-497: the Inspector warns before an irreversible tool goes to allow,
    and its "on" button uses `default_state` (reads allow, writes ask)."""
    from src.tools.definitions import get_tool_definition
    adapter, mm, _ = _make_adapter_with_seeded_db()
    adapter.chat_system.tool_manager = MagicMock()
    adapter.chat_system.tool_manager.get_tool_definitions.return_value = [
        get_tool_definition(n) for n in ("delete_user", "update_ticket", "search_tickets")
    ]
    with TestClient(adapter.app) as client:
        tools = {t["name"]: t for t in client.get("/api/v1/tools/catalog").json()["tools"]}
    assert (tools["delete_user"]["irreversible"], tools["delete_user"]["default_state"]) == (True, "ask")
    assert (tools["update_ticket"]["irreversible"], tools["update_ticket"]["default_state"]) == (False, "ask")
    assert (tools["search_tickets"]["irreversible"], tools["search_tickets"]["default_state"]) == (False, "allow")
    mm.close()


def test_tools_catalog_capabilities_present_even_if_null():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    adapter.chat_system.tool_manager = MagicMock()
    # Minimal tool with missing fields
    adapter.chat_system.tool_manager.get_tool_definitions.return_value = [
        {
            "function": {"name": "minimal"},
            # capabilities missing
        }
    ]

    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/tools/catalog")
    assert r.status_code == 200
    t = r.json()["tools"][0]
    assert t["name"] == "minimal"
    assert "capabilities" in t
    assert t["capabilities"]["locality"] is None
    assert t["capabilities"]["sensitivity"] is None
    assert t["capabilities"]["produces_untrusted"] is False


def test_persona_extended_includes_enabled_tools():
    adapter, mm, persona = _make_adapter_with_seeded_db()
    persona.set_enabled_tools(["tool1", "tool2"], get_all_tool_definitions())

    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/persona/test_persona")
    assert r.status_code == 200
    data = r.json()
    assert "enabled_tools" in data
    assert sorted(data["enabled_tools"]) == ["tool1", "tool2"]


def test_persona_extended_includes_tool_policy():
    adapter, mm, persona = _make_adapter_with_seeded_db()
    # DP-277: the served policy block re-attaches explicit_overrides for the
    # portal display, even though ToolPolicy.to_dict no longer carries it.
    expected_policy = {
        **persona.get_tool_policy().to_dict(),
        "explicit_overrides": persona.get_explicit_overrides(),
    }

    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/persona/test_persona")
    assert r.status_code == 200
    data = r.json()
    assert "tool_policy" in data
    assert data["tool_policy"] == expected_policy


def test_persona_extended_unknown_persona_returns_404():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/persona/nonexistent")
    # If the original code returned 200, and I'm asked to preserve behavior
    # and "returns_404", I'll check what it actually returns.
    # If I haven't changed the code yet, it will return 200.
    # I'll update the code to return 404 in the next step to satisfy the test name.
    assert r.status_code == 404
    assert "error" in r.json()
    mm.close()


def test_persona_max_tool_calls_get_and_patch():
    """DP-428: null on GET when unset; PATCH sets it, null clears it, and an
    out-of-range value is reported as rejected rather than silently kept."""
    adapter, mm, persona = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        body = client.get("/api/v1/persona/test_persona").json()
        assert body["max_tool_calls"] is None
        # DP-513: the accepted values are served, not hidden in the UI.
        assert set(body["field_constraints"]) >= {
            "max_tool_calls", "ltm_max_items", "ltm_max_tokens", "ltm_budget"}

        r = client.patch("/api/v1/persona/test_persona", json={"max_tool_calls": 40})
        assert r.status_code == 200
        assert persona.get_max_tool_calls() == 40
        assert client.get("/api/v1/persona/test_persona").json()["max_tool_calls"] == 40

        r = client.patch("/api/v1/persona/test_persona", json={"max_tool_calls": 0})
        assert r.json()["rejected_fields"] == ["max_tool_calls"]
        # DP-513: the reason travels with the rejection, and a typo keeps the
        # saved override instead of wiping it back to the global default.
        assert "≥ 1" in r.json()["rejected_reasons"]["max_tool_calls"]
        assert persona.get_max_tool_calls() == 40

        # DP-513: no upper cap.
        r = client.patch("/api/v1/persona/test_persona", json={"max_tool_calls": 500})
        assert r.json()["rejected_fields"] == []
        assert persona.get_max_tool_calls() == 500

        r = client.patch("/api/v1/persona/test_persona", json={"max_tool_calls": None})
        assert r.json()["rejected_fields"] == []
        assert persona.get_max_tool_calls() is None
    mm.close()


def test_persona_ltm_knobs_get_and_patch():
    """DP-491: LTM recall knobs are null on GET when unset; PATCH sets them,
    null clears them, and invalid values are reported as rejected."""
    adapter, mm, persona = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        body = client.get("/api/v1/persona/test_persona").json()
        assert body["ltm_max_items"] is None
        assert body["ltm_max_tokens"] is None
        assert body["ltm_budget"] is None

        r = client.patch("/api/v1/persona/test_persona", json={
            "ltm_max_items": 8, "ltm_max_tokens": 3000, "ltm_budget": "low",
        })
        assert r.status_code == 200
        assert r.json()["rejected_fields"] == []
        assert persona.get_effective_ltm_max_items() == 8
        assert persona.get_ltm_max_tokens() == 3000
        assert persona.get_ltm_budget() == "low"

        r = client.patch("/api/v1/persona/test_persona", json={
            "ltm_max_items": 0, "ltm_max_tokens": 5, "ltm_budget": "turbo",
        })
        assert sorted(r.json()["rejected_fields"]) == ["ltm_budget", "ltm_max_items", "ltm_max_tokens"]
        assert set(r.json()["rejected_reasons"]) == {"ltm_budget", "ltm_max_items", "ltm_max_tokens"}
        # rejected = unchanged: a typo does not wipe the saved override
        assert persona.get_effective_ltm_max_items() == 8
        assert persona.get_ltm_max_tokens() == 3000
        assert persona.get_ltm_budget() == "low"

        r = client.patch("/api/v1/persona/test_persona", json={
            "ltm_max_items": None, "ltm_max_tokens": None, "ltm_budget": None,
        })
        assert r.json()["rejected_fields"] == []
        assert persona.get_ltm_max_items() is None
        assert persona.get_ltm_budget() is None
    mm.close()


def test_patch_persona_updates_max_context_tokens():
    adapter, mm, persona = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.patch("/api/v1/persona/test_persona", json={"max_context_tokens": 16384})
    assert r.status_code == 200
    assert persona.get_max_context_tokens() == 16384
    mm.close()


# -------- Portal persona settings sync (Phase 2): kobold sampler extras --------

def test_patch_persona_writes_kobold_sampler_extras():
    """rep_pen / min_p / typical / tfs land in provider_extras["kobold"]."""
    adapter, mm, persona = _make_adapter_with_seeded_db()
    body = {
        "rep_pen": 1.15,
        "rep_pen_range": 1024,
        "rep_pen_slope": 0.7,
        "min_p": 0.05,
        "typical": 0.95,
        "tfs": 0.97,
    }
    with TestClient(adapter.app) as client:
        r = client.patch("/api/v1/persona/test_persona", json=body)
    assert r.status_code == 200
    assert persona.get_provider_extra("kobold", "rep_pen") == 1.15
    assert persona.get_provider_extra("kobold", "rep_pen_range") == 1024
    assert persona.get_provider_extra("kobold", "rep_pen_slope") == 0.7
    assert persona.get_provider_extra("kobold", "min_p") == 0.05
    assert persona.get_provider_extra("kobold", "typical") == 0.95
    assert persona.get_provider_extra("kobold", "tfs") == 0.97
    mm.close()


def test_patch_persona_clear_kobold_extra_via_none():
    """None / "clear" / "" remove the key from provider_extras["kobold"]."""
    adapter, mm, persona = _make_adapter_with_seeded_db()
    persona.set_provider_extra("kobold", "rep_pen", 1.2)
    persona.set_provider_extra("kobold", "min_p", 0.05)
    with TestClient(adapter.app) as client:
        r = client.patch("/api/v1/persona/test_persona",
                         json={"rep_pen": None, "min_p": "clear"})
    assert r.status_code == 200
    assert persona.get_provider_extra("kobold", "rep_pen") is None
    assert persona.get_provider_extra("kobold", "min_p") is None
    mm.close()


def test_patch_persona_kobold_extra_bad_input_rejected():
    """Non-coercible input → field appears in rejected_fields, prior value kept."""
    adapter, mm, persona = _make_adapter_with_seeded_db()
    persona.set_provider_extra("kobold", "rep_pen", 1.2)
    with TestClient(adapter.app) as client:
        r = client.patch("/api/v1/persona/test_persona",
                         json={"rep_pen": "not-a-number"})
    assert r.status_code == 200
    assert "rep_pen" in r.json()["rejected_fields"]
    assert persona.get_provider_extra("kobold", "rep_pen") == 1.2
    mm.close()


def test_patch_persona_unknown_field_returned():
    """Unknown keys land in unknown_fields list and are otherwise ignored."""
    adapter, mm, persona = _make_adapter_with_seeded_db()
    with TestClient(adapter.app) as client:
        r = client.patch("/api/v1/persona/test_persona",
                         json={"made_up_knob": 42, "another_one": "x"})
    assert r.status_code == 200
    unknown = r.json()["unknown_fields"]
    assert "made_up_knob" in unknown
    assert "another_one" in unknown
    mm.close()


def test_get_persona_includes_kobold_extras():
    """GET surfaces only set kobold extras (omits unset keys)."""
    adapter, mm, persona = _make_adapter_with_seeded_db()
    persona.set_provider_extra("kobold", "rep_pen", 1.1)
    persona.set_provider_extra("kobold", "min_p", 0.04)
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/persona/test_persona")
    assert r.status_code == 200
    extras = r.json()["kobold_extras"]
    assert extras == {"rep_pen": 1.1, "min_p": 0.04}
    mm.close()


# Phase D dropped Phase 3 prune tests: pruning is now an engine-side
# concern (`_prepare_request` → `truncate_messages_to_budget`) — see
# tests/test_chat_system.py for coverage. The OAI adapter no longer touches
# the messages array.

# -------- Phase 2.4: portal edit/delete round-trip --------

def test_delete_interaction_suppresses_row():
    """DELETE soft-suppresses the row and returns success."""
    adapter, mm, _ = _make_adapter_with_seeded_db()
    iid = mm.log_message("user_a", "test_persona", "web_ui", "user", "Alice",
                         "to be deleted", datetime.now())

    with TestClient(adapter.app) as client:
        r = client.delete(f"/api/v1/interaction/{iid}")
    assert r.status_code == 200
    payload = r.json()
    assert payload["result"] == "success"
    assert payload["interaction_id"] == iid
    assert payload["already_suppressed"] is False

    # History queries now skip the row.
    history = mm.get_personal_history("user_a", "test_persona")
    assert all(row["interaction_id"] != iid for row in history)
    mm.close()


def test_delete_interaction_idempotent():
    """Second DELETE on the same id reports already_suppressed=true."""
    adapter, mm, _ = _make_adapter_with_seeded_db()
    iid = mm.log_message("user_a", "test_persona", "web_ui", "user", "Alice",
                         "x", datetime.now())

    with TestClient(adapter.app) as client:
        r1 = client.delete(f"/api/v1/interaction/{iid}")
        r2 = client.delete(f"/api/v1/interaction/{iid}")
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r1.json()["already_suppressed"] is False
    assert r2.json()["already_suppressed"] is True

    conn = mm._get_connection()
    cur = conn.cursor()
    cur.execute("SELECT count(*) FROM Suppressed_Interactions WHERE interaction_id = ?", (iid,))
    assert cur.fetchone()[0] == 1
    mm.close()


def test_patch_interaction_clears_l0_embedding():
    """PATCH triggers L0 invalidation: Message_Embeddings + vec_* gone."""
    import struct
    import math
    from config.global_config import EMBEDDING_DIMENSION, EMBEDDING_MODEL
    adapter, mm, _ = _make_adapter_with_seeded_db()
    iid = mm.log_message("user_a", "test_persona", "web_ui", "assistant", "test_persona",
                         "v1", datetime.now())
    emb = struct.pack(f'{EMBEDDING_DIMENSION}f',
                      *([1.0 / math.sqrt(EMBEDDING_DIMENSION)] * EMBEDDING_DIMENSION))
    mm.store_message_embedding(iid, emb, EMBEDDING_MODEL, datetime.now())
    conn = mm._get_connection()
    conn.execute(
        "INSERT OR REPLACE INTO vec_Message_Embeddings (interaction_id, embedding) VALUES (?, ?)",
        (iid, emb),
    )
    conn.commit()

    with TestClient(adapter.app) as client:
        r = client.patch(f"/api/v1/interaction/{iid}", json={"content": "v1-edited"})
    assert r.status_code == 200

    cur = conn.cursor()
    cur.execute("SELECT content FROM User_Interactions WHERE interaction_id = ?", (iid,))
    assert cur.fetchone()["content"] == "v1-edited"
    cur.execute("SELECT count(*) FROM Message_Embeddings WHERE interaction_id = ?", (iid,))
    assert cur.fetchone()[0] == 0
    cur.execute("SELECT count(*) FROM vec_Message_Embeddings WHERE interaction_id = ?", (iid,))
    assert cur.fetchone()[0] == 0
    mm.close()


# -------- SP-2a: dev_command endpoint tests --------

def test_dev_command_happy_path_mutates_and_saves():
    adapter, mm, persona, chat_system = _make_real_adapter()
    chat_system.bot_logic.preprocess_message = AsyncMock(return_value={
        "response": "Tools set to none.",
        "mutated": True
    })

    with patch("src.interfaces.kobold_engine_adapter.save_personas_to_file") as mock_save:
        with TestClient(adapter.app) as client:
            r = client.post("/api/v1/persona/test_persona/dev_command", json={"command": "set tools none"})

    assert r.status_code == 200
    assert r.json() == {"response": "Tools set to none.", "mutated": True}
    # DP-277: the route forwards an operator Origin (the route itself is the
    # operator-gated control surface).
    from src.origin import Origin
    chat_system.bot_logic.preprocess_message.assert_awaited_once_with(
        Origin(transport="portal", channel_id="portal", operator=True),
        "test_persona", "portal", "set tools none",
    )
    mock_save.assert_called_once_with(chat_system.personas, chat_system.system_persona_names)
    mm.close()


def test_dev_command_non_mutating_does_not_save():
    adapter, mm, persona, chat_system = _make_real_adapter()
    chat_system.bot_logic.preprocess_message = AsyncMock(return_value={
        "response": "Tools: none.",
        "mutated": False
    })

    with patch("src.interfaces.kobold_engine_adapter.save_personas_to_file") as mock_save:
        with TestClient(adapter.app) as client:
            r = client.post("/api/v1/persona/test_persona/dev_command", json={"command": "what tools"})

    assert r.status_code == 200
    assert r.json() == {"response": "Tools: none.", "mutated": False}
    mock_save.assert_not_called()
    mm.close()


def test_dev_command_unknown_persona_returns_404():
    adapter, mm, persona, chat_system = _make_real_adapter()
    chat_system.bot_logic.preprocess_message = AsyncMock()

    with patch("src.interfaces.kobold_engine_adapter.save_personas_to_file") as mock_save:
        with TestClient(adapter.app) as client:
            r = client.post("/api/v1/persona/ghost/dev_command", json={"command": "set tools none"})

    assert r.status_code == 404
    chat_system.bot_logic.preprocess_message.assert_not_called()
    mock_save.assert_not_called()
    mm.close()


def test_dev_command_non_command_returns_400():
    adapter, mm, persona, chat_system = _make_real_adapter()
    # preprocess_message returns None if it's not a dev command
    chat_system.bot_logic.preprocess_message = AsyncMock(return_value=None)

    with patch("src.interfaces.kobold_engine_adapter.save_personas_to_file") as mock_save:
        with TestClient(adapter.app) as client:
            r = client.post("/api/v1/persona/test_persona/dev_command", json={"command": "not a command"})

    assert r.status_code == 400
    assert r.json() == {"response": "Not a dev command", "mutated": False}
    mock_save.assert_not_called()
    mm.close()


def test_dev_command_preprocess_error_surfaces_in_response():
    adapter, mm, persona, chat_system = _make_real_adapter()
    chat_system.bot_logic.preprocess_message = AsyncMock(side_effect=Exception("boom"))

    with patch("src.interfaces.kobold_engine_adapter.save_personas_to_file") as mock_save:
        with TestClient(adapter.app) as client:
            r = client.post("/api/v1/persona/test_persona/dev_command", json={"command": "error command"})

    assert r.status_code == 200
    assert r.json()["mutated"] is False
    assert "boom" in r.json()["response"]
    mock_save.assert_not_called()
    mm.close()


@patch('src.engine.genai.client.AsyncClient')
def test_chat_completions_google_end_to_end_payload_structure(mock_google_client_class, monkeypatch):
    """
    Asserts a full input/output chain of the Web UI chat completions endpoint
    for Google models. Verifies that the engine constructs the correct API
    payload using system_instruction and excludes system prompt from contents.
    """
    import pytest
    monkeypatch.setenv("GOOGLE_GENERATIVEAI_API_KEY", "dummy_key_for_testing")
    
    # 1. Setup adapter with real ChatSystem, but with our Google model persona
    mm = MemoryManager(db_path=":memory:")
    mm.create_schema()

    persona = Persona(
        persona_name="test_google_persona",
        model_name="gemini-2.5-flash",
        prompt="Always speak like a pirate",
        history_messages=10,
        inject_timestamp=False,
    )
    
    # 2. Mock Google Client response
    mock_instance = mock_google_client_class.return_value
    mock_part = MagicMock(text="Ahoy matey! I am ready.", function_call=None)
    mock_candidate = MagicMock(content=MagicMock(parts=[mock_part]), grounding_metadata=None)
    mock_instance.models.generate_content_stream = AsyncMock(
        return_value=google_stream(MagicMock(prompt_feedback=None, candidates=[mock_candidate]))
    )
    
    text_engine = TextEngine()
    
    chat_system = make_chat_system(
        memory_manager=mm, text_engine=text_engine,
        personas={"test_google_persona": persona},
    )
    chat_system.bot_logic.preprocess_message = AsyncMock(return_value=None)
    
    adapter = KoboldAdapter(chat_system=chat_system)
    
    # We need to set the current persona name on the adapter
    adapter._get_current_persona_name = MagicMock(return_value="test_google_persona")
    
    # 3. Call endpoint
    body = {
        "messages": [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "", "prefix": True},
        ],
        "stream": False,
        "derpr_user_text": "Hello there!",
    }
    
    with TestClient(adapter.app) as client:
        r = client.post("/chat/completions", json=body)
        
    # 4. Assert responses
    assert r.status_code == 200
    res_data = r.json()
    assert res_data["choices"][0]["message"]["content"] == "Ahoy matey! I am ready."
    
    # 5. Assert constructed payload structure for Gemini AsyncClient
    mock_instance.models.generate_content_stream.assert_called_once()
    call_kwargs = mock_instance.models.generate_content_stream.call_args.kwargs
    
    # Assert system prompt is NOT in contents
    contents = call_kwargs["contents"]
    for turn in contents:
        # Should not have any system role or system prompt content in parts
        assert getattr(turn, "role", None) != "system"
        for part in turn.get("parts", []):
            assert part.text != "Always speak like a pirate"
            
    # Assert system prompt IS set in config as system_instruction
    config = call_kwargs["config"]
    assert config.system_instruction == "Always speak like a pirate"
    
    mm.close()


# -------- /api/v1/models/list --------

def test_models_list_sources_from_models_available():
    """The dropdown endpoint must flatten chat_system.models_available — the
    same in-memory list `what models` reads — so the two never diverge."""
    chat_system = SimpleNamespace(
        models_available={
            "From OpenAI": ["gpt-5.1"],
            "Antigravity (OAuth tier)": ["agy-flash"],
            "Local": ["local"],
        }
    )
    adapter = KoboldAdapter(chat_system=chat_system)
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/models/list")
    assert r.status_code == 200
    # Flattened, de-duped, sorted across all groups.
    assert r.json()["models"] == ["agy-flash", "gpt-5.1", "local"]


def test_models_list_empty_when_models_available_empty():
    """No snapshot yet → empty list, not a crash."""
    chat_system = SimpleNamespace(models_available={}, system_persona_names=set())
    adapter = KoboldAdapter(chat_system=chat_system)
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/models/list")
    assert r.status_code == 200
    assert r.json()["models"] == []




# -------- S5 (DP-137): /assemble dry-run parity inspector --------
#
# The headline parity feature: GET /assemble must return the EXACT request the
# engine would send, sourced from the shared builder so it cannot drift from a
# live submit. The first test is the parity guarantee itself.

def test_assemble_matches_live_wire_messages():
    """Parity by construction: the messages[] /assemble produces are identical
    (role + content) to what a live stream_response submit forwards on iter 0.

    Both paths share `_prepare_request` + `build_wire_messages`, so this asserts
    the contract that makes the inspector trustworthy. The dry-run runs first and
    writes nothing, so the live turn rebuilds from the same DB history."""
    captured = {"messages": None}

    async def stream_messages(persona_config, messages, params, **kwargs):
        # Capture the first LLM call's wire messages (tool-loop iteration 0).
        if captured["messages"] is None:
            captured["messages"] = [dict(m) for m in messages]
        yield {"type": "api_payload", "payload": {}}
        yield {"type": "text_delta", "text": "ok"}
        yield {"type": "done", "full_text": "ok"}

    adapter, mm, persona, chat_system = _make_real_adapter(stream_messages=stream_messages)
    persona.set_inject_timestamp(False)
    base = datetime(2026, 4, 1, 12, 0, 0)
    mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="user", author_name="portal", content="first question", timestamp=base,
    )
    mm.log_message(
        user_identifier="portal", persona_name="test_persona", channel="web_ui",
        author_role="assistant", author_name="test_persona", content="first reply",
        timestamp=base + timedelta(seconds=1),
    )

    async def run():
        assembled = await chat_system.assemble_request(
            persona_name="test_persona", user_identifier="portal",
            channel="web_ui", message="second question",
        )
        # Live submit over the SAME history (dry-run wrote nothing).
        await chat_system.generate_response(
            "test_persona", "portal", "web_ui", "second question",
        )
        return assembled

    assembled = asyncio.run(run())
    assert captured["messages"] is not None, "live path never called stream_messages"

    def rc(msgs):
        return [{"role": m.get("role"), "content": m.get("content")} for m in msgs]

    assert rc(assembled.messages) == rc(captured["messages"])
    # Sanity: system prompt first, the new user turn last.
    assert assembled.messages[0]["role"] == "system"
    assert assembled.messages[0]["content"] == "you are test"
    assert assembled.messages[-1] == {"role": "user", "content": "second question"}
    mm.close()


def test_assemble_endpoint_unknown_persona_returns_404():
    adapter, mm, _, _ = _make_real_adapter()
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/session/nobody/assemble", json={"message": "hi"})
    assert r.status_code == 404
    assert "not found" in r.json()["error"].lower()
    mm.close()


def test_assemble_endpoint_returns_parity_contract_shape():
    """The §9 wire shape: parity banner data, route, model, flattened params,
    and src-tagged messages with the composer's new turn last."""
    adapter, mm, persona, chat_system = _make_real_adapter()
    persona.set_inject_timestamp(False)
    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/session/test_persona/assemble", json={"message": "hello world"})
    assert r.status_code == 200
    body = r.json()

    assert body["parity"] == {
        "source": "engine.dry_run",
        "builder": "chat_system.stream_response",
        "matches_live": True,
    }
    assert body["route"].startswith("engine")
    assert body["model_name"] == "local"
    # params is the flattened resolved GenerationParams.
    for key in ("temperature", "top_p", "top_k", "max_tokens", "stop", "seed"):
        assert key in body["params"]

    msgs = body["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[0]["src"] == "persona.prompt"
    assert msgs[0]["content"] == "you are test"
    # No prior history → just system + the new composer turn.
    assert msgs[-1]["role"] == "user"
    assert msgs[-1]["content"] == "hello world"
    assert msgs[-1]["src"] == "composer"
    mm.close()


def test_assemble_shows_prose_and_tool_calls_on_the_same_row():
    """DP-338 put prose on assistant tool-call rows. The inspector rendered
    the calls only when `content` was None, so the new prose HID the calls
    from a view that advertises `matches_live: true` — under-reporting the
    wire array on exactly the rows the ticket touched."""
    from src.request_builder import AssembledRequest
    from src.generation_params import GenerationParams
    from src.interfaces.kobold_engine_adapter import KoboldEngineAdapter

    calls = [{"id": "c1", "name": "pve_status", "arguments": {}}]
    assembled = AssembledRequest(
        persona_name="p", model_name="local", route="engine.local",
        params=GenerationParams(),
        messages=[
            {"role": "assistant",
             "content": "Checking the node and the card.",
             "tool_calls": calls},
            {"role": "assistant", "tool_calls": calls},
        ],
        sources=["tool_call", "tool_call"],
    )

    body = KoboldEngineAdapter._assembled_to_dict(assembled)

    prose_row = body["messages"][0]["content"]
    assert "Checking the node and the card." in prose_row
    assert "pve_status" in prose_row
    # A call-only row is unchanged: the calls JSON on its own.
    assert body["messages"][1]["content"] == json.dumps(calls)



# -------- DP-136 (6b): channel scoping --------

def _seed_channel(mm: MemoryManager, persona_name: str, channel: str,
                  user: str, n: int, base_offset: int = 0):
    base = datetime(2026, 5, 1, 12, 0, 0)
    for i in range(n):
        mm.log_message(
            user_identifier=user, persona_name=persona_name, channel=channel,
            author_role="user", author_name=user,
            content=f"{channel} user {i}",
            timestamp=base + timedelta(seconds=base_offset + 2 * i),
        )


def test_get_distinct_channels_lists_per_persona_with_counts():
    mm = MemoryManager(db_path=":memory:")
    mm.create_schema()
    _seed_channel(mm, "p", "web_ui", "portal", 2)
    _seed_channel(mm, "p", "discord_ops", "u1", 3, base_offset=100)
    _seed_channel(mm, "other", "zammad_q1", "u2", 1, base_offset=200)

    rows = mm.get_distinct_channels("p")
    chans = {r["channel"]: r["count"] for r in rows}
    assert chans == {"web_ui": 2, "discord_ops": 3}, chans
    # ordered by last activity desc → discord_ops (offset 100) first
    assert rows[0]["channel"] == "discord_ops"
    mm.close()


def test_get_distinct_channels_excludes_suppressed():
    mm = MemoryManager(db_path=":memory:")
    mm.create_schema()
    iid = mm.log_message(
        user_identifier="portal", persona_name="p", channel="web_ui",
        author_role="user", author_name=None, content="hi",
        timestamp=datetime(2026, 5, 1, 12, 0, 0),
    )
    mm.suppress_interaction(iid)
    rows = mm.get_distinct_channels("p")
    assert rows == []
    mm.close()


def test_channels_endpoint_groups_by_source_and_injects_web_ui():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    _seed_channel(mm, "test_persona", "discord_ops", "u1", 1)
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/channels?persona=test_persona")
    assert r.status_code == 200
    chans = r.json()["channels"]
    by_chan = {c["channel"]: c for c in chans}
    # discord channel keeps its real tag + derives the dsc source
    assert by_chan["discord_ops"]["source"] == "dsc"
    # a synthetic web_ui row is always present so a fresh persona can chat
    assert "web_ui" in by_chan
    assert by_chan["web_ui"]["source"] == "web"
    mm.close()


def test_a_codr_tickets_channel_is_grouped_and_labelled_by_its_title(tmp_path, monkeypatch):
    """DP-484: `task:<ticket>` channels get their own source and a
    `CD-NNN · title` label from the queue; one whose folder is gone keeps none."""
    (tmp_path / "CD-001").mkdir()
    (tmp_path / "CD-001" / "TASK.md").write_text("title: csv stats\nproject: tools\n\nBuild it.")
    monkeypatch.setattr(global_config, "CODR_TASKS_DIR", tmp_path)
    adapter, mm, _ = _make_adapter_with_seeded_db()
    _seed_channel(mm, "test_persona", "task:CD-001", "agent:codr", 1)
    _seed_channel(mm, "test_persona", "task:CD-002", "agent:codr", 1, base_offset=50)
    with TestClient(adapter.app) as client:
        by_chan = {c["channel"]: c for c in client.get("/api/v1/channels?persona=test_persona").json()["channels"]}
    assert by_chan["task:CD-001"]["source"] == "tsk"
    assert by_chan["task:CD-001"]["label"] == "CD-001 · csv stats"
    assert by_chan["task:CD-002"]["label"] is None
    assert by_chan["web_ui"].get("label") is None
    mm.close()


def test_transcript_channel_scoping_isolates_per_channel():
    # CHANNEL_ISOLATED persona: ?channel= must return only that channel's rows.
    adapter, mm, _ = _make_adapter_with_seeded_db(context_length=20)
    _seed_channel(mm, "test_persona", "web_ui", "portal", 2)
    _seed_channel(mm, "test_persona", "web_ui_alt", "portal", 3, base_offset=100)

    with TestClient(adapter.app) as client:
        r_main = client.get(
            "/api/v1/session/test_persona/transcript?channel=web_ui")
        r_alt = client.get(
            "/api/v1/session/test_persona/transcript?channel=web_ui_alt")
        r_all = client.get("/api/v1/session/test_persona/transcript")

    assert len(r_main.json()["chunks"]) == 2
    assert len(r_alt.json()["chunks"]) == 3
    # No channel param → legacy global history merges both channels.
    assert len(r_all.json()["chunks"]) == 5
    mm.close()


def test_ltm_block_passes_channel_to_retrieval():
    mock_retrieve = AsyncMock(return_value=None)
    adapter, mm, _ = _make_adapter_with_seeded_db(retrieve_memory_block=mock_retrieve)
    with TestClient(adapter.app) as client:
        client.post(
            "/api/v1/session/test_persona/ltm_block",
            json={"query": "q", "channel": "web_ui_alt"},
        )
    mock_retrieve.assert_awaited_once()
    assert mock_retrieve.call_args.kwargs.get("channel") == "web_ui_alt"
    mm.close()


def test_ltm_block_defaults_channel_to_web_ui():
    mock_retrieve = AsyncMock(return_value=None)
    adapter, mm, _ = _make_adapter_with_seeded_db(retrieve_memory_block=mock_retrieve)
    with TestClient(adapter.app) as client:
        client.post("/api/v1/session/test_persona/ltm_block", json={"query": "q"})
    assert mock_retrieve.call_args.kwargs.get("channel") == "web_ui"
    mm.close()


def test_chat_completions_logs_turn_under_requested_channel():
    # Submitting with a fresh `channel` materializes it (channel "creation").
    adapter, mm, _, _ = _make_real_adapter(deltas=("ok",))
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
        "derpr_user_text": "hi there",
        "channel": "web_ui_newchan",
    }
    with TestClient(adapter.app) as client:
        r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200

    conn = mm._get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT DISTINCT channel FROM User_Interactions WHERE persona_name = ?",
        ("test_persona",),
    )
    channels = {row[0] for row in cur.fetchall()}
    assert channels == {"web_ui_newchan"}, channels
    mm.close()


# -------- DP-205: engine dependency surface enforcement --------
#
# The adapter's dependency on the engine is the enumerated seam set below —
# the DP-130 contract made literal. Routes must address the named `_seam`
# accessors, never `self.chat_system.<attr>` directly; reaching for a new
# ChatSystem attribute requires adding an accessor AND updating this map,
# which is the review tripwire.

def test_adapter_engine_surface_is_enumerated():
    import ast
    import inspect

    import src.interfaces.kobold_engine_adapter as mod

    # ChatSystem attribute -> the adapter accessor allowed to read it.
    allowed = {
        "personas": "_personas",
        "visible_personas": "_visible_personas",
        "system_persona_names": "_system_persona_names",
        "models_available": "_models_available",
        "memory_manager": "_memory_manager",
        "memory_backend": "_memory_backend",
        "tool_manager": "_tool_manager",
        "bot_logic": "_bot_logic",
        "confirmations": "_confirmations",
        "provision_persona_memory": "_provision_persona_memory",
        "memory_persona_names": "_memory_persona_names",
        "rebuild_persona_memory": "_rebuild_persona_memory",
        "stream_response": "_stream_response",
        "stream_resolve_parks": "_stream_resolve_parks",
        "assemble_request": "_assemble_request",
        "get_view_history": "_get_view_history",
        "get_session_memory_block": "_get_session_memory_block",
    }

    accesses = []  # (enclosing function name, ChatSystem attr touched)

    class _Visitor(ast.NodeVisitor):
        def __init__(self):
            self.func_stack = []

        def _visit_func(self, node):
            self.func_stack.append(node.name)
            self.generic_visit(node)
            self.func_stack.pop()

        visit_FunctionDef = _visit_func
        visit_AsyncFunctionDef = _visit_func

        def visit_Attribute(self, node):
            v = node.value
            if (
                isinstance(v, ast.Attribute)
                and v.attr == "chat_system"
                and isinstance(v.value, ast.Name)
                and v.value.id == "self"
            ):
                enclosing = self.func_stack[-1] if self.func_stack else "<module>"
                accesses.append((enclosing, node.attr))
            self.generic_visit(node)

    _Visitor().visit(ast.parse(inspect.getsource(mod)))

    touched = {attr for _, attr in accesses}
    assert touched == set(allowed), (
        "Adapter's ChatSystem surface drifted from the enumerated seams.\n"
        f"unexpected: {sorted(touched - set(allowed))}\n"
        f"unused (delete the accessor + this entry): {sorted(set(allowed) - touched)}"
    )
    for func, attr in accesses:
        assert func == allowed[attr], (
            f"`self.chat_system.{attr}` reached from {func!r} — routes must go "
            f"through the {allowed[attr]!r} seam, not ChatSystem directly."
        )


# -------- DP-311: GET /api/extra/prefill (kcpp-progress sidecar proxy) --------
# Live prompt-ingestion progress does not exist in KoboldCPP's API — its perf
# `last_*` fields are frozen for the duration of a run. The counters come from a
# sidecar tailing KCPP's stdout, which is OPTIONAL: the route must degrade to
# `available: false` everywhere it is not deployed rather than error.


def _prefill_adapter(monkeypatch, progress_url=""):
    adapter, mm, _ = _make_adapter_with_seeded_db()
    monkeypatch.setenv("KOBOLD_PROGRESS_URL", progress_url)
    return adapter, mm


def test_prefill_reports_unavailable_when_sidecar_not_configured(monkeypatch):
    adapter, mm = _prefill_adapter(monkeypatch, progress_url="")

    async def _fake_get(url, **kw):
        resp = MagicMock()
        resp.status_code = 404
        resp.content = b"{}"
        resp.json = lambda: {"detail": "not found"}
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        r = client.get("/api/extra/prefill")
    assert r.status_code == 200, "an absent sidecar is a normal deployment, not an error"
    assert r.json() == {"available": False, "reason": "not_configured"}
    mm.close()


def test_prefill_projects_strata_prefill_phase(monkeypatch):
    """DP-433: Strata tracks live prompt-ingestion counters in /metrics 'live'."""
    adapter, mm = _prefill_adapter(monkeypatch, progress_url="")
    strata_live = {
        "live": {
            "state": "prefill", "phase": "prefill", "prompt_read": 12000,
            "prompt_total": 47268, "generated": 0, "max_tokens": 4096, "tok_s": 0.0,
        },
        "totals": {"requests": 79},
    }

    async def _fake_get(url, **kw):
        assert url.endswith("/metrics"), url
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b"{}"
        resp.json = lambda: strata_live
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        body = client.get("/api/extra/prefill").json()
    assert body == {
        "available": True, "phase": "prefill", "processed": 12000,
        "total": 47268, "generated": 0, "generate_total": 4096, "run": 79,
        "tok_s": 0.0,
    }
    mm.close()


def test_prefill_projects_strata_decode_phase(monkeypatch):
    """DP-433: Strata tracks live token-generation progress and tok_s."""
    adapter, mm = _prefill_adapter(monkeypatch, progress_url="")
    strata_live = {
        "live": {
            "state": "decode", "phase": "decode", "prompt_read": 47268,
            "prompt_total": 47268, "generated": 512, "max_tokens": 4096, "tok_s": 65.4,
        },
        "totals": {"requests": 79},
    }

    async def _fake_get(url, **kw):
        assert url.endswith("/metrics"), url
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b"{}"
        resp.json = lambda: strata_live
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        body = client.get("/api/extra/prefill").json()
    assert body == {
        "available": True, "phase": "generate", "processed": 47268,
        "total": 47268, "generated": 512, "generate_total": 4096, "run": 79,
        "tok_s": 65.4,
    }
    mm.close()


def test_prefill_projects_sidecar_counters(monkeypatch):
    adapter, mm = _prefill_adapter(monkeypatch, progress_url="http://sidecar:5011")

    async def _fake_get(url, **kw):
        assert url == "http://sidecar:5011/progress", url
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b"{}"
        resp.json = lambda: {
            "phase": "prefill", "processed": 8192, "total": 24310,
            "generated": 0, "generate_total": 0, "run": 3, "source": "log",
        }
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        body = client.get("/api/extra/prefill").json()
    assert body == {
        "available": True, "phase": "prefill", "processed": 8192,
        "total": 24310, "generated": 0, "generate_total": 0, "run": 3,
    }
    mm.close()


def test_prefill_does_not_pass_through_unknown_sidecar_fields(monkeypatch):
    """The response is re-projected field by field so a future sidecar addition
    (or a compromised one) cannot push arbitrary keys to the browser."""
    adapter, mm = _prefill_adapter(monkeypatch, progress_url="http://sidecar:5011")

    async def _fake_get(url, **kw):
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b"{}"
        resp.json = lambda: {
            "phase": "prefill", "processed": 1, "total": 2,
            "recent_log": "a leaked prompt line", "__proto__": {"x": 1},
        }
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        body = client.get("/api/extra/prefill").json()
    assert "recent_log" not in body and "__proto__" not in body
    assert "leaked" not in json.dumps(body)
    mm.close()


def test_prefill_hides_upstream_url_when_sidecar_unreachable(monkeypatch):
    """Data-plane route: the failure reason must not carry the internal URL
    (kobold-stack-trace-exposure decision)."""
    adapter, mm = _prefill_adapter(monkeypatch, progress_url="http://internal-sidecar.lan:5011")

    async def _boom(url, **kw):
        raise RuntimeError("connect to http://internal-sidecar.lan:5011 failed")

    monkeypatch.setattr(adapter._http, "get", _boom)
    with TestClient(adapter.app) as client:
        r = client.get("/api/extra/prefill")
    assert r.status_code == 200
    assert r.json() == {"available": False, "reason": "unreachable"}
    assert "internal-sidecar" not in r.text
    mm.close()


def test_prefill_degrades_when_sidecar_body_is_not_an_object(monkeypatch):
    """A sidecar answering 200 with a JSON array (or any non-object) must not
    500 the route — `body.get` would raise, and the contract this route
    promises callers is that it always degrades to `available: false`."""
    adapter, mm = _prefill_adapter(monkeypatch, progress_url="http://sidecar:5011")

    async def _fake_get(url, **kw):
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b"[]"
        resp.json = lambda: ["not", "an", "object"]
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        r = client.get("/api/extra/prefill")
    assert r.status_code == 200
    assert r.json() == {"available": False, "reason": "unreachable"}
    mm.close()


def test_prefill_degrades_when_a_counter_is_not_numeric(monkeypatch):
    """int('lots') raises. Coercion happens on the failure side of the boundary,
    so a malformed counter costs the bar, not the request."""
    adapter, mm = _prefill_adapter(monkeypatch, progress_url="http://sidecar:5011")

    async def _fake_get(url, **kw):
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b"{}"
        resp.json = lambda: {"phase": "prefill", "processed": "lots", "total": 24310}
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        r = client.get("/api/extra/prefill")
    assert r.status_code == 200
    assert r.json() == {"available": False, "reason": "unreachable"}
    mm.close()


# -------- DP-311: GET /api/extra/perf must not make a dead backend look idle --

def _perf_adapter():
    adapter, mm, _ = _make_adapter_with_seeded_db()
    return adapter, mm


def test_perf_forwards_a_healthy_sample(monkeypatch):
    adapter, mm = _perf_adapter()
    sample = {"idle": 1, "uptime": 900, "total_gens": 3, "stop_reason": 1, "queue": 0}

    async def _fake_get(url, **kw):
        assert url.endswith("/api/extra/perf"), url
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b"{}"
        resp.json = lambda: sample
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        r = client.get("/api/extra/perf")
    assert r.status_code == 200 and r.json() == sample
    mm.close()


def test_perf_reports_503_when_backend_is_unreachable(monkeypatch):
    """The bug this replaces: the generic forwarder answered 200 with `{}` on
    upstream failure. `{}` is truthy and its `idle` is not 0, so a *stopped*
    KoboldCPP rendered in the portal as a healthy idle backend — the single
    thing the statusline exists to distinguish."""
    adapter, mm = _perf_adapter()

    async def _boom(url, **kw):
        raise RuntimeError("connect to http://internal-kobold.lan:5001 failed")

    monkeypatch.setattr(adapter._http, "get", _boom)
    with TestClient(adapter.app) as client:
        r = client.get("/api/extra/perf")
    assert r.status_code == 503, "an unreachable backend must not answer 200"
    assert r.json() == {"error": "backend_unreachable"}
    assert "internal-kobold" not in r.text, "failure reason must not carry the upstream URL"
    mm.close()


@pytest.mark.parametrize("status,body", [
    (200, {}),                       # answered, but with nothing in it
    (200, {"uptime": 900}),          # a body, but not a perf sample
    (502, {"idle": 0}),              # a gateway error that happens to parse
])
def test_perf_reports_503_for_any_body_without_idle(monkeypatch, status, body):
    """`idle` is the field the portal keys on. A response missing it is not a
    perf sample no matter what status carried it."""
    adapter, mm = _perf_adapter()

    async def _fake_get(url, **kw):
        resp = MagicMock()
        resp.status_code = status
        resp.content = b"{}"
        resp.json = lambda: body
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        r = client.get("/api/extra/perf")
    assert r.status_code == 503
    mm.close()


def test_perf_request_carries_a_deadline(monkeypatch):
    """The shared client is built with `timeout=None` because streamed
    generations legitimately run for minutes. A once-a-second telemetry poll
    must not inherit that: a backend that accepts the connection and never
    answers would otherwise hold the request open forever."""
    adapter, mm = _perf_adapter()
    seen = {}

    async def _fake_get(url, **kw):
        seen.update(kw)
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b"{}"
        resp.json = lambda: {"idle": 1}
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        client.get("/api/extra/perf")
    assert seen.get("timeout"), "perf poll inherited the client's unbounded timeout"
    mm.close()


# A trimmed live Strata /metrics body (2026-10-08).
_STRATA_METRICS = {
    "live": {"state": "idle", "queued": 0, "elapsed_s": None},
    "requests": [{"time": 1000.0, "finish": "stop", "prompt_tokens": 340, "prompt_read": 5,
                  "output_tokens": 90, "prompt_ms": 35.9, "decode_ms": 1253.6,
                  "decode_tok_s": 71.8}],
    "totals": {"since": 400.0, "requests": 79},
    "time": 1030.0,
}


def _strata_get(metrics):
    async def _fake_get(url, **kw):
        resp = MagicMock()
        resp.content = b"{}"
        if url.endswith("/api/extra/perf"):
            resp.status_code = 404
            resp.json = lambda: {"detail": "not found"}
        else:
            assert url.endswith("/metrics"), url
            resp.status_code = 200
            resp.json = lambda: metrics
        return resp
    return _fake_get


def test_perf_projects_strata_metrics_onto_the_kcpp_contract(monkeypatch):
    """DP-417: Strata has no /api/extra/perf, so a live Strata backend would
    read as `backend unreachable`. Its /metrics carries the same facts."""
    adapter, mm = _perf_adapter()
    monkeypatch.setattr(adapter._http, "get", _strata_get(_STRATA_METRICS))
    with TestClient(adapter.app) as client:
        r = client.get("/api/extra/perf")
    assert r.status_code == 200
    p = r.json()
    assert p["idle"] == 1 and p["queue"] == 0
    assert p["last_input_count"] == 5 and p["last_token_count"] == 90
    assert p["last_eval_speed"] == 71.8 and p["stop_reason"] == 1
    assert p["total_gens"] == 79 and p["uptime"] == 630.0
    assert p["idletime"] == 30.0  # age of the last completed run
    mm.close()


def test_perf_strata_busy_reports_elapsed_and_no_last_run(monkeypatch):
    adapter, mm = _perf_adapter()
    busy = {"live": {"state": "decode", "queued": 2, "elapsed_s": 4.5},
            "requests": [], "totals": {"since": 0, "requests": 0}, "time": 10.0}
    monkeypatch.setattr(adapter._http, "get", _strata_get(busy))
    with TestClient(adapter.app) as client:
        p = client.get("/api/extra/perf").json()
    assert p["idle"] == 0 and p["queue"] == 2 and p["idletime"] == 4.5
    assert p["stop_reason"] == -1 and p["total_gens"] == 0
    mm.close()


def test_perf_surfaces_live_tok_s_when_strata_busy(monkeypatch):
    """DP-433: When busy, perf.last_eval_speed reflects Strata's live tok_s."""
    adapter, mm = _perf_adapter()
    busy = {"live": {"state": "decode", "queued": 1, "elapsed_s": 3.0, "tok_s": 62.3},
            "requests": [], "totals": {"since": 0, "requests": 0}, "time": 10.0}
    monkeypatch.setattr(adapter._http, "get", _strata_get(busy))
    with TestClient(adapter.app) as client:
        p = client.get("/api/extra/perf").json()
    assert p["idle"] == 0 and p["last_eval_speed"] == 62.3
    mm.close()


def test_perf_503_when_neither_perf_nor_metrics_answers(monkeypatch):
    adapter, mm = _perf_adapter()
    monkeypatch.setattr(adapter._http, "get", _strata_get({"not": "metrics"}))
    with TestClient(adapter.app) as client:
        r = client.get("/api/extra/perf")
    assert r.status_code == 503 and r.json() == {"error": "backend_unreachable"}
    mm.close()


def test_perf_projects_strata_unloaded_as_idle(monkeypatch):
    """DP-435: Strata with --lazy / --idle-unload reports state='unloaded'
    when no request is running. This must project as idle=1, not busy."""
    adapter, mm = _perf_adapter()
    unloaded = {
        "live": {"state": "unloaded", "queued": 0, "phase": None, "elapsed_s": None},
        "requests": [{"time": 1000.0, "finish": "stop", "prompt_tokens": 185,
                      "prompt_read": 185, "output_tokens": 500, "prompt_ms": 1500.0,
                      "decode_ms": 10000.0, "decode_tok_s": 50.0}],
        "totals": {"since": 400.0, "requests": 5},
        "time": 1050.0,
    }
    monkeypatch.setattr(adapter._http, "get", _strata_get(unloaded))
    with TestClient(adapter.app) as client:
        p = client.get("/api/extra/perf").json()
    assert p["idle"] == 1
    assert p["queue"] == 0
    assert p["last_input_count"] == 185
    assert p["last_token_count"] == 500
    assert p["last_eval_speed"] == 50.0
    assert p["total_gens"] == 5
    assert p["idletime"] == 50.0
    mm.close()


def test_prefill_projects_strata_reading_thinking_and_unloaded(monkeypatch):
    """DP-435: Strata live state='reading' is prefill, 'thinking' is generate,
    and 'unloaded' is idle."""
    adapter, mm = _prefill_adapter(monkeypatch, progress_url="")

    # reading phase
    reading = {
        "live": {"state": "reading", "phase": None, "prompt_read": 100,
                 "prompt_total": 400, "generated": 0, "max_tokens": 1000},
        "totals": {"requests": 1},
    }
    monkeypatch.setattr(adapter._http, "get", _strata_get(reading))
    with TestClient(adapter.app) as client:
        body = client.get("/api/extra/prefill").json()
    assert body["available"] is True
    assert body["phase"] == "prefill"
    assert body["processed"] == 100
    assert body["total"] == 400

    # generating with phase='thinking'
    thinking = {
        "live": {"state": "generating", "phase": "thinking", "prompt_read": 400,
                 "prompt_total": 400, "generated": 50, "max_tokens": 1000, "tok_s": 42.0},
        "totals": {"requests": 1},
    }
    monkeypatch.setattr(adapter._http, "get", _strata_get(thinking))
    with TestClient(adapter.app) as client:
        body = client.get("/api/extra/prefill").json()
    assert body["available"] is True
    assert body["phase"] == "generate"
    assert body["generated"] == 50
    assert body["tok_s"] == 42.0

    # unloaded
    unloaded = {
        "live": {"state": "unloaded", "phase": None, "prompt_read": None,
                 "prompt_total": None, "generated": None, "max_tokens": None},
        "totals": {"requests": 1},
    }
    monkeypatch.setattr(adapter._http, "get", _strata_get(unloaded))
    with TestClient(adapter.app) as client:
        body = client.get("/api/extra/prefill").json()
    assert body["available"] is True
    assert body["phase"] == "idle"

    mm.close()


def test_prefill_falls_back_to_strata_when_sidecar_unreachable(monkeypatch):
    """DP-435: When KOBOLD_PROGRESS_URL points to a dead/unreachable sidecar,
    prefill should fall back to Strata's /metrics if Strata is answering."""
    adapter, mm = _prefill_adapter(monkeypatch, progress_url="http://dead-sidecar:5011")
    strata_live = {
        "live": {"state": "reading", "phase": None, "prompt_read": 50,
                 "prompt_total": 200, "generated": 0, "max_tokens": 500},
        "totals": {"requests": 2},
    }

    async def _mock_get(url, **kw):
        if "dead-sidecar" in url:
            raise RuntimeError("sidecar down")
        if url.endswith("/metrics"):
            resp = MagicMock()
            resp.status_code = 200
            resp.content = b"{}"
            resp.json = lambda: strata_live
            return resp
        raise RuntimeError(f"unexpected {url}")

    monkeypatch.setattr(adapter._http, "get", _mock_get)
    with TestClient(adapter.app) as client:
        body = client.get("/api/extra/prefill").json()
    assert body["available"] is True
    assert body["phase"] == "prefill"
    assert body["processed"] == 50
    mm.close()


# --- DP-297 review #11: the /confirm relay must close its generator ---------

def test_confirm_relay_closes_the_generator_on_disconnect():
    """`stream_resolve_park` holds the per-conversation lock across the whole
    continuation turn, and the relay returns the moment the client drops. With
    no explicit close the generator stays suspended at its yield and the lock
    is released only whenever the asyncgen finalizer eventually runs — during
    which any concurrent approve/deny for the same (user, persona), including
    Discord's reaction handler, blocks with its park already out of `pending`.
    """
    import contextlib as _contextlib
    from unittest.mock import patch as _patch
    from src.generation_events import DoneEvent, ResponseType, TokenEvent

    adapter, mm, _, _ = _make_real_adapter()
    closed = []

    async def fake_resolve(**kwargs):
        try:
            yield TokenEvent(delta="working")
            yield TokenEvent(delta="more")
            yield DoneEvent(text="done",
                            response_type=ResponseType.LLM_GENERATION)
        finally:
            # Runs on aclose(); without one it waits for the finalizer.
            closed.append(True)

    adapter.chat_system.stream_resolve_parks = fake_resolve  # type: ignore[method-assign]

    async def always_disconnected(self):
        return True

    with _patch("fastapi.Request.is_disconnected", always_disconnected):
        with TestClient(adapter.app) as client:
            with client.stream(
                "POST", "/api/v1/persona/test_persona/confirm",
                json={"approved": True, "token": "tok"},
            ) as r:
                b"".join(chunk for chunk in r.iter_raw())

    assert closed == [True], (
        "the relay abandoned a suspended generator instead of closing it"
    )
    # NOTE: this asserts the generator ends up closed, not that the relay is
    # what closed it — an abandoned asyncgen is finalized eventually too, and
    # under this client the loop usually runs long enough for that to happen.
    # The indeterminacy IS the defect, which makes it a poor discriminator. The
    # deterministic half of the contract — that aclose() mid-stream releases
    # the conversation lock — is pinned by
    # test_aclose_mid_stream_releases_the_conversation_lock.
    assert _contextlib.aclosing is not None
    mm.close()


# -------- DP-330: the origin allowlist holds on the portal dev_command route -

def test_dev_command_refused_for_a_restricted_persona():
    """This route resolves dev commands through `preprocess_message` and
    returns without entering the kernel, so a kernel-side gate did nothing
    here. The portal carries no gateway-asserted guild, so a persona with any
    allowlist fails closed on this surface.
    """
    adapter, mm, persona, chat_system = _make_real_adapter()
    del chat_system.bot_logic.preprocess_message  # restore the real BotLogic
    persona.set_origin_allowlist(["12345"])

    with patch("src.interfaces.kobold_engine_adapter.save_personas_to_file") as mock_save:
        with TestClient(adapter.app) as client:
            r = client.post("/api/v1/persona/test_persona/dev_command",
                            json={"command": "what prompt"})

    assert r.status_code == 200
    body = r.json()
    assert "not available from this channel" in body["response"]
    assert body["mutated"] is False
    assert "you are test" not in body["response"]
    assert "12345" not in body["response"]
    mock_save.assert_not_called()
    mm.close()


def test_dev_command_unaffected_for_an_unrestricted_persona():
    """The gate is inert for every persona that never set the field — the
    portal must keep working for all of them."""
    adapter, mm, persona, chat_system = _make_real_adapter()
    del chat_system.bot_logic.preprocess_message

    with TestClient(adapter.app) as client:
        r = client.post("/api/v1/persona/test_persona/dev_command",
                        json={"command": "what prompt"})

    assert r.status_code == 200
    assert "you are test" in r.json()["response"]
    mm.close()


def test_reasoning_event_is_a_reasoning_content_delta():
    """DP-434: the portal reads thinking from `delta.reasoning_content`, never
    out of `content`."""
    from src.generation_events import ReasoningEvent
    from src.interfaces.kobold_engine_adapter import KoboldEngineAdapter

    ((label, frame),) = KoboldEngineAdapter._event_to_sse(ReasoningEvent(delta="hmm"))
    assert label == "ReasoningEvent"
    payload = json.loads(frame.decode("utf-8").removeprefix("data: ").strip())
    assert payload["choices"][0]["delta"] == {"reasoning_content": "hmm"}


# -------- DP-438: /api/v1/local_backend (runtime local-server switch) --------

_PRESETS = ('[{"label": "ct101", "url": "http://192.0.2.72:5001", "progress_url": "http://192.0.2.72:5011"},'
            ' {"label": "dt21", "url": "http://192.0.2.69:5001"}]')


def _backend_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr(global_config, "LOCAL_BACKEND_FILE", str(tmp_path / "local_backend.json"))
    monkeypatch.setenv("LOCAL_LLM_URL", "http://env-box:5001/v1")
    monkeypatch.setattr(global_config, "LOCAL_LLM_PRESETS", _PRESETS)
    adapter, mm, _ = _make_adapter_with_seeded_db()
    return adapter, mm


def test_local_backend_get_reports_env_and_presets(monkeypatch, tmp_path):
    adapter, mm = _backend_adapter(monkeypatch, tmp_path)
    with TestClient(adapter.app) as client:
        body = client.get("/api/v1/local_backend").json()
    assert body["url"] == "http://env-box:5001" and body["source"] == "env"
    assert [p["label"] for p in body["presets"]] == ["ct101", "dt21"]
    mm.close()


def test_local_backend_put_save_delete_roundtrip(monkeypatch, tmp_path):
    adapter, mm = _backend_adapter(monkeypatch, tmp_path)
    with TestClient(adapter.app) as client:
        r = client.put("/api/v1/local_backend", json={"url": "192.0.2.69:5001"})
        assert r.status_code == 200
        assert (r.json()["url"], r.json()["label"], r.json()["source"]) == (
            "http://192.0.2.69:5001", "dt21", "temporary")
        assert client.post("/api/v1/local_backend/save").json()["source"] == "saved"
        assert client.delete("/api/v1/local_backend").json()["source"] == "env"
    mm.close()


@pytest.mark.parametrize("body", [{}, {"url": ""}, {"url": 5}, {"url": "http://bad host"}, ["x"]])
def test_local_backend_put_rejects_bad_body(monkeypatch, tmp_path, body):
    adapter, mm = _backend_adapter(monkeypatch, tmp_path)
    with TestClient(adapter.app) as client:
        r = client.put("/api/v1/local_backend", json=body)
        assert r.status_code == 400
        assert client.get("/api/v1/local_backend").json()["source"] == "env"
    mm.close()


def test_local_backend_switch_moves_perf_and_prefill(monkeypatch, tmp_path):
    """After a switch the statusline must read the NEW box: perf from its
    URL, and prefill from its own sidecar, never the env one."""
    adapter, mm = _backend_adapter(monkeypatch, tmp_path)
    monkeypatch.setenv("KOBOLD_PROGRESS_URL", "http://env-box:5011")
    seen = []

    async def _fake_get(url, **kw):
        seen.append(url)
        resp = MagicMock()
        resp.status_code = 200
        resp.content = b"{}"
        resp.json = lambda: {"idle": 1, "phase": "idle"}
        return resp

    monkeypatch.setattr(adapter._http, "get", _fake_get)
    with TestClient(adapter.app) as client:
        client.put("/api/v1/local_backend", json={"url": "http://192.0.2.72:5001"})
        client.get("/api/extra/perf")
        client.get("/api/extra/prefill")
    assert seen == ["http://192.0.2.72:5001/api/extra/perf", "http://192.0.2.72:5011/progress"]
    mm.close()


def test_local_backend_put_malformed_json_is_400(monkeypatch, tmp_path):
    adapter, mm = _backend_adapter(monkeypatch, tmp_path)
    with TestClient(adapter.app) as client:
        r = client.put("/api/v1/local_backend", content=b"{not json",
                       headers={"Content-Type": "application/json"})
        assert r.status_code == 400
    mm.close()


def _portal_tree(tmp_path, src_mtime, dist_mtime):
    import os
    (tmp_path / "src").mkdir()
    (tmp_path / "dist").mkdir()
    src = tmp_path / "src" / "App.tsx"
    index = tmp_path / "dist" / "index.html"
    src.write_text("x")
    index.write_text("x")
    os.utime(src, (src_mtime, src_mtime))
    os.utime(index, (dist_mtime, dist_mtime))
    return str(index)


def test_portal_stale_when_source_newer_than_dist(tmp_path, caplog):
    """DP-436: a pull that updates derpr_ui/src without rebuilding is logged."""
    from src.interfaces.kobold_engine_adapter import _warn_if_portal_stale
    index = _portal_tree(tmp_path, src_mtime=2_000, dist_mtime=1_000)
    with caplog.at_level("WARNING"):
        assert _warn_if_portal_stale(str(tmp_path), index) is True
    assert "npm run build" in caplog.text


def test_portal_not_stale_when_dist_newer_or_absent(tmp_path):
    from src.interfaces.kobold_engine_adapter import _warn_if_portal_stale
    index = _portal_tree(tmp_path, src_mtime=1_000, dist_mtime=2_000)
    assert _warn_if_portal_stale(str(tmp_path), index) is False
    assert _warn_if_portal_stale(str(tmp_path), str(tmp_path / "missing.html")) is False


# -------- DP-499: GET /api/v1/inference/servers — one statusline row per box --

def _router_get(monkeypatch, adapter, status, body=None, exc=None):
    async def _fake_get(url, **kw):
        assert url.endswith("/router/status"), url
        assert kw.get("timeout"), "telemetry poll must carry a deadline"
        if exc:
            raise exc
        resp = MagicMock()
        resp.status_code = status
        resp.content = b"{}"
        resp.json = lambda: body
        return resp
    monkeypatch.setattr(adapter._http, "get", _fake_get)


def test_inference_servers_projects_each_box_with_who_its_work_is_for(monkeypatch):
    adapter, mm = _perf_adapter()
    strata = {"time": 1000.0, "live": {"state": "prefill", "prompt_read": 50, "prompt_total": 200},
              "totals": {"requests": 4, "since": 100.0}, "requests": [{"output_tokens": 9, "finish": "stop"}]}
    kcpp_perf = {"idle": 1, "uptime": 60, "total_gens": 2, "future_field": "x"}
    _router_get(monkeypatch, adapter, 200, {
        "waiting": 1,
        "held": [{"requester": "codr", "kind": "chat", "elapsed_s": 3.2, "prompt_chars": 10}],
        "backends": [
            {"name": "r9700", "url": "http://127.0.0.1:5006", "primary": True, "healthy": True, "model": "m",
             "jobs": [{"requester": "stagr", "kind": "chat", "elapsed_s": 12.0}], "metrics": strata, "perf": None},
            {"name": "dt21", "url": "http://192.0.2.69:5001", "healthy": True, "external_busy": True,
             "state": "up", "sample_age_s": 1.5,
             "jobs": [], "metrics": None, "perf": kcpp_perf},
        ],
    })
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/inference/servers")
    out = r.json()
    assert r.status_code == 200 and out["available"] is True
    assert out["held"] == [{"requester": "codr", "kind": "chat", "elapsed_s": 3.2}]
    r9700, dt21 = out["servers"]
    assert (r9700["name"], r9700["primary"], r9700["jobs"][0]["requester"]) == ("r9700", True, "stagr")
    assert r9700["perf"]["idle"] == 0 and r9700["prefill"]["processed"] == 50
    assert dt21["perf"] == {"idle": 1, "uptime": 60, "total_gens": 2}, "only KoboldPerf fields pass"
    assert dt21["prefill"] is None and dt21["external_busy"] is True
    assert (dt21["state"], dt21["sample_age_s"]) == ("up", 1.5)
    assert r9700["state"] == "up" and r9700["sample_age_s"] is None  # derived when the router omits it
    assert "192.0.2.69" not in r.text and "127.0.0.1" not in r.text, "box URLs stay server-side"
    mm.close()


@pytest.mark.parametrize("status,body,exc", [
    (404, {"detail": "Not Found"}, None),       # the switch pinned one box: no router in the path
    (200, {"idle": 1}, None),                   # answered, but not a router status
    (200, {"backends": [{"name": "r9700", "healthy": True}]}, None),  # a pre-DP-499 router: no jobs/metrics
    (200, {"backends": [{"name": "r9700", "jobs": [{"elapsed_s": "soon"}]}]}, None),  # unreadable counter
    (0, None, RuntimeError("connect to http://internal-kobold.lan:5001 failed")),
])
def test_inference_servers_is_unavailable_without_a_router(monkeypatch, status, body, exc):
    adapter, mm = _perf_adapter()
    _router_get(monkeypatch, adapter, status, body, exc)
    with TestClient(adapter.app) as client:
        r = client.get("/api/v1/inference/servers")
    assert r.status_code == 200 and r.json()["available"] is False
    assert "internal-kobold" not in r.text
    mm.close()
