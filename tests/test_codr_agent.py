# tests/test_codr_agent.py
#
# DP-449 — the codr agent, ticked against the fake `opencode serve` from the
# provider tests. Each test drives deploy() and plays the server's side of a
# turn by adding messages, the way opencode records them.

import json
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from src.agents import codr_agent
from src.agents.codr_agent import (
    CodrAgent, check_verdict, detect_loop, load_tasks, parse_check, sync_script, validate_mcp, workspace_files,
)
from src.engine.providers import opencode
from src.generation_events import ResponseType
from src.turn_persistence import TurnPersistence
from tests import test_opencode_provider as provider_tests
from tests.test_opencode_provider import ROOT, real_bash

fake = provider_tests.fake  # the fake `opencode serve` fixture

AUTO = opencode.AUTO_FIELD


@pytest.fixture(autouse=True)
def _queue(monkeypatch, tmp_path):
    """Each test's task queue is its own tmp_path."""
    monkeypatch.setattr(codr_agent.global_config, "CODR_TASKS_DIR", tmp_path)


class FakeMemory:
    """The agent-action-log calls the agent makes."""

    def __init__(self):
        self.rows = []

    def log_agent_action(self, agent_name, action_type, trigger_context=None, action_payload=None,
                         outcome=None, outcome_payload=None, parent_id=None):
        self.rows.append({"id": len(self.rows) + 1, "agent_name": agent_name, "action_type": action_type,
                          "trigger_context": trigger_context, "action_payload": action_payload,
                          "outcome": outcome, "outcome_payload": outcome_payload})
        return len(self.rows)

    def update_agent_action_outcome(self, action_id, outcome, outcome_payload=None):
        self.rows[action_id - 1].update(outcome=outcome, outcome_payload=outcome_payload)

    def add_action_contexts(self, action_id, contexts):
        pass

    def get_agent_actions(self, agent_name, limit=20, action_type=None):
        rows = [r for r in self.rows if r["agent_name"] == agent_name
                and (action_type is None or r["action_type"] == action_type)]
        return list(reversed(rows))[:limit]          # newest first, like the DB

    # The interaction rows a ticket's channel gets (DP-484).
    interactions: list

    def _rows(self):
        if not hasattr(self, "interactions"):
            self.interactions = []
        return self.interactions

    def get_interaction_by_platform_id(self, pid):
        row = next((r for r in self._rows() if r["platform_message_id"] == pid), None)
        return None if row is None else {"interaction_id": row["interaction_id"], "content": row["content"],
                                         "reasoning_content": row["reasoning_content"],
                                         "tool_context": row["tool_context"]}

    def log_message(self, **kw):
        if kw.get("platform_message_id") and self.get_interaction_by_platform_id(kw["platform_message_id"]):
            raise RuntimeError("UNIQUE constraint failed: platform_message_id")
        row = {"interaction_id": len(self._rows()) + 1, "tool_context": None, "reasoning_content": None, **kw}
        self._rows().append(row)
        return row["interaction_id"]

    def update_interaction_content(self, interaction_id, content, reasoning_content=None, tool_context=None):
        row = self._rows()[interaction_id - 1]
        row.update(content=content, reasoning_content=reasoning_content, tool_context=tool_context)
        return True

    def channel(self, name):
        return [r for r in self._rows() if r["channel"] == name]


class Persistence:
    """The TurnPersistence calls a relayed reply makes; the keyed rows of a
    ticket's channel (DP-484) go through the real method into FakeMemory."""

    upsert_keyed_row = TurnPersistence.upsert_keyed_row

    def __init__(self, memory_manager=None):
        self.committed, self.queued = [], []
        self.memory_manager = memory_manager

    def commit_or_update_assistant(self, **kw):
        self.committed.append(kw)
        return 100 + len(self.committed)

    def queue_retain_safe(self, **kw):
        self.queued.append(kw)


class Router:
    def __init__(self):
        self.sent = []
        self.ok = True
        self.keys = {"123": ("codr-chat", "9")}     # notification recipient -> conversation

    async def send(self, channel, recipient, subject, body):
        if self.ok:
            self.sent.append((channel, recipient, body))
        return self.ok

    async def conversation_key(self, channel, recipient):
        return self.keys.get(recipient)


def _task(tmp_path, name, text="Build it.", check="exit 0", seed=None):
    folder = tmp_path / name
    folder.mkdir(parents=True)
    (folder / "TASK.md").write_text(text)
    (folder / "check.sh").write_text(check)
    for rel, content in (seed or {}).items():
        (folder / "seed" / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / "seed" / rel).write_bytes(content.encode())


def _agent(tmp_path, **cfg):
    persona = SimpleNamespace(get_prompt=lambda: "You are codr.", get_model_name=lambda: "opencode")
    memory = FakeMemory()
    chat = SimpleNamespace(text_engine=None, memory_manager=memory, personas={"codr": persona},
                           turn_persistence=Persistence(memory))
    router = Router()
    agent = CodrAgent(chat, router, {
        "_recipients": {},
        "notification_target": {"channel": "discord_channel", "recipient": "123"}, **cfg})
    return agent, router


def _shell(check_passes=True, merge="__DERPR_MAIN=main\n__DERPR_MERGED=abc1234\n"):
    """Each workspace script's success marker, standing in for codr's box."""
    def run(script):
        if "DERPR_EOF_0" in script:
            return "__DERPR_CHANGED=0\n"
        if "__DERPR_EXIT=" in script:
            return ("PASS\n__DERPR_EXIT=0\n" if check_passes
                    else "FAIL: csvstats.py missing\n__DERPR_EXIT=1\n")
        if "__DERPR_MERGED=" in script:
            return merge
        for mark in ("__DERPR_TICKET_READY", "__DERPR_MEMORY_READY", "__DERPR_NOTED", "__DERPR_WRITTEN"):
            if f"echo {mark}" in script:
                return mark + "\n"
        return ""
    return run


def _session(fake, ticket=None):
    """codr's own session, or a ticket's (DP-484)."""
    title = "derpr:codr" + (f":{ticket}" if ticket else "")
    (sid,) = [s for s in fake.sessions if fake.sessions[s]["title"] == title]
    return sid


def _all_auto(fake):
    """Every task prompt in any session, in the order they were posted."""
    msgs = [m for sid in fake.sessions for m in _auto_messages(fake, sid)]
    return sorted(msgs, key=lambda m: int(m["info"]["id"].split("_")[1]))


def _auto_messages(fake, sid):
    return [m for m in fake.messages[sid] if opencode.message_meta(m, AUTO)]


def _reply(fake, sid, text="done, tests pass"):
    fake.add(sid, "assistant", [{"type": "text", "text": text}],
             time={"created": 1, "completed": 2}, finish="stop")


def _tool_step(fake, sid, tool="bash", inp=None, reasoning=None):
    parts = [{"type": "reasoning", "text": reasoning}] if reasoning else []
    parts.append({"type": "tool", "tool": tool, "state": {"status": "completed", "input": inp or {"command": "ls"}}})
    fake.add(sid, "assistant", parts, time={"created": 1, "completed": 2}, finish="tool-calls")


# --- pure parts ----------------------------------------------------------------


def test_load_tasks_reads_the_attempts_header_and_seed(tmp_path):
    _task(tmp_path, "02-b", text="max_attempts: 5\nFix it.", seed={"shop/cart.py": "x = 1\n"})
    _task(tmp_path, "01-a")
    (tmp_path / "03-incomplete").mkdir()                       # no check.sh: not a task
    a, b = load_tasks(tmp_path, 3)
    assert (a.id, a.max_attempts, a.seed) == ("01-a", 3, ())
    assert (b.id, b.max_attempts, b.text) == ("02-b", 5, "Fix it.")
    assert b.seed == (("shop/cart.py", b"x = 1\n"),)


def test_check_script_keeps_stdin_away_from_the_check(tmp_path):
    # DP-463: a command that reads stdin must not swallow the rest of the check.
    (tmp_path / "worktrees" / "t").mkdir(parents=True)
    task = codr_agent.CodrTask(id="t", text="", check="cat\necho after\nexit 3", max_attempts=1)
    out = real_bash(tmp_path)(codr_agent.check_script(task, 30))
    assert parse_check(out) == (False, "after\n")
    assert out.endswith("__DERPR_EXIT=3\n")


def test_parse_check():
    assert parse_check("PASS\n__DERPR_EXIT=0\n") == (True, "PASS\n")
    assert parse_check("FAIL: x\n__DERPR_EXIT=1\n") == (False, "FAIL: x\n")
    assert parse_check("no tasks/x folder")[0] is False        # bailed before the marker


def test_detect_loop_sees_repeats_across_steps():
    def step(cmd, reasoning=None):
        parts = [{"type": "reasoning", "text": reasoning}] if reasoning else []
        parts.append({"type": "tool", "tool": "bash", "state": {"status": "completed", "input": {"command": cmd}}})
        return {"info": {"role": "assistant"}, "parts": parts}

    assert detect_loop([step("ls"), step("ls")]) is None
    assert "same `bash` call" in detect_loop([step("pwd"), step("ls"), step("ls"), step("ls")])
    assert detect_loop([step("ls"), step("pwd"), step("ls")]) is None
    same = "I should check the file again before editing it, carefully."
    assert "same reasoning" in detect_loop([step("a", same), step("b", same), step("c", same)])


def test_workspace_files_stop_the_offline_npm_install():
    files = workspace_files({**codr_agent.DEFAULTS})
    assert {".opencode/package.json", ".opencode/package-lock.json"} <= set(files)
    config = json.loads(files[".opencode/opencode.json"])
    assert config["provider"]["kcpp-pool"]["options"]["baseURL"] == codr_agent.DEFAULTS["pool_url"]
    assert config["provider"]["kcpp-pool"]["options"]["headerTimeout"] >= 30 * 60 * 1000  # router holds (DP-490)
    assert "model: kcpp-pool/local" in files[".opencode/agent/pool.md"]
    assert "mkdir -p .opencode .opencode/agent .opencode/node_modules .opencode/tool" in sync_script(files)


def test_workspace_files_carry_the_shipped_agents_md():
    """DP-488: codr's rules ship with DERPR and sync like `.opencode/`."""
    files = workspace_files({**codr_agent.DEFAULTS})
    assert files["AGENTS.md"] == codr_agent.AGENTS_MD.read_text(encoding="utf-8")
    for rule in ("worktrees/<ticket>/", "notify_adam", "memory/MEMORY.md", "staging files by path",
                 # DP-541: a `pgrep -f` wait matched its own shell and hung a ticket.
                 "setsid nohup", "tail --pid=", "Never wait with `pgrep -f`"):
        assert rule in files["AGENTS.md"]


@pytest.mark.parametrize("mcp, error", [
    ([], "must be an object"),
    ({"a": "x"}, "mcp.a must be an object"),
    ({"a": {"type": "local"}}, "needs `command`"),
    ({"a": {"type": "local", "command": []}}, "needs `command`"),
    ({"a": {"type": "local", "command": ["ok", 3]}}, "needs `command`"),
    ({"a": {"type": "remote"}}, "needs `url`"),
    ({"a": {"type": "remote", "url": "file:///etc/passwd"}}, "needs `url`"),
    ({"a": {"type": "stdio", "command": ["x"]}}, "`type` must be"),
    ({"a": {"enabled": "no"}}, "`type` must be"),
    ({"a": {"type": "local", "command": ["x"], "enabled": "yes"}}, "`enabled` must be"),
    ({"a": {"type": "local", "command": ["x"], "timeout": "5000"}}, "`timeout` must be"),
    ({"a": {"type": "local", "command": ["x"], "environment": {"K": 1}}}, "`environment` must map"),
    ({"a": {"type": "remote", "url": "https://h/m", "headers": ["x"]}}, "`headers` must map"),
])
def test_a_malformed_mcp_entry_is_refused(mcp, error):
    with pytest.raises(ValueError, match=error):
        validate_mcp(mcp)


def test_a_valid_mcp_setting_passes():
    validate_mcp(None)
    validate_mcp({})
    validate_mcp({"a": {"type": "local", "command": ["x"]}, "b": {"type": "remote", "url": "https://h/m"},
                  "c": {"enabled": False}})


async def test_an_mcp_change_rewrites_the_config_and_reloads_codr(fake, tmp_path):
    """The `mcp` block goes through the same changed -> dispose path as every
    other managed file, against a real workspace on disk."""
    fake.shell_output = real_bash(tmp_path)
    agent, _ = _agent(tmp_path, start_tasks=False)
    await agent.deploy()
    await agent.deploy()                    # the first sync's reload, while idle
    fake.calls.clear()
    agent, _ = _agent(tmp_path, start_tasks=False, mcp={"docs": {"type": "local", "command": ["docs-mcp"]}})
    await agent.deploy()
    written = json.loads((tmp_path / ".opencode" / "opencode.json").read_text())
    assert written["mcp"] == {"docs": {"type": "local", "command": ["docs-mcp"]}}
    assert [c for c in fake.calls if c[1] == "/instance/dispose"]


async def test_a_changed_agents_md_is_rewritten_and_reloads_codr(fake, tmp_path, monkeypatch):
    """AGENTS.md is a managed file like `.opencode/`: a new text on DERPR's
    side replaces codr's copy and reloads the opencode instance."""
    fake.shell_output = real_bash(tmp_path)
    agent, _ = _agent(tmp_path, start_tasks=False)
    await agent.deploy()
    await agent.deploy()
    assert (tmp_path / "AGENTS.md").read_text() == codr_agent.AGENTS_MD.read_text(encoding="utf-8")
    fake.calls.clear()
    rules = tmp_path / "rules.md"
    rules.write_text("# new rules\n")
    monkeypatch.setattr(codr_agent, "AGENTS_MD", rules)
    agent, _ = _agent(tmp_path, start_tasks=False)
    await agent.deploy()
    assert (tmp_path / "AGENTS.md").read_text() == "# new rules\n"
    assert [c for c in fake.calls if c[1] == "/instance/dispose"]


async def _prepare(task, work):
    from aiohttp import ClientSession
    async with ClientSession(headers=opencode.auth_headers()) as http:
        await codr_agent.prepare_ticket(opencode.OpencodeClient(http, f"{ROOT}/codr"), task)


async def test_a_seed_of_any_size_arrives_and_keeps_what_codr_changed(fake, tmp_path):
    """DP-455: a seed bigger than one shell command's argument cap still
    arrives whole, and files codr already edited are left alone."""
    seed = {f"pkg/mod{i}.py": "x = 1  # " + "y" * 20_000 + "\n" for i in range(10)}
    _task(tmp_path, "09-big", seed=seed)
    (task,) = load_tasks(tmp_path, 3)
    work = tmp_path / "work"
    work.mkdir()
    fake.shell_output = real_bash(work)
    await _prepare(task, work)
    wt = work / "worktrees/09-big"
    (wt / "pkg/mod0.py").write_text("edited by codr\n")
    (wt / "pkg/mod1.py").unlink()
    await _prepare(task, work)                                 # the retry
    assert (wt / "pkg/mod0.py").read_text() == "edited by codr\n"
    assert (wt / "pkg/mod1.py").read_text() == seed["pkg/mod1.py"]   # missing: seeded again
    assert (wt / "pkg/mod9.py").read_text() == seed["pkg/mod9.py"]
    assert sorted(p.name for p in work.iterdir()) == ["memory", "projects", "worktrees"]   # staging removed


# --- ticks ---------------------------------------------------------------------


async def test_no_ticket_starts_while_stagr_is_being_woken(fake, tmp_path):
    """DP-493: a ticket queued ahead waits for stagr's wake turn to end, so
    stagr can prepare or step in before codr starts it."""
    _task(tmp_path, "CD-002", text="Build csvstats.")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path)
    agent._waking.add("CD-001")                                # stagr's turn about CD-001 is running
    await agent.deploy()
    assert not [s for s in fake.sessions.values() if s.get("title", "").endswith(":CD-002")]

    agent._waking.clear()                                      # the turn ended
    await agent.deploy()
    assert _session(fake, "CD-002")


async def test_first_tick_sets_up_the_workspace_and_starts_the_oldest_task(fake, tmp_path):
    _task(tmp_path, "01-a", text="Build csvstats.")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path)
    await agent.deploy()

    sid = _session(fake, "01-a")                               # the ticket's own session
    assert fake.sessions[sid]["directory"] == f"{ROOT}/codr"
    assert not _auto_messages(fake, _session(fake))            # chat's session gets no task
    scripts = [s for _, s in fake.scripts]
    assert any("DERPR_EOF_0" in s for s in scripts)            # .opencode/ synced
    assert any("echo __DERPR_MEMORY_READY" in s for s in scripts)   # memory/ skeleton
    assert any("worktree add -q -b ticket/01-a" in s for s in scripts)   # worktree cut
    (start,) = _auto_messages(fake, sid)
    part = start["parts"][0]
    assert part["metadata"][AUTO]["task"] == "01-a" and part["metadata"][AUTO]["attempt"] == 1
    assert "Build csvstats." in part["text"] and "memory/tickets/01-a.md" in part["text"]
    assert "worktrees/01-a/" in part["text"] and "AGENTS.md" in part["text"]
    assert "attempts.md" not in part["text"]
    post = next(c for c in fake.calls if c[1].endswith("/prompt_async"))
    assert post[3]["system"] == "You are codr."

    await agent.deploy()                                       # still running: nothing new
    assert len(_auto_messages(fake, sid)) == 1


async def test_a_finished_turn_is_checked_recorded_and_posted_once(fake, tmp_path):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell(check_passes=True)
    agent, router = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _reply(fake, sid)

    await agent.deploy()
    (row,) = agent.memory_manager.rows
    assert (row["trigger_context"], row["outcome"]) == ("task:01-a", "pass")
    assert _auto_messages(fake, sid)[0]["parts"][0]["metadata"][AUTO]["result"] == "pass"
    ((channel, recipient, body),) = router.sent
    assert (channel, recipient) == ("discord_channel", "123")
    assert "`01-a` attempt 1/3: **PASS**" in body
    assert body.endswith(": 1 passed · 0 failed · 0 queued")    # DP-525: where the project stands
    assert "done, tests pass" not in body      # the final reply is not posted; notify_adam is codr's voice
    assert "done, tests pass" in json.loads(row["outcome_payload"])["reply"]   # kept in the attempt record

    await agent.deploy()                                       # passed: no new attempt, no repost
    assert len(_auto_messages(fake, sid)) == 1 and len(router.sent) == 1


async def test_a_failed_check_retries_with_its_output_until_attempts_run_out(fake, tmp_path):
    _task(tmp_path, "01-a", text="max_attempts: 2\nBuild it.")
    fake.shell_output = _shell(check_passes=False)
    agent, router = _agent(tmp_path)
    sid = None
    for _ in range(2):
        await agent.deploy()                                   # start
        sid = _session(fake, "01-a")                           # retries continue it
        _reply(fake, sid)
        await agent.deploy()                                   # finish: fail
    second = _auto_messages(fake, sid)[1]["parts"][0]
    assert second["metadata"][AUTO]["attempt"] == 2
    assert "FAIL: csvstats.py missing" in second["text"]
    assert [r["outcome"] for r in agent.memory_manager.rows] == ["fail", "fail"]

    await agent.deploy()                                       # out of attempts
    assert len(_auto_messages(fake, sid)) == 2
    # DP-525: the line says why (the check's own verdict) and where the project stands.
    assert "attempt 2/2: **FAIL** (0 min): FAIL: csvstats.py missing\n" in router.sent[-1][2]
    assert router.sent[-1][2].endswith(": 0 passed · 1 failed · 0 queued")


@pytest.mark.parametrize("tail, verdict", [
    ("ok a\nFAIL: claim b\nRan 3 tests\nFAILED (failures=1)\n", "FAIL: claim b"),
    ("FAIL: claim b\nfixture changed: x.py\n\n", "FAIL: claim b"),
    ("fixture changed: x.py\n\n", "fixture changed: x.py"),
    ("", ""),
    ("FAIL " + "x" * 300, "FAIL " + "x" * 194 + "…"),
])
def test_check_verdict_is_the_last_fail_line_else_the_last_line(tail, verdict):
    assert check_verdict(tail) == verdict


async def test_a_loop_is_nudged_once_then_aborted(fake, tmp_path):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "01-a")
    for _ in range(3):
        _tool_step(fake, sid)
    await agent.deploy()

    first, nudge = _auto_messages(fake, sid)
    assert first["parts"][0]["metadata"][AUTO]["result"] == "nudged"
    assert nudge["parts"][0]["metadata"][AUTO]["nudges"] == 1
    assert "loop guard" in nudge["parts"][0]["text"] and "same `bash` call" in nudge["parts"][0]["text"]
    assert [c for c in fake.calls if c[1].endswith("/abort")]
    assert not router.sent

    for _ in range(3):
        _tool_step(fake, sid, inp={"command": "cat x"})
    await agent.deploy()
    assert _auto_messages(fake, sid)[1]["parts"][0]["metadata"][AUTO]["result"] == "stuck"
    (row,) = agent.memory_manager.rows
    assert row["outcome"] == "stuck"
    assert "**STUCK**" in router.sent[-1][2] and "same `bash` call" in router.sent[-1][2]
    # DP-482: stuck ends the ticket immediately; max_attempts is 3 but no second attempt starts.
    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 2


async def test_an_overrun_is_aborted_without_a_nudge(fake, tmp_path):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path, max_turn_seconds=0)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _tool_step(fake, sid)
    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 1
    assert _auto_messages(fake, sid)[0]["parts"][0]["metadata"][AUTO]["result"] == "timed_out"
    assert agent.memory_manager.rows[0]["outcome"] == "timed_out"
    assert "**TIMED_OUT**" in router.sent[-1][2] and "ran past 0 s" in router.sent[-1][2]
    # DP-482: timed_out ends the ticket immediately; max_attempts is 3 but no second attempt starts.
    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 1


async def test_a_stall_counts_as_stuck(fake, tmp_path, monkeypatch):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path, stall_seconds=100)
    clock = [1000.0]
    monkeypatch.setattr(codr_agent.time, "monotonic", lambda: clock[0])
    await agent.deploy()
    sid = _session(fake, "01-a")
    _tool_step(fake, sid)
    await agent.deploy()                                       # progress seen
    clock[0] += 50
    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 1                 # not yet
    clock[0] += 100
    await agent.deploy()
    nudge = _auto_messages(fake, sid)[1]["parts"][0]
    assert "nothing new for 100 s" in nudge["text"]


async def test_notify_adam_is_relayed_once_and_rate_limited(fake, tmp_path):
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path, notify_per_hour=1)        # no tasks: relay only
    await agent.deploy()
    sid = _session(fake)
    for text in ("tests pass, starting auth", "stuck on sqlite locking"):
        fake.add(sid, "assistant", [{"type": "tool", "tool": "notify_adam",
                                     "state": {"status": "completed", "input": {"message": text}}}],
                 time={"created": 1, "completed": 2}, finish="tool-calls")
    await agent.deploy()
    await agent.deploy()
    assert [b for _, _, b in router.sent] == ["codr: tests pass, starting auth"]
    relays = [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.RELAY_ACTION]
    assert [r["outcome"] for r in relays] == ["sent", "dropped"]
    assert agent._dropped == 1
    # The posted one (only) is codr's reply, in the conversation it was posted to.
    persistence = agent.chat_system.turn_persistence
    (row,) = persistence.committed
    assert (row["channel"], row["server_id"], row["final_text"]) == ("codr-chat", "9", "tests pass, starting auth")
    assert row["response_type"] == ResponseType.LLM_GENERATION
    assert [q["interaction_id"] for q in persistence.queued] == [101]
    # The agent's own parts are never written to: opencode sends an assistant
    # part's metadata to the model, and a foreign key there breaks the session.
    assert not [c for c in fake.calls if c[0] == "PATCH"]


async def test_a_long_notify_adam_message_is_posted_and_stored_whole(fake, tmp_path):
    """DP-485: a message past the action log's cap was cut short in Discord and
    history; the Discord client splits long posts, so nothing should be cut."""
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake)
    text = "report " + "x" * 3000 + " END"
    fake.add(sid, "assistant", [{"type": "tool", "tool": "notify_adam",
                                 "state": {"status": "completed", "input": {"message": text}}}],
             time={"created": 1, "completed": 2}, finish="tool-calls")
    await agent.deploy()
    assert [b for _, _, b in router.sent] == [f"codr: {text}"]
    (row,) = agent.chat_system.turn_persistence.committed
    assert row["final_text"] == text


@pytest.mark.parametrize("bad_input", [{}, {"message": "  "}, {"CD-007 delivered, the text as a key": " rest"}])
async def test_a_notify_adam_call_without_a_message_is_never_posted(fake, tmp_path, bad_input):
    """DP-508: malformed tool args (seen live: `{}`, and the whole message as a
    JSON key) posted a bare `codr [CD-007]:` to Discord."""
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake)
    fake.add(sid, "assistant", [{"type": "tool", "tool": "notify_adam",
                                 "state": {"status": "completed", "input": bad_input}}],
             time={"created": 1, "completed": 2}, finish="tool-calls")
    await agent.deploy()
    await agent.deploy()
    assert router.sent == []
    assert agent.chat_system.turn_persistence.committed == []
    (relay,) = [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.RELAY_ACTION]
    assert relay["outcome"] == "empty"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the generated tool")
@pytest.mark.parametrize("args, ok", [({"message": "hi"}, True), ({}, False), ({"message": " "}, False),
                                      ({"the text as a key": ""}, False), (None, False)])
def test_the_notify_adam_tool_rejects_a_call_without_a_message(tmp_path, args, ok):
    """DP-508: the tool must fail a malformed call so codr resends it, instead
    of answering "Queued for Adam" for a message nobody will see."""
    js = workspace_files({**codr_agent.DEFAULTS})[".opencode/tool/notify_adam.js"]
    (tmp_path / "notify_adam.mjs").write_text(js, encoding="utf-8")
    runner = tmp_path / "run.mjs"
    runner.write_text(
        "import tool from './notify_adam.mjs';\n"
        f"tool.execute({json.dumps(args)}).then(r => console.log('OK ' + r), e => console.log('ERR ' + e.message));\n",
        encoding="utf-8")
    out = subprocess.run(["node", str(runner)], capture_output=True, text=True, timeout=30).stdout
    if ok:
        assert out.startswith("OK Queued for Adam")
    else:
        assert out.startswith("ERR Not sent") and '"message"' in out


async def test_a_relay_to_a_target_with_no_conversation_is_posted_but_not_stored(fake, tmp_path):
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path)
    router.keys = {}
    await agent.deploy()
    sid = _session(fake)
    fake.add(sid, "assistant", [{"type": "tool", "tool": "notify_adam",
                                 "state": {"status": "completed", "input": {"message": "hi"}}}],
             time={"created": 1, "completed": 2}, finish="tool-calls")
    await agent.deploy()
    assert [b for _, _, b in router.sent] == ["codr: hi"]
    assert agent.chat_system.turn_persistence.committed == []


async def test_a_relay_that_fails_to_post_is_marked_and_reported(fake, tmp_path):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path)
    await agent.deploy()                                       # starts 01-a
    sid = _session(fake, "01-a")
    fake.add(sid, "assistant", [{"type": "tool", "tool": "notify_adam",
                                 "state": {"status": "completed", "input": {"message": "done"}}}],
             time={"created": 1, "completed": 2}, finish="tool-calls")
    router.ok = False
    await agent.deploy()
    (relay,) = [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.RELAY_ACTION]
    assert relay["outcome"] == "failed"
    assert agent.chat_system.turn_persistence.committed == []
    router.ok = True
    _reply(fake, sid)
    await agent.deploy()                                       # finish: the result line says so
    assert "1 notify_adam message(s) failed to post" in router.sent[-1][2]


async def test_a_task_turn_followed_by_a_chat_turn_is_still_finished(fake, tmp_path):
    """A chat message sent after the task turn ended but before the next tick
    starts a turn of its own; the task turn must still be checked and recorded."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell(check_passes=True)
    agent, router = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _reply(fake, sid, "task done")
    fake.add(sid, "user", [{"type": "text", "text": "User: hi"}])
    _reply(fake, sid, "hello")

    await agent.deploy()
    (row,) = [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.ATTEMPT_ACTION]
    assert row["outcome"] == "pass"
    assert json.loads(row["outcome_payload"])["reply"] == "task done"   # its own reply, not the chat's
    assert len(_auto_messages(fake, sid)) == 1                 # passed: no restart of the attempt


async def test_a_closed_task_turn_is_not_running_even_if_its_last_step_never_completed(fake, tmp_path):
    _task(tmp_path, "01-a")
    _task(tmp_path, "02-b")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path)
    await agent.deploy()                                       # starts 01-a
    sid = _session(fake, "01-a")
    fake.add(sid, "assistant", [{"type": "text", "text": "half"}], time={"created": 1})   # never completed
    start = _auto_messages(fake, sid)[0]["parts"][0]
    start["metadata"][AUTO]["result"] = "aborted"
    msgs = fake.messages[sid]
    assert not opencode.auto_turn_running(msgs)                # a chat message is an ordinary turn
    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 2                 # the queue moves on


async def test_the_loop_guard_holds_the_workspace_lock_until_the_nudge_is_in(fake, tmp_path, monkeypatch):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path, stall_seconds=0)
    await agent.deploy()
    sid = _session(fake, "01-a")
    fake.busy.add(sid)
    _tool_step(fake, sid)
    seen = []
    real_prompt = agent._prompt

    async def prompt(*a, **k):
        seen.append(opencode.workspace_lock(agent.directory).locked())
        await real_prompt(*a, **k)
    monkeypatch.setattr(agent, "_prompt", prompt)
    await agent.deploy()                                       # notes progress
    agent._progress = (agent._progress[0], 0.0)                # long ago
    await agent.deploy()                                       # stalled: abort + nudge
    assert seen == [True]


def test_a_long_check_output_still_stores_valid_json(tmp_path):
    agent, _ = _agent(tmp_path)
    detail = {"reply": "→ ✓ " * 300, "check_tail": "line\n" * 1000 + "FAIL: the end"}
    fitted = agent._fit_payload(detail)
    stored = agent._serialize_payload(fitted)
    assert len(stored) <= agent.MAX_PAYLOAD_CHARS
    assert json.loads(stored)["check_tail"].endswith("FAIL: the end")   # the end says what failed


async def test_no_task_starts_while_a_chat_turn_runs(fake, tmp_path):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path)
    await agent.deploy()                                       # creates the session, starts 01-a
    _reply(fake, _session(fake, "01-a"))
    await agent.deploy()                                       # 01-a passes
    _task(tmp_path, "02-b")
    fake.busy.add(_session(fake))                              # a chat turn is running in codr's session
    await agent.deploy()
    assert _started(fake) == ["01-a"]


async def test_start_tasks_false_only_watches(fake, tmp_path):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path, start_tasks=False)
    await agent.deploy()
    assert not _all_auto(fake)


async def test_changed_workspace_config_reloads_the_instance_when_idle(fake, tmp_path):
    fake.shell_output = lambda s: "__DERPR_CHANGED=1\n" if "DERPR_EOF_0" in s else _shell()(s)
    agent, _ = _agent(tmp_path)
    await agent.deploy()
    disposes = [c for c in fake.calls if c[1] == "/instance/dispose"]
    assert disposes and disposes[0][2] == f"{ROOT}/codr"


@pytest.mark.parametrize("bad", ["", "__DERPR_CHANGED=\n"])
async def test_a_failed_workspace_sync_raises(fake, tmp_path, bad):
    fake.shell_output = lambda s: bad
    agent, _ = _agent(tmp_path)
    with pytest.raises(RuntimeError, match="workspace setup failed"):
        await agent.deploy()


# --- DP-488: ticket header, queue order --------------------------------------


def test_a_ticket_header_is_parsed_and_hidden_from_codr(tmp_path):
    _task(tmp_path, "CD-007", text="title: notes auth\nproject: notes\ndepends_on: CD-005, CD-006\n"
                                   "max_attempts: 4\n\n## Spec\nAdd logins.")
    (task,) = load_tasks(tmp_path, 3)
    assert (task.title, task.project, task.depends_on, task.max_attempts) == (
        "notes auth", "notes", ("CD-005", "CD-006"), 4)
    assert task.text == "## Spec\nAdd logins."
    assert (task.project_dir, task.worktree, task.branch) == ("projects/notes", "worktrees/CD-007", "ticket/CD-007")


def test_a_ticket_without_a_header_is_its_own_project(tmp_path):
    _task(tmp_path, "CD-001", text="Note: this first line is text, not a header.\nBuild it.")
    (task,) = load_tasks(tmp_path, 3)
    assert task.text.startswith("Note: this first line")
    assert (task.project, task.project_name, task.depends_on) == ("", "cd-001", ())


@pytest.mark.parametrize("text, error", [
    ("priority: high\n\nBuild it.", "unknown header key(s): priority"),
    ("project: Notes_App\n\nBuild it.", "project name 'Notes_App'"),
    ("max_attempts: 0\n\nBuild it.", "`max_attempts:` must be"),
    ("title: a\ntitle: b\n\nBuild it.", "appears twice"),
    ("depends_on: t\n\nBuild it.", "cannot depend on itself"),
    ("max_seconds: 0\n\nBuild it.", "must be a whole number of at least 1"),
    ("max_seconds: -5\n\nBuild it.", "must be a whole number of at least 1"),
    ("max_seconds: abc\n\nBuild it.", "must be a whole number of at least 1"),
])
def test_a_bad_header_skips_the_ticket_with_the_reason(tmp_path, text, error):
    _task(tmp_path, "t", text=text)
    tasks, errors = codr_agent.load_tickets(tmp_path, 3)
    assert tasks == [] and error in errors["t"]


def test_a_folder_name_that_cannot_be_a_branch_is_skipped(tmp_path):
    _task(tmp_path, "a..b")
    assert "git branch name" in codr_agent.load_tickets(tmp_path, 3)[1]["a..b"]


def _states(deps, outcomes, attempts=2):
    tasks = [codr_agent.CodrTask(t, "", "", attempts, depends_on=d) for t, d in deps.items()]
    return {t: s[0] for t, s in codr_agent.queue_states(tasks, outcomes).items()}


def test_queue_states_follow_the_dependencies():
    deps = {"a": (), "b": ("a",), "c": ("b",), "d": ("x",), "e": ("f",), "f": ("e",)}
    assert _states(deps, {}) == {"a": "open", "b": "waiting", "c": "waiting", "d": "held",
                                 "e": "blocked", "f": "blocked"}
    assert _states(deps, {"a": ["fail", "pass"]})["b"] == "open"
    failed = _states(deps, {"a": ["fail", "aborted"]})
    assert (failed["a"], failed["b"], failed["c"]) == ("failed", "blocked", "blocked")
    timed_out = _states(deps, {"a": ["timed_out"]}, attempts=3)
    assert (timed_out["a"], timed_out["b"], timed_out["c"]) == ("failed", "blocked", "blocked")
    stuck = _states(deps, {"a": ["stuck"]}, attempts=3)
    assert (stuck["a"], stuck["b"], stuck["c"]) == ("failed", "blocked", "blocked")


def test_a_dependency_that_passed_and_left_the_queue_still_counts():
    """stagr accepts an attempted ticket as a dependency even once its folder is gone."""
    deps = {"b": ("a",)}
    assert _states(deps, {"a": ["fail", "pass"]}) == {"b": "open"}
    assert _states(deps, {"a": ["fail"]}) == {"b": "held"}


def _started(fake):
    return [m["parts"][0]["metadata"][AUTO]["task"] for m in _all_auto(fake)]


async def test_a_bad_header_is_posted_once_and_the_queue_moves_on(fake, tmp_path):
    _task(tmp_path, "01-a", text="priority: high\n\nBuild it.")
    _task(tmp_path, "02-b")
    fake.shell_output = _shell(check_passes=False)
    agent, router = _agent(tmp_path)
    await agent.deploy()
    assert _started(fake) == ["02-b"]
    _reply(fake, _session(fake, "02-b"))
    await agent.deploy()                                       # 02-b fails, its result is posted
    await agent.deploy()                                       # 02-b attempt 2 starts
    notices = [b for _, _, b in router.sent if "01-a" in b]
    assert notices == ["codr ticket `01-a`: skipped: unknown header key(s): priority "
                       "(known: title, project, depends_on, max_attempts, max_seconds, reopened)"]


async def test_a_ticket_whose_dependency_failed_is_blocked_posted_once_and_never_started(fake, tmp_path):
    _task(tmp_path, "01-a", text="max_attempts: 1\nBuild it.")
    _task(tmp_path, "02-b", text="depends_on: 01-a\n\nBuild on it.")
    _task(tmp_path, "03-c")
    fake.shell_output = _shell(check_passes=False)
    agent, router = _agent(tmp_path)
    await agent.deploy()                                       # starts 01-a
    _reply(fake, _session(fake, "01-a"))
    await agent.deploy()                                       # 01-a fails for good
    await agent.deploy()                                       # 02-b blocked; 03-c starts
    await agent.deploy()
    assert _started(fake) == ["01-a", "03-c"]
    assert [b for _, _, b in router.sent if "02-b" in b] == [
        "codr ticket `02-b`: blocked: it depends on `01-a`, which failed for good"]


async def test_a_dependent_ticket_starts_only_after_its_dependency_passed(fake, tmp_path):
    _task(tmp_path, "01-b", text="depends_on: 02-a\n\nBuild on it.")
    _task(tmp_path, "02-a")
    fake.shell_output = _shell(check_passes=True)
    agent, router = _agent(tmp_path)
    await agent.deploy()
    assert _started(fake) == ["02-a"]
    _reply(fake, _session(fake, "02-a"))
    await agent.deploy()                                       # 02-a passes and merges
    assert "merged into `02-a` main" in router.sent[-1][2]
    await agent.deploy()
    assert _started(fake) == ["02-a", "01-b"]


async def test_a_merge_conflict_fails_the_attempt_and_the_retry_says_to_merge_main(fake, tmp_path):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell(merge="__DERPR_MAIN=main\n__DERPR_CONFLICT\napp.py\ntest_app.py\n")
    agent, router = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _reply(fake, sid)
    await agent.deploy()                                       # check passes, merge conflicts
    (row,) = [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.ATTEMPT_ACTION]
    detail = json.loads(row["outcome_payload"])
    assert row["outcome"] == "fail" and detail["merge_conflict"] is True
    assert detail["check_tail"] == "merging into `main` conflicted in:\napp.py\ntest_app.py"
    notes = [s for _, s in fake.scripts if "__DERPR_NOTED" in s]
    assert "- attempt 1: fail: merging into `main` conflicted in:" in notes[-1]
    await agent.deploy()                                       # the retry
    retry = _auto_messages(fake, sid)[1]["parts"][0]["text"]
    assert "Merge `main` into your branch in `worktrees/01-a/`" in retry and "test_app.py" in retry


async def test_a_pass_notes_the_merge_commit_in_the_ticket_file(fake, tmp_path):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path)
    await agent.deploy()
    _reply(fake, _session(fake, "01-a"))
    await agent.deploy()
    (note,) = [s for _, s in fake.scripts if "__DERPR_NOTED" in s]
    assert "- attempt 1: pass, merged into `main` as abc1234" in note
    assert "memory/tickets/01-a.md" in note


# --- DP-488: the scripts against a real bash and git ---------------------------


def _git(cwd, *args):
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    return done.stdout.strip()


def _commit_all(cwd, message):
    _git(cwd, "add", "-A")
    _git(cwd, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", message)


def _run(work, script):
    return real_bash(work)(script)


async def test_a_ticket_gets_a_project_a_worktree_and_a_memory_record(fake, tmp_path):
    _task(tmp_path / "q", "01-a", text="title: first\nproject: notes\n\nBuild app.py.", seed={"README": "seed\n"})
    (task,) = load_tasks(tmp_path / "q", 3)
    work = tmp_path / "work"
    work.mkdir()
    fake.shell_output = real_bash(work)
    await _prepare(task, work)
    proj, wt = work / "projects/notes", work / "worktrees/01-a"
    assert _git(proj, "symbolic-ref", "--short", "HEAD") == "main"
    assert _git(proj, "log", "--format=%s") == "DERPR: start notes"
    assert _git(proj, "ls-files") == ".gitignore"             # the first commit ignores caches
    assert _git(wt, "rev-parse", "--abbrev-ref", "HEAD") == "ticket/01-a"
    assert (wt / "README").read_text() == "seed\n"
    record = (work / "memory/tickets/01-a.md").read_text()
    assert record.startswith("# 01-a: first\n") and "Build app.py." in record
    assert "title:" not in record                              # the header stays hidden
    assert _git(work / "memory", "status", "--porcelain") == ""        # all committed

    # Check -> merge: leftovers committed, merged with a merge commit, worktree gone, branch kept.
    (wt / "app.py").write_text("print('hi')\n")
    (wt / "__pycache__").mkdir()
    (wt / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"x")
    (wt / "notes.db").write_bytes(b"x")                        # left by the check
    check =codr_agent.CodrTask("01-a", "", "test -f app.py && echo in-the-worktree", 1, project="notes")
    assert parse_check(_run(work, codr_agent.check_script(check, 30))) == (True, "in-the-worktree\n")
    merged, main, problem = codr_agent.parse_merge(_run(work, codr_agent.merge_script(task)))
    assert (main, problem) == ("main", "") and merged
    assert (proj / "app.py").read_text() == "print('hi')\n"
    assert _git(proj, "log", "-1", "--format=%s") == "01-a: merge ticket/01-a"
    assert len(_git(proj, "log", "-1", "--format=%p").split()) == 2          # a merge commit
    assert "01-a: uncommitted at check pass" in _git(proj, "log", "--format=%s")
    assert _git(proj, "ls-files").split() == [".gitignore", "README", "app.py"]   # no caches, no db
    assert not wt.exists() and _git(proj, "branch", "--list", "ticket/01-a")

    # A ticket depending on it is cut from the new main.
    _task(tmp_path / "q", "02-b", text="project: notes\ndepends_on: 01-a\n\nExtend it.")
    task2 = next(t for t in load_tasks(tmp_path / "q", 3) if t.id == "02-b")
    await _prepare(task2, work)
    assert (work / "worktrees/02-b/app.py").read_text() == "print('hi')\n"

    out = _run(work, codr_agent.ticket_note_script("01-a", "- attempt 1: pass, merged into `main` as x"))
    assert "__DERPR_NOTED" in out
    assert (work / "memory/tickets/01-a.md").read_text().endswith("- attempt 1: pass, merged into `main` as x\n")
    assert _git(work / "memory", "status", "--porcelain") == ""


async def test_a_conflicting_merge_is_aborted_and_the_worktree_stays(fake, tmp_path):
    _task(tmp_path / "q", "01-a", text="project: p\n\nx")
    (task,) = load_tasks(tmp_path / "q", 3)
    work = tmp_path / "work"
    work.mkdir()
    fake.shell_output = real_bash(work)
    await _prepare(task, work)
    proj, wt = work / "projects/p", work / "worktrees/01-a"
    (proj / "app.py").write_text("main side\n")
    _commit_all(proj, "main moved on")
    (wt / "app.py").write_text("ticket side\n")
    merged, main, problem = codr_agent.parse_merge(_run(work, codr_agent.merge_script(task)))
    assert merged is None and problem == "merging into `main` conflicted in:\napp.py"
    assert wt.is_dir() and (proj / "app.py").read_text() == "main side\n"
    assert _git(proj, "status", "--porcelain") == ""           # merge aborted, main clean


async def test_an_existing_repo_keeps_its_branch_and_old_task_files_move_in(fake, tmp_path):
    _task(tmp_path / "q", "04-x", text="project: shop\n\nx", seed={"a.py": "seed a\n", "b.py": "seed b\n"})
    (task,) = load_tasks(tmp_path / "q", 3)
    work = tmp_path / "work"
    proj = work / "projects/shop"
    proj.mkdir(parents=True)
    _git(proj, "init", "-q", "-b", "master")
    (proj / "lib.py").write_text("lib\n")
    _commit_all(proj, "imported")
    (work / "tasks/04-x").mkdir(parents=True)                  # pre-DP-488 layout, in flight
    (work / "tasks/04-x/a.py").write_text("codr's work\n")
    fake.shell_output = real_bash(work)
    await _prepare(task, work)
    wt = work / "worktrees/04-x"
    assert _git(proj, "log", "--format=%s") == "imported"      # no DERPR commit in a repo with history
    assert (wt / "lib.py").read_text() == "lib\n"
    assert (wt / "a.py").read_text() == "codr's work\n"       # old work wins over the seed
    assert (wt / "b.py").read_text() == "seed b\n"
    merged, main, _ = codr_agent.parse_merge(_run(work, codr_agent.merge_script(task)))
    assert main == "master" and merged


def test_the_memory_skeleton_never_touches_codrs_notes(tmp_path):
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory/MEMORY.md").write_text("codr's index\n")
    assert "__DERPR_MEMORY_READY" in _run(tmp_path, codr_agent.memory_skeleton_script())
    assert (tmp_path / "memory/MEMORY.md").read_text() == "codr's index\n"
    assert (tmp_path / "memory/tickets/_overview.md").is_file()
    assert _git(tmp_path / "memory", "log", "--format=%s").splitlines() == [
        "DERPR: add projects/_overview.md", "DERPR: add tickets/_overview.md"]
    assert _git(tmp_path / "memory", "status", "--porcelain") == "?? MEMORY.md"   # codr's, left to codr
    _run(tmp_path, codr_agent.memory_skeleton_script())       # idempotent
    assert len(_git(tmp_path / "memory", "log", "--format=%s").splitlines()) == 2


def test_the_shipped_battery_loads_and_04_builds_on_03():
    tasks, errors = codr_agent.load_tickets(codr_agent.global_config.CONFIG_DIR / "codr_tasks", 3)
    assert errors == {}
    by_id = {t.id: t for t in tasks}
    assert by_id["04-notes-auth"].depends_on == ("03-notes-api",)
    assert by_id["03-notes-api"].project_name == by_id["04-notes-auth"].project_name == "notes"
    assert "ticket/03-notes-api" in by_id["04-notes-auth"].check


async def test_a_ticket_that_cannot_be_prepared_is_posted_once_and_not_started(fake, tmp_path):
    _task(tmp_path, "01-a")
    ok = _shell()
    fake.shell_output = lambda s: "projects/01-a exists but is not a git repo\n" if "TICKET_READY" in s else ok(s)
    agent, router = _agent(tmp_path)
    await agent.deploy()
    await agent.deploy()
    assert not _all_auto(fake)
    assert [b for _, _, b in router.sent] == [
        "codr ticket `01-a`: could not start: codr: preparing ticket 01-a failed: "
        "projects/01-a exists but is not a git repo\n"]


def test_the_reader_round_trips_what_stagr_writes(tmp_path):
    """DP-489 writes TASK.md with `codr_ticket.render_task_md`; this side parses it."""
    from src.stagr.codr_ticket import render_task_md
    text = render_task_md(title="notes auth", project="notes", depends_on=["CD-001", "CD-002"], max_attempts=4,
                          max_seconds=1800,
                          spec="Add logins.", plan="Extend app.py.", packages="none")
    _task(tmp_path, "CD-003", text=text)
    (tmp_path / ".last-ticket-number").write_text("3\n")        # stagr's high-water mark: not a ticket
    tasks, errors = codr_agent.load_tickets(tmp_path, 3)
    assert errors == {}
    (task,) = tasks
    assert (task.title, task.project, task.depends_on, task.max_attempts, task.max_seconds) == (
        "notes auth", "notes", ("CD-001", "CD-002"), 4, 1800)
    assert task.text == "## Spec\n\nAdd logins.\n\n## Plan\n\nExtend app.py.\n\n## Packages\n\nnone"


async def test_task_max_seconds_overrides_agent_config(fake, tmp_path):
    """DP-482: max_seconds on a task overrides max_turn_seconds on the agent."""
    _task(tmp_path, "01-a", text="max_seconds: 10\n\nBuild it.")
    _task(tmp_path, "02-b", text="Build it.")
    tasks, errors = codr_agent.load_tickets(tmp_path, 3)
    assert errors == {}
    assert tasks[0].max_seconds == 10
    assert tasks[1].max_seconds is None

    fake.shell_output = _shell()
    agent, router = _agent(tmp_path, max_turn_seconds=604800, min_turn_seconds=0)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _tool_step(fake, sid)

    # Started 15s ago: past task's 10s max_seconds, well under agent's 604800s
    auto_msg = _auto_messages(fake, sid)[0]
    auto_part = agent._auto_part(auto_msg)
    assert auto_part["metadata"][AUTO]["max_seconds"] == 10
    auto_part["metadata"][AUTO]["started"] = time.time() - 15

    await agent.deploy()
    assert agent.memory_manager.rows[0]["outcome"] == "timed_out"
    assert "ran past 10 s" in router.sent[-1][2]


async def test_task_max_seconds_below_the_floor_is_raised(fake, tmp_path):
    """DP-530: a ticket's max_seconds cannot cut an attempt below min_turn_seconds."""
    _task(tmp_path, "01-a", text="max_seconds: 10\n\nBuild it.")
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path, max_turn_seconds=604800, min_turn_seconds=100)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _tool_step(fake, sid)
    auto_part = agent._auto_part(_auto_messages(fake, sid)[0])

    auto_part["metadata"][AUTO]["started"] = time.time() - 50     # past 10, under the floor
    await agent.deploy()
    assert agent.memory_manager.rows == []

    auto_part["metadata"][AUTO]["started"] = time.time() - 150    # past the floor
    await agent.deploy()
    assert agent.memory_manager.rows[0]["outcome"] == "timed_out"
    assert "ran past 100 s" in router.sent[-1][2]


def test_max_seconds_single_line_legacy_header(tmp_path):
    """DP-482: single-line legacy form max_seconds: N works as header."""
    _task(tmp_path, "CD-001", text="max_seconds: 10\nBuild it.")
    tasks, errors = codr_agent.load_tickets(tmp_path, 3)
    assert errors == {}
    assert tasks[0].max_seconds == 10
    assert tasks[0].text == "Build it."


def test_a_reopen_forgives_one_ending_and_adds_one_attempt():
    """DP-531: `reopened: N` in the header (stagr's retry_codr_ticket)."""
    assert not codr_agent._task_failed(["timed_out"], 3, 1)
    assert codr_agent._task_failed(["timed_out", "stuck"], 3, 1)
    assert not codr_agent._task_failed(["timed_out", "stuck"], 3, 2)
    assert not codr_agent._task_failed(["fail", "fail"], 2, 1)
    assert codr_agent._task_failed(["fail", "fail", "fail"], 2, 1)
    assert not codr_agent._task_failed(["timed_out", "pass"], 1, 1)


async def test_a_reopened_ticket_carries_on_in_its_session(fake, tmp_path):
    """DP-531: after a timeout, a reopen starts one more attempt in the same
    ticket session, and its prompt says the branch's work is kept."""
    _task(tmp_path, "01-a", text="max_seconds: 10\n\nBuild it.")
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path, max_turn_seconds=604800, min_turn_seconds=0)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _tool_step(fake, sid)
    agent._auto_part(_auto_messages(fake, sid)[0])["metadata"][AUTO]["started"] = time.time() - 15
    await agent.deploy()
    assert agent.memory_manager.rows[0]["outcome"] == "timed_out"
    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 1          # failed for good: nothing starts

    task_md = tmp_path / "01-a" / "TASK.md"
    task_md.write_text("max_seconds: 10\nreopened: 1\n\nBuild it.", encoding="utf-8")
    await agent.deploy()
    starts = _auto_messages(fake, sid)
    assert len(starts) == 2
    meta = starts[1]["parts"][0]["metadata"][AUTO]
    assert meta["attempt"] == 2
    text = starts[1]["parts"][0]["text"]
    assert "attempt 2 of 4" in text and "reopened this ticket" in text and "`ticket/01-a`" in text


def test_task_failed_helper_is_standalone_safe():
    assert not codr_agent._task_failed(["pass"], 1)
    assert not codr_agent._task_failed(["fail", "pass"], 2)
    assert codr_agent._task_failed(["fail"], 1)
    assert codr_agent._task_failed(["fail", "fail"], 2)
    assert codr_agent._task_failed(["timed_out"], 3)
    assert codr_agent._task_failed(["stuck"], 3)


async def test_a_removed_ticket_stuck_in_loop_is_recorded_as_aborted(fake, tmp_path):
    """If the ticket folder is deleted while running, second strike records aborted."""
    import shutil
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "01-a")
    for _ in range(3):
        _tool_step(fake, sid)
    await agent.deploy()
    shutil.rmtree(tmp_path / "01-a")
    for _ in range(3):
        _tool_step(fake, sid, inp={"command": "cat x"})
    await agent.deploy()
    assert _auto_messages(fake, sid)[1]["parts"][0]["metadata"][AUTO]["result"] == "aborted"
    (row,) = agent.memory_manager.rows
    assert row["outcome"] == "aborted"
    assert "**ABORTED**" in router.sent[-1][2]


# --- DP-484: a session and a channel per ticket --------------------------------


def _context_shell(files):
    """`_shell`, plus codr's memory files for the ticket's first prompt."""
    base = _shell(check_passes=False)

    def run(script):
        if "__DERPR_FILE=" in script:
            return "".join(f"__DERPR_FILE={p}\n{body}\n__DERPR_FILE_END\n" for p, body in files.items())
        return base(script)
    return run


async def test_a_tickets_first_prompt_carries_codrs_memory_index_and_a_retry_does_not(fake, tmp_path):
    _task(tmp_path, "CD-001", text="title: csv\nproject: tools\n\nBuild csvstats.")
    fake.shell_output = _context_shell({"memory/MEMORY.md": "# Index\n- tickets/: one file per ticket",
                                        "memory/projects/tools.md": "tools: python, no deps"})
    agent, _ = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "CD-001")
    first = _auto_messages(fake, sid)[0]["parts"][0]["text"]
    assert "`memory/MEMORY.md`:\n```\n# Index\n- tickets/: one file per ticket\n```" in first
    assert "tools: python, no deps" in first and "memory/tickets/_overview.md`:" not in first
    context_reads = [s for _, s in fake.scripts if "__DERPR_FILE=" in s]
    assert "memory/projects/tools.md" in context_reads[0]
    _reply(fake, sid)
    await agent.deploy()                                       # fails
    await agent.deploy()                                       # the retry, same session
    retry = _auto_messages(fake, sid)[1]["parts"][0]["text"]
    assert "attempt 2 of 3" in retry and "# Index" not in retry
    assert len([s for _, s in fake.scripts if "__DERPR_FILE=" in s]) == 1


async def test_a_tickets_channel_holds_its_transcript_and_each_attempts_result(fake, tmp_path):
    _task(tmp_path, "CD-001", text="max_attempts: 1\n\nBuild it.")
    fake.shell_output = _shell(check_passes=False)
    agent, router = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "CD-001")
    fake.add(sid, "assistant", [{"type": "tool", "callID": "c1", "tool": "notify_adam",
                                 "state": {"status": "completed", "input": {"message": "halfway"}}}],
             time={"created": 1, "completed": 2}, finish="tool-calls")
    await agent.deploy()                                       # watched: relayed, mirrored
    assert router.sent[-1][2] == "codr [CD-001]: halfway"      # from a ticket: prefixed
    rows = agent.memory_manager.channel("task:CD-001")
    assert [(r["author_role"], r["author_name"]) for r in rows] == [("user", "DERPR"), ("assistant", "codr")]
    assert "Build it." in rows[0]["content"]
    assert json.loads(rows[1]["tool_context"])[0]["tool_calls"][0]["name"] == "notify_adam"

    _reply(fake, sid, "gave up")
    await agent.deploy()                                       # finished: its last step, then the result
    rows = agent.memory_manager.channel("task:CD-001")
    assert rows[1]["content"] == "gave up"
    note = rows[-1]
    assert (note["author_role"], note["author_name"]) == ("assistant", "DERPR")
    assert "attempt 1/1: **FAIL**" in note["content"] and "FAIL: csvstats.py missing" in note["content"]
    assert note["platform_message_id"] == "codr-attempt:CD-001:1"


async def test_a_restarted_agent_finds_the_running_ticket_in_its_own_session(fake, tmp_path):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path)
    await agent.deploy()
    _reply(fake, _session(fake, "01-a"))
    restarted, router = _agent(tmp_path)
    restarted.memory_manager.rows = agent.memory_manager.rows
    await restarted.deploy()
    assert "`01-a` attempt 1/3: **PASS**" in router.sent[-1][2]


async def test_a_chat_turn_in_codrs_own_session_never_sees_a_ticket(fake, tmp_path):
    """Discord talks to `derpr:codr`; a ticket's turn runs in its own session."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path)
    await agent.deploy()
    own, ticket = _session(fake), _session(fake, "01-a")
    assert own != ticket and not fake.messages[own]
    assert opencode.auto_turn_running(fake.messages[ticket])


async def test_a_settled_session_is_not_read_again_until_it_changes(fake, tmp_path):
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path)
    await agent.deploy()
    reads = lambda: len([c for c in fake.calls if c[0] == "GET" and c[1].endswith("/message")])  # noqa: E731
    before = reads()
    await agent.deploy()
    assert reads() == before                                   # idle, unchanged: skipped
    sid = _session(fake)
    fake.add(sid, "assistant", [{"type": "tool", "tool": "notify_adam",
                                 "state": {"status": "completed", "input": {"message": "hi"}}}],
             time={"created": 1, "completed": 2}, finish="tool-calls")
    await agent.deploy()                                       # changed: read, relayed
    assert [b for _, _, b in router.sent] == ["codr: hi"]


async def test_a_removed_tickets_aborted_turn_is_still_recorded(fake, tmp_path):
    """Delete the folder, then abort the turn: the next tick records it."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "01-a")
    (tmp_path / "01-a" / "TASK.md").unlink()
    fake.add(sid, "assistant", [{"type": "text", "text": "partial"}],
             time={"created": 1, "completed": 2}, finish="stop", error={"name": "MessageAbortedError"})
    await agent.deploy()
    assert "**ABORTED**" in router.sent[-1][2] and "no longer in the queue" in router.sent[-1][2]


def test_codr_names_itself_to_the_inference_router():
    """DP-499: the router's status, and the portal's per-server rows, say a job is codr's."""
    config = json.loads(workspace_files({**codr_agent.DEFAULTS})[".opencode/opencode.json"])
    headers = config["provider"]["kcpp-pool"]["options"]["headers"]
    assert headers == {"X-Inference-Requester": "codr"}


# --- DP-517: a context compaction inside a task turn ----------------------------


def _compaction(fake, sid):
    """What opencode 1.19.3 writes when it compacts a running turn (shapes
    copied from CD-028's session on the live box): a user message holding a
    `compaction` part, the summary, and a synthetic "continue" user message."""
    fake.add(sid, "user", [{"type": "compaction", "auto": True, "overflow": False}],
             time={"created": 1}, summary={"diffs": []})
    fake.add(sid, "assistant", [{"type": "text", "text": "## Objective\n- Deliver the ticket"}],
             time={"created": 1, "completed": 2}, mode="compaction", agent="compaction",
             summary=True, finish="stop")
    fake.add(sid, "user", [{"type": "text", "synthetic": True, "metadata": {"compaction_continue": True},
                            "text": "Continue if you have next steps, or stop and ask for clarification "
                                    "if you are unsure how to proceed."}], time={"created": 2})


def test_compaction_messages_are_inside_the_turn():
    msgs = [{"info": {"role": "user"}, "parts": [{"type": "text", "text": "go",
                                                  "metadata": {AUTO: {"task": "01-a", "attempt": 1}}}]},
            {"info": {"role": "assistant", "time": {"completed": 2}, "finish": "tool-calls"}, "parts": []}]
    _compaction(SimpleNamespace(add=lambda sid, role, parts, **info: msgs.append(
        {"info": {"role": role, **info}, "parts": parts})), "s")
    assert opencode.current_turn_start(msgs) == 0
    assert opencode.turn_end(msgs, 0) == len(msgs)
    assert not opencode.turn_finished(msgs, 0)            # the summary is not the turn's reply
    assert opencode.open_task_turn(msgs) == 0 and opencode.auto_turn_running(msgs)


@pytest.mark.parametrize("finish", ["unknown", None, "stop"])
def test_a_turn_caught_mid_compaction_is_not_finished_whatever_its_last_step_says(finish):
    """An overflow can end the step before a compaction on an error or an
    unknown finish; while the compaction runs, the turn is not over."""
    msgs = [{"info": {"role": "user"}, "parts": [{"type": "text", "text": "go",
                                                  "metadata": {AUTO: {"task": "01-a", "attempt": 1}}}]},
            {"info": {"role": "assistant", "time": {"completed": 2}, "finish": finish}, "parts": []},
            {"info": {"role": "user"}, "parts": [{"type": "compaction", "auto": True}]},
            {"info": {"role": "assistant", "time": {"created": 3}, "summary": True, "mode": "compaction"},
             "parts": []}]
    assert not opencode.turn_finished(msgs, 0)
    msgs.append({"info": {"role": "user"}, "parts": [{"type": "text", "text": "Continue",
                                                      "metadata": {"compaction_continue": True}}]})
    assert not opencode.turn_finished(msgs, 0)
    msgs.append({"info": {"role": "assistant", "time": {"completed": 5}, "finish": "stop"}, "parts": []})
    assert opencode.turn_finished(msgs, 0)                     # codr's own reply after it


async def test_a_compaction_mid_turn_does_not_end_the_attempt(fake, tmp_path):
    """DP-517: CD-028's three attempts were each checked and failed minutes
    after a compaction, while codr went on working for up to half an hour."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell(check_passes=True)
    agent, router = _agent(tmp_path)
    await agent.deploy()                                       # start
    sid = _session(fake, "01-a")
    _tool_step(fake, sid)
    _compaction(fake, sid)
    _tool_step(fake, sid, inp={"command": "pytest"})

    await agent.deploy()                                       # still working: nothing checked
    assert not [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.ATTEMPT_ACTION]
    assert not any("__DERPR_EXIT=" in s for _, s in fake.scripts)

    _reply(fake, sid, "all done")
    await agent.deploy()
    (row,) = [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.ATTEMPT_ACTION]
    assert row["outcome"] == "pass"
    assert json.loads(row["outcome_payload"])["reply"] == "all done"   # codr's reply, not the summary
    assert len(_auto_messages(fake, sid)) == 1


async def test_a_compaction_that_pushed_the_start_out_of_the_window_is_still_found(fake, tmp_path):
    """Before DP-517 the compaction's user messages kept the turn's real start
    out of the 50-message window, so the agent lost the turn and started the
    attempt again on top of it (CD-004, -007, -024, -025)."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell(check_passes=True)
    agent, _ = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _compaction(fake, sid)
    for i in range(60):
        _tool_step(fake, sid, inp={"command": f"step {i}"})

    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 1                 # not started a second time
    assert not [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.ATTEMPT_ACTION]


# --- DP-518: a model server outage is not an attempt ---------------------------

# What opencode 1.19.3 writes on the assistant message once its own retries of
# a failed provider request are spent: the AI SDK's APICallError, here the
# :5001 router's 503 when no model server is up (shape read from opencode's
# bundle; `isRetryable` is true for 408/409/429/5xx and a failed connection).
OUTAGE = {"name": "APIError", "data": {
    "message": "Service Unavailable", "statusCode": 503, "isRetryable": True,
    "responseBody": '{"error": "no inference server is up"}'}}


@pytest.fixture
async def model_server():
    """The router's `GET /v1/models`: 200 while `up`, else 503 as it answers
    when no model server is up."""
    state = SimpleNamespace(up=False, calls=0)

    async def models(request):
        state.calls += 1
        if state.up:
            return web.json_response({"data": [{"id": "local"}]})
        return web.json_response({"error": "no inference server is up"}, status=503)
    app = web.Application()
    app.router.add_get("/v1/models", models)
    server = TestServer(app)
    await server.start_server()
    state.url = str(server.make_url("/v1"))
    yield state
    await server.close()


def _errored(fake, sid, error=OUTAGE):
    """A reply opencode ended on an error after its retries, as it records it."""
    fake.add(sid, "assistant", [{"type": "step-start"}], time={"created": 1, "completed": 2}, error=error)


async def test_an_outage_uses_no_attempt_and_codr_carries_on_when_the_server_answers(fake, tmp_path, model_server):
    _task(tmp_path, "01-a", text="max_attempts: 1\nBuild it.")
    fake.shell_output = _shell(check_passes=True)
    agent, router = _agent(tmp_path, pool_url=model_server.url)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _errored(fake, sid)

    await agent.deploy()                                       # the turn ended on the outage
    await agent.deploy()                                       # still down
    assert agent.memory_manager.rows == [], "no attempt recorded"
    assert not [s for _, s in fake.scripts if "__DERPR_EXIT=" in s], "no check ran"
    (note,) = [b for _, _, b in router.sent]
    assert "did not answer" in note and "Not counted" in note and "503" in note
    assert len(_auto_messages(fake, sid)) == 1, "nothing sent while the server is down"

    model_server.up = True
    await agent.deploy()                                       # back: carry on in the same session
    first, resumed = _auto_messages(fake, sid)
    assert first["parts"][0]["metadata"][AUTO]["result"] == "inference_down"
    meta = resumed["parts"][0]["metadata"][AUTO]
    assert (meta["task"], meta["attempt"], meta["nudges"]) == ("01-a", 1, 0)
    assert meta["started"] == first["parts"][0]["metadata"][AUTO]["started"] and 0 <= meta["paused"] < 60
    assert "carry on" in resumed["parts"][0]["text"].lower()

    _reply(fake, sid)
    await agent.deploy()
    (row,) = agent.memory_manager.rows                         # the one attempt, used once
    assert (row["outcome"], json.loads(row["action_payload"])["attempt"]) == ("pass", 1)


async def test_a_request_the_server_refuses_still_ends_the_attempt(fake, tmp_path, model_server):
    """A non-retryable APIError (a 400: context too long) is the server
    answering, not an outage: the check runs and the attempt counts, so a
    request that can never succeed cannot loop."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell(check_passes=False)
    agent, _ = _agent(tmp_path, pool_url=model_server.url)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _errored(fake, sid, {"name": "APIError",
                         "data": {"message": "context too long", "statusCode": 400, "isRetryable": False}})
    await agent.deploy()
    (row,) = agent.memory_manager.rows
    assert row["outcome"] == "fail" and "context too long" in json.loads(row["outcome_payload"])["turn_error"]
    assert model_server.calls == 0


async def test_a_stall_while_the_model_server_is_down_is_not_counted(fake, tmp_path, monkeypatch, model_server):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path, stall_seconds=100, pool_url=model_server.url)
    clock = [1000.0]
    monkeypatch.setattr(codr_agent.time, "monotonic", lambda: clock[0])
    await agent.deploy()
    sid = _session(fake, "01-a")
    fake.add(sid, "assistant", [{"type": "step-start"}], time={"created": 1})   # waiting on the model
    await agent.deploy()
    clock[0] += 150
    await agent.deploy()                                       # stalled, but the server is down
    assert len(_auto_messages(fake, sid)) == 1 and not [c for c in fake.calls if c[1].endswith("/abort")]

    model_server.up = True
    clock[0] += 150
    await agent.deploy()                                       # the server answers: codr's stall
    assert "nothing new for 100 s" in _auto_messages(fake, sid)[1]["parts"][0]["text"]


async def test_a_session_opencode_is_retrying_is_not_stalled(fake, tmp_path, monkeypatch):
    """opencode reports the session `retry`ing a failed request: no probe needed,
    the stall is the model server's."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path, stall_seconds=100)
    clock = [1000.0]
    monkeypatch.setattr(codr_agent.time, "monotonic", lambda: clock[0])
    await agent.deploy()
    sid = _session(fake, "01-a")
    _tool_step(fake, sid)
    await agent.deploy()
    clock[0] += 150
    fake.status[sid] = {"type": "retry", "attempt": 2, "message": "Service Unavailable", "next": 0}

    async def no_probe():
        raise AssertionError("a retrying session needs no probe")
    agent._model_server_up = no_probe
    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 1 and not [c for c in fake.calls if c[1].endswith("/abort")]


# --- DP-518: stagr's owed reply is asked for again --------------------------------


class _Owed:
    """The ConfirmationManager calls the codr agent makes, holding one owed
    `codr_ticket` continuation until a resume completes it."""

    def __init__(self, token="CD-001"):
        park = SimpleNamespace(token=token, key=("adam", "stagr"), kind="codr_ticket")
        self.owed = [SimpleNamespace(park=park)]

    def pending_of_kind(self, kind):
        return []

    def owed_of_kind(self, kind):
        return [d for d in self.owed if d.park.kind == kind]


async def test_an_owed_reply_is_asked_again_with_backoff_until_it_completes(fake, tmp_path, monkeypatch):
    from src.generation_events import DoneEvent
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path, start_tasks=False)
    owed = _Owed()
    agent.chat_system.confirmations = owed
    calls = []
    outcome = {"done": False}

    async def resume(fresh, *, kind, **settle):
        assert not fresh
        calls.append((tuple(settle["owed"]), kind))
        if outcome["done"]:
            owed.owed.clear()
            yield DoneEvent(text="CD-001 passed; queued CD-002.", response_type=ResponseType.LLM_GENERATION)
    agent.chat_system.stream_settle_deferrals = resume
    clock = [1000.0]
    monkeypatch.setattr(codr_agent.time, "monotonic", lambda: clock[0])

    async def tick():
        await agent.deploy()
        for run in list(agent._wake_runs):
            await run

    await tick()                                               # first try: the server is still down
    assert calls == [(("CD-001",), "codr_ticket")] and not router.sent
    await tick()                                               # backing off
    assert len(calls) == 1
    clock[0] += 31
    outcome["done"] = True
    await tick()
    assert len(calls) == 2
    assert router.sent[-1][2] == "stagr [CD-001]: CD-001 passed; queued CD-002."
    clock[0] += 1000
    await tick()                                               # nothing owed: never again
    assert len(calls) == 2


# --- DP-518 review ------------------------------------------------------------


async def test_an_outage_past_max_outage_seconds_ends_the_ticket(fake, tmp_path, model_server):
    """DERPR's probe runs from its own host, not codr's: if it never sees the
    server, the ticket ends rather than hold the whole queue for good."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path, pool_url=model_server.url, max_outage_seconds=0)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _errored(fake, sid)
    await agent.deploy()                                       # noted
    assert agent.memory_manager.rows == []
    await agent.deploy()                                       # past the limit, still down
    (row,) = [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.ATTEMPT_ACTION]
    assert row["outcome"] == "outage_timeout"
    assert "OUTAGE_TIMEOUT" in router.sent[-1][2] and "re-queue" in router.sent[-1][2]
    assert _auto_messages(fake, sid)[0]["parts"][0]["metadata"][AUTO]["result"] == "outage_timeout"
    assert codr_agent.queue_states(agent._tasks(), {"01-a": ["outage_timeout"]})["01-a"][0] == codr_agent.FAILED


async def test_time_waiting_on_a_dead_model_server_does_not_time_the_attempt_out(
        fake, tmp_path, monkeypatch, model_server):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path, max_turn_seconds=100, stall_seconds=10_000, pool_url=model_server.url)
    clock = [1000.0]
    monkeypatch.setattr(codr_agent.time, "monotonic", lambda: clock[0])
    await agent.deploy()
    sid = _session(fake, "01-a")
    start = _auto_messages(fake, sid)[0]["parts"][0]
    start["metadata"][AUTO]["started"] -= 200                  # past max_turn_seconds
    fake.add(sid, "assistant", [{"type": "step-start"}], time={"created": 1})   # waiting on the model
    await agent.deploy()
    clock[0] += 50
    await agent.deploy()                                       # still down: excused, the wait is paused time
    assert not [c for c in fake.calls if c[1].endswith("/abort")]
    assert _auto_messages(fake, sid)[0]["parts"][0]["metadata"][AUTO]["paused"] == 50
    assert not [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.ATTEMPT_ACTION]

    model_server.up = True
    await agent.deploy()                                       # the server answers: really out of time
    (row,) = [r for r in agent.memory_manager.rows if r["action_type"] == codr_agent.ATTEMPT_ACTION]
    assert row["outcome"] == "timed_out"


def _failed_compaction(fake, sid, error=OUTAGE):
    fake.add(sid, "user", [{"type": "compaction", "auto": True}], time={"created": 2})
    fake.add(sid, "assistant", [], time={"created": 3, "completed": 4}, mode="compaction", agent="compaction",
             summary=True, error=error)


async def test_an_outage_during_a_compaction_is_an_outage(fake, tmp_path, model_server):
    """The compaction's summary is the newest message, so the turn never read
    as finished and the stall guard counted the outage against codr."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell(check_passes=True)
    agent, router = _agent(tmp_path, pool_url=model_server.url)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _tool_step(fake, sid)
    _failed_compaction(fake, sid)
    await agent.deploy()
    assert agent.memory_manager.rows == [] and "Not counted" in router.sent[-1][2]
    model_server.up = True
    await agent.deploy()
    assert "carry on" in _auto_messages(fake, sid)[1]["parts"][0]["text"].lower()


async def test_a_compaction_refused_by_the_server_ends_the_attempt(fake, tmp_path, model_server):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell(check_passes=False)
    agent, _ = _agent(tmp_path, pool_url=model_server.url)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _tool_step(fake, sid)
    _failed_compaction(fake, sid, {"name": "APIError",
                                   "data": {"message": "context too long", "statusCode": 400, "isRetryable": False}})
    await agent.deploy()
    (row,) = agent.memory_manager.rows
    assert row["outcome"] == "fail" and "context too long" in json.loads(row["outcome_payload"])["turn_error"]


async def test_the_carry_on_waits_for_a_chat_turn_started_meanwhile(fake, tmp_path, model_server):
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path, pool_url=model_server.url)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _errored(fake, sid)
    await agent.deploy()                                       # noted
    model_server.up = True
    fake.status[sid] = {"type": "busy"}                        # a chat turn runs in the session
    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 1
    fake.status.pop(sid)
    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 2


class _Settle(_Owed):
    """`_Owed` plus what giving up calls, and pending parks of the same kind."""

    def __init__(self, token="CD-001", kind="codr_ticket", pending=()):
        super().__init__(token)
        self.owed[0].park.kind = kind
        self.pending = [SimpleNamespace(token=t, kind=kind, key=("adam", "stagr")) for t in pending]
        self.closed = []

    def pending_of_kind(self, kind):
        return [p for p in self.pending if p.kind == kind]

    def take_owed(self, token, kind):
        found = [d for d in self.owed if d.park.token == token]
        self.owed = [d for d in self.owed if d.park.token != token]
        return found[0] if found else None

    def close_continuations(self, decisions):
        self.closed += [d.park.token for d in decisions]


async def _wake_tick(agent):
    await agent.deploy()
    for run in list(agent._wake_runs):
        await run


async def test_an_owed_reply_that_keeps_failing_is_given_up_on_after_a_day(fake, tmp_path, monkeypatch):
    """A time limit, not a count: five tries on the backoff spanned under ten
    minutes, so any longer outage dropped the reply DP-518 exists to keep."""
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path, start_tasks=False)
    agent.chat_system.confirmations = settle = _Settle()
    calls = []

    async def resume(fresh, *, kind, **_):
        calls.append(kind)
        return
        yield  # pragma: no cover
    agent.chat_system.stream_settle_deferrals = resume
    clock = [1000.0]
    monkeypatch.setattr(codr_agent.time, "monotonic", lambda: clock[0])
    for _ in range(12):                                        # two hours of failed tries, 10 min apart
        await _wake_tick(agent)
        clock[0] += 601
    assert len(calls) == 12 and settle.closed == [] and not router.sent, "an outage is waited out"
    clock[0] += 86400
    await _wake_tick(agent)
    assert settle.closed == ["CD-001"] and settle.owed == []
    assert "kept failing for 24 h" in router.sent[-1][2]
    await _wake_tick(agent)
    assert len(calls) == 13, "never asked again"


async def test_an_owed_reply_survives_a_half_hour_outage(fake, tmp_path, monkeypatch):
    from src.generation_events import DoneEvent
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path, start_tasks=False)
    agent.chat_system.confirmations = settle = _Settle()
    clock = [1000.0]
    monkeypatch.setattr(codr_agent.time, "monotonic", lambda: clock[0])

    async def resume(fresh, *, kind, **_):
        if clock[0] >= 1000.0 + 1800:                          # the server is back
            settle.owed.clear()
            yield DoneEvent(text="queued CD-002.", response_type=ResponseType.LLM_GENERATION)
    agent.chat_system.stream_settle_deferrals = resume
    while not router.sent and clock[0] < 1000.0 + 7200:
        await _wake_tick(agent)
        clock[0] += 30
    assert router.sent and router.sent[-1][2] == "stagr [CD-001]: queued CD-002." and settle.closed == []


async def test_an_owed_reply_that_fails_for_good_is_posted_once(fake, tmp_path):
    from src.generation_events import ErrorEvent
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path, start_tasks=False)
    agent.chat_system.confirmations = settle = _Settle()

    async def resume(fresh, *, kind, **_):
        settle.owed.clear()                                    # ChatSystem closes a non-retryable failure
        yield ErrorEvent(message="context too long", retryable=False)
    agent.chat_system.stream_settle_deferrals = resume
    await _wake_tick(agent)
    await _wake_tick(agent)
    (post,) = [b for _, _, b in router.sent]
    assert "will not be asked again: context too long" in post


async def test_an_owed_reply_folds_into_a_new_result_for_the_same_conversation(fake, tmp_path):
    """One wake, one continuation: even an owed reply still backing off joins a
    turn its conversation runs anyway."""
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path, start_tasks=False)
    agent.chat_system.confirmations = _Settle("idle-old", kind="codr_idle", pending=["idle-new"])
    agent._resume_backoff["idle-old"] = (1, float("inf"))
    calls = []

    async def settle(fresh, *, kind, owed=(), note=None):
        calls.append((sorted(fresh), list(owed), kind))
        return
        yield  # pragma: no cover
    agent.chat_system.stream_settle_deferrals = settle
    await _wake_tick(agent)
    assert calls == [(["idle-new"], ["idle-old"], "codr_idle")]


def test_a_refused_request_is_permanent_and_an_outage_is_not():
    from src.llm_errors import LLMCommunicationError
    assert LLMCommunicationError("bad", status_code=400).permanent
    assert not any(LLMCommunicationError("x", status_code=c).permanent for c in (408, 409, 429, 500, 503))
    assert not LLMCommunicationError("Cannot connect").permanent


# --- DP-519: pause and resume a running codr ticket ---------------------------


def _add_child_session(fake, parent_sid, *, busy=True):
    """Add a child (`pool` subagent) session of `parent_sid` to FakeOpencode."""
    cid = f"ses_child_{next(fake._ids)}"
    parent = fake.sessions[parent_sid]
    fake.sessions[cid] = {
        "id": cid, "directory": parent["directory"], "parentID": parent_sid,
        "title": "pool subagent", "time": {"created": 1, "updated": next(fake._ids)},
    }
    fake.messages[cid] = []
    if busy:
        fake.busy.add(cid)
    return cid


async def test_pause_aborts_parent_and_child_and_survives_restart_without_check(fake, tmp_path):
    """DP-519: pausing aborts the ticket session and any busy `pool` child
    session, marks `derpr_auto.pause` durably on the server, runs no check and
    records no attempt across a restart, and holds the queue."""
    _task(tmp_path, "01-a")
    _task(tmp_path, "02-b")
    fake.shell_output = _shell(check_passes=False)
    agent, router = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "01-a")
    fake.busy.add(sid)
    child = _add_child_session(fake, sid, busy=True)
    grandchild = _add_child_session(fake, child, busy=True)
    idle_child = _add_child_session(fake, sid, busy=False)

    msg = await agent.pause()
    assert "01-a" in msg and "2 child session" in msg
    assert sid not in fake.busy and child not in fake.busy and grandchild not in fake.busy
    aborted = {c[1].split("/")[2] for c in fake.calls if c[1].endswith("/abort")}
    assert {sid, child, grandchild} <= aborted and idle_child not in aborted
    assert agent.status_extra() == {"paused_ticket": "01-a"}

    # Simulate opencode recording MessageAbortedError on the aborted turn.
    fake.add(sid, "assistant", [{"type": "text", "text": "partial"}],
             time={"created": 1, "completed": 2}, finish="stop",
             error={"name": "MessageAbortedError", "data": {"message": "aborted"}})

    # Fresh CodrAgent (DERPR restart) ticking several times: no check, no attempt, 02-b never starts.
    restarted, _ = _agent(tmp_path)
    await restarted.deploy()
    await restarted.deploy()
    assert restarted.memory_manager.rows == []
    assert restarted.status_extra() == {"paused_ticket": "01-a"}
    assert not any(s.get("title", "").endswith(":02-b") for s in fake.sessions.values())
    assert not any("__DERPR_EXIT=" in script for _, script in fake.scripts)
    assert "paused" in router.sent[-1][2].lower()


async def test_pause_has_no_time_limit_and_resume_excludes_pause_from_max_seconds(fake, tmp_path, monkeypatch):
    """DP-519: neither stall nor overrun fires while paused, and resuming
    carries on in the same session with attempt unchanged and paused time
    excluded from `max_seconds`."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell(check_passes=True)
    now = [1_700_000_000.0]
    mono = [1000.0]
    monkeypatch.setattr(codr_agent.time, "time", lambda: now[0])
    monkeypatch.setattr(codr_agent.time, "monotonic", lambda: mono[0])

    agent, router = _agent(tmp_path, max_turn_seconds=100, stall_seconds=30)
    await agent.deploy()
    sid = _session(fake, "01-a")
    started_ts = _auto_messages(fake, sid)[0]["parts"][0]["metadata"][AUTO]["started"]

    now[0] += 40
    mono[0] += 40
    await agent.pause()

    # Sit paused for 10x max_turn_seconds and 100x stall_seconds: nothing fires.
    now[0] += 3600
    mono[0] += 3600
    await agent.deploy()
    assert agent.memory_manager.rows == []
    assert len(_auto_messages(fake, sid)) == 1

    # Resume (even from a fresh restarted agent): same session, attempt 1, paused == 3600.
    restarted, _ = _agent(tmp_path, max_turn_seconds=100, stall_seconds=30)
    resumed_msg = await restarted.resume()
    assert "01-a" in resumed_msg and "attempt 1" in resumed_msg
    assert restarted.status_extra() == {}

    first, carry = _auto_messages(fake, sid)
    assert first["parts"][0]["metadata"][AUTO]["result"] == "paused"
    meta = carry["parts"][0]["metadata"][AUTO]
    assert (meta["task"], meta["attempt"], meta["nudges"], meta["started"]) == ("01-a", 1, 0, started_ts)
    assert meta["paused"] == pytest.approx(3600.0)
    assert "paused" in carry["parts"][0]["text"].lower() and "carry on" in carry["parts"][0]["text"].lower()

    # Run another 50s (total active = 40 + 50 = 90s < 100s limit): must NOT time out.
    now[0] += 50
    mono[0] += 50
    _tool_step(fake, sid)
    await restarted.deploy()
    assert restarted.memory_manager.rows == []

    # Finish and pass on attempt 1.
    _reply(fake, sid)
    await restarted.deploy()
    (row,) = [r for r in restarted.memory_manager.rows if r["action_type"] == codr_agent.ATTEMPT_ACTION]
    assert (row["outcome"], json.loads(row["action_payload"])["attempt"]) == ("pass", 1)


async def test_stagr_owed_reply_still_runs_while_codr_is_paused(fake, tmp_path):
    """DP-519: pausing codr pauses only codr, not stagr; stagr's ticket wakes
    and DP-518 owed-reply retries keep running while a ticket is paused."""
    from src.generation_events import DoneEvent
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, router = _agent(tmp_path)
    await agent.deploy()
    await agent.pause()

    settle = _Settle("CD-000", kind="codr_ticket")
    agent.chat_system.confirmations = settle
    woke = []

    async def resume(fresh, *, kind, owed=(), **_):
        woke.append((dict(fresh), list(owed), kind))
        settle.owed.clear()
        yield DoneEvent(text="CD-000 reported.", response_type=ResponseType.LLM_GENERATION)
    agent.chat_system.stream_settle_deferrals = resume

    await _wake_tick(agent)
    assert woke == [({}, ["CD-000"], "codr_ticket")]
    assert "stagr [CD-000]: CD-000 reported." in router.sent[-1][2]


async def test_pause_during_outage_holds_indefinitely_and_excludes_both(fake, tmp_path, monkeypatch, model_server):
    """Pausing a ticket already held in an outage folds the outage duration into
    `paused`, clears `outage` (so `max_outage_seconds` never fires and server
    recovery never auto-resumes), and explicit resume carries on."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    now = [1_700_000_000.0]
    monkeypatch.setattr(codr_agent.time, "time", lambda: now[0])
    agent, _ = _agent(tmp_path, pool_url=model_server.url, max_outage_seconds=60)
    await agent.deploy()
    sid = _session(fake, "01-a")
    _errored(fake, sid)
    await agent.deploy()                                       # outage noted at t=0

    now[0] += 100
    await agent.pause()                                        # paused at t=100

    # Server comes back AND outage limit passes: must NOT auto-resume or timeout.
    model_server.up = True
    now[0] += 500
    await agent.deploy()
    assert len(_auto_messages(fake, sid)) == 1 and agent.memory_manager.rows == []

    await agent.resume()
    meta = _auto_messages(fake, sid)[1]["parts"][0]["metadata"][AUTO]
    assert meta["paused"] == pytest.approx(600.0)


async def test_chat_while_paused_does_not_inject_or_trigger_finish(fake, tmp_path):
    """`auto_turn_running` is False for a paused turn, a completed chat turn in
    the session while paused does not trigger `_finish`, and `resume` refuses
    while a chat turn is actively busy."""
    _task(tmp_path, "01-a")
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path)
    await agent.deploy()
    sid = _session(fake, "01-a")
    await agent.pause()

    assert not opencode.auto_turn_running(fake.messages[sid])

    # Chat turn starts and is busy: resume refuses rather than fold into chat.
    fake.add(sid, "user", [{"type": "text", "text": "hey codr", "metadata": {opencode.KEY_FIELD: "k1"}}])
    fake.busy.add(sid)
    with pytest.raises(ValueError, match="currently busy"):
        await agent.resume()

    # Chat turn finishes: tick must still treat the ticket as paused, not ended.
    fake.busy.discard(sid)
    _reply(fake, sid, text="hi Adam")
    await agent.deploy()
    assert agent.memory_manager.rows == [] and len(_auto_messages(fake, sid)) == 1

    await agent.resume()
    assert len(_auto_messages(fake, sid)) == 2


async def test_pause_and_resume_error_cases(fake, tmp_path):
    fake.shell_output = _shell()
    agent, _ = _agent(tmp_path, start_tasks=False)
    await agent.deploy()

    with pytest.raises(ValueError, match="no running ticket"):
        await agent.pause()
    with pytest.raises(ValueError, match="no paused ticket"):
        await agent.resume()

    _task(tmp_path, "01-a")
    agent.cfg["start_tasks"] = True
    await agent.deploy()
    sid = _session(fake, "01-a")

    # Already-paused refuses a second pause.
    await agent.pause()
    with pytest.raises(ValueError, match="already paused"):
        await agent.pause()

    # Ticket folder deleted while paused: resume closes as aborted and frees queue.
    shutil.rmtree(tmp_path / "01-a")
    msg = await agent.resume()
    assert "aborted" in msg and agent.status_extra() == {}
    assert _auto_messages(fake, sid)[0]["parts"][0]["metadata"][AUTO]["result"] == "aborted"

    # Turn already finished normally: pause refuses instead of hiding the check.
    _task(tmp_path, "02-b")
    await agent.deploy()
    sid2 = _session(fake, "02-b")
    _reply(fake, sid2)
    with pytest.raises(ValueError, match="already finished"):
        await agent.pause()
