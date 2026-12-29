# src/agents/codr_agent.py
"""codr agent (DP-449): lets the opencode persona `codr` work on its own.

Each ticket runs in its own opencode session, `derpr:codr:<ticket>` (DP-484);
codr's own session `derpr:codr` is chat's (`providers/opencode`). Each tick
reads those sessions (`_scan`) and does at most one of:

  - relay: every completed `notify_adam` tool call not yet in the action log
    is logged, then posted to the configured channel (rate-limited) and
    stored as codr's reply in its latest conversation;
  - watch: a turn this agent started is still running, so copy its steps
    into the ticket's channel (`codr_transcript`) and check it for loops, a
    stall or an overrun, and nudge or abort it;
  - finish: that turn has ended, so run the task's check in the ticket's
    worktree, merge the ticket branch into its project on a pass, record the
    attempt and post the result;
  - start: codr is idle and a task in the queue is open (`queue_states`:
    attempts left, every dependency passed), so get its project repo and
    worktree ready and start the next attempt with `prompt_async`
    (fire-and-forget).

The workspace layout (DP-488): `AGENTS.md` (rules, synced with `.opencode/`),
`memory/` (codr's notes, a git repo), `projects/<project>/` (a git repo per
project) and `worktrees/<ticket>/` (branch `ticket/<ticket>`).

All turn state lives on the opencode server, in the metadata of the user part
that started the turn (`AUTO_FIELD`: task, attempt, nudges, start time,
result), so a derpr restart picks up where it left off. Attempt outcomes go to
the agent action log, which is what decides whether a task is still open.

The task's check never enters the workspace: derpr keeps it and runs it
through opencode's shell endpoint after the turn, so codr cannot edit it.
"""

import asyncio
import hashlib
import io
import json
import logging
import re
import shlex
import tarfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Set, Tuple

import aiohttp

from config import global_config
from src.agents.base import Agent
from src.chat_system import ChatSystem
from src.clients.notification import HourlyLimiter, NotificationRouter, post_as_persona
from src.deferral_kinds import DEFERRAL_KIND_CODR_IDLE, DEFERRAL_KIND_CODR_TICKET
from src.engine.providers.local import REQUESTER_HEADER, requester_header
from src.generation_events import DoneEvent, ErrorEvent, PendingConfirmationEvent
# The ticket format's one home, shared with its writer, stagr's
# `queue_codr_task` (DP-489); `src.stagr` sits below `src.agents`.
from src.stagr.codr_ticket import (
    ATTEMPT_ACTION, DEFAULT_MAX_ATTEMPTS, HEADER_KEYS, PROJECT_RE, attempt_context, parse_header, parse_positive_int,
    ticket_failed,
)
from src.agents.codr_transcript import TranscriptMirror
from src.engine.providers.opencode import (
    AUTO_FIELD, OpencodeClient, auth_headers, current_turn_start, descendant_sessions,
    ensure_opencode_supported, is_compaction, message_meta, open_auto, open_task_turn, opencode_model, part_meta, persona_sessions,
    session_title, ticket_channel, ticket_session_title, turn_end, turn_finished, workspace_directory, workspace_lock,
)

logger = logging.getLogger(__name__)

NOTIFY_TOOL = "notify_adam"
RELAY_ACTION = "notify_relay"
NOTICE_ACTION = "ticket_notice"
REPEAT_LIMIT = 3            # identical tool calls / reasoning steps in a row
_STALL_PREFIX = "nothing new for "
_STALL = _STALL_PREFIX + "{} s"   # the stall guard's reason, formatted with stall_seconds
# Stored in the action log, whose payloads are capped at 4,000 chars.
CHECK_TAIL_CHARS = 2500
_EXIT_MARK = "__DERPR_EXIT="
_CHANGED_MARK = "__DERPR_CHANGED="
_READY_MARK = "__DERPR_TICKET_READY"
_MEMORY_MARK = "__DERPR_MEMORY_READY"
_MERGED_MARK = "__DERPR_MERGED="
_CONFLICT_MARK = "__DERPR_CONFLICT"
_MAIN_MARK = "__DERPR_MAIN="
_NOTED_MARK = "__DERPR_NOTED"
_FILE_MARK = "__DERPR_FILE="
_FILE_END = "__DERPR_FILE_END"
# Per memory file in a ticket's first prompt: the index files are meant to be short.
CONTEXT_FILE_CHARS = 12000
# Commits DERPR makes in codr's repos carry its own name, so `git log` tells
# them apart from codr's.
_GIT_AS_DERPR = "git -c user.name=DERPR -c user.email=derpr@codr.local"
AGENTS_MD = global_config.CONFIG_DIR / "codr_workspace" / "AGENTS.md"

# The router holds a request until its box is free and sends no headers meanwhile (DP-490).
# opencode aborts a request whose headers take longer than `headerTimeout` (default 5 min)
# and resends it at the back of the queue, so a few queued codr/stagr turns would cycle.
_POOL_HEADER_TIMEOUT_MS = 30 * 60 * 1000

DEFAULTS: Dict[str, Any] = {
    "persona": "codr",
    "max_attempts": DEFAULT_MAX_ATTEMPTS,
    "max_turn_seconds": 43200,     # DP-546: 12 h (was one week, DP-480); a ticket can raise it with max_seconds
    # DP-530: a ticket's max_seconds can raise the limit but not cut it below this.
    # stagr set 35-60 min, and a third of attempts ended timed_out, often with the
    # work already committed (an overrun ends the ticket and skips the check).
    "min_turn_seconds": 14400,
    "stall_seconds": 900,
    "max_outage_seconds": 7200,     # DP-518: a model server outage longer than this ends the ticket
    "max_reply_retry_seconds": 86400,   # DP-518: how long an owed stagr reply is asked for again
    "check_timeout_seconds": 600,
    "notify_per_hour": 20,
    "start_tasks": True,
    "pool_url": "http://localhost:5001/v1",
    "pool_context": 262144,
}


@dataclass(frozen=True)
class CodrTask:
    id: str
    text: str
    check: str
    max_attempts: int
    # Starting files (path relative to the task folder, content), from `seed/`.
    seed: Tuple[Tuple[str, bytes], ...] = ()
    title: str = ""
    # Empty = the ticket is its own project (`default_project`).
    project: str = ""
    depends_on: Tuple[str, ...] = ()
    max_seconds: Optional[int] = None
    # DP-531: how many times stagr reopened it (`retry_codr_ticket`); each adds an attempt.
    reopened: int = 0

    @property
    def attempts_allowed(self) -> int:
        return self.max_attempts + self.reopened

    @property
    def project_name(self) -> str:
        return self.project or default_project(self.id)

    @property
    def worktree(self) -> str:
        return f"worktrees/{self.id}"

    @property
    def branch(self) -> str:
        return f"ticket/{self.id}"

    @property
    def project_dir(self) -> str:
        return f"projects/{self.project_name}"


# Any folder name is a ticket ID (CD-NNN is stagr's, `codr_ticket.TICKET_ID_RE`),
# but it names a worktree and the branch `ticket/<id>`, so it must be a valid
# git ref component too.
BRANCH_SAFE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def default_project(ticket_id: str) -> str:
    """A ticket without `project:` is its own project, named after its folder."""
    return ticket_id.lower()


def _ticket_id_error(ticket_id: str) -> Optional[str]:
    if (not BRANCH_SAFE_ID_RE.fullmatch(ticket_id) or ".." in ticket_id
            or ticket_id.endswith((".", ".lock"))):
        return (f"the folder name {ticket_id!r} cannot be a git branch name: use letters, digits, "
                "'.', '_' and '-', starting with a letter or digit")
    return None


def _ticket_fields(ticket_id: str, header: Dict[str, str], default_attempts: int) -> Dict[str, Any]:
    """The header's values, checked. Raises ValueError naming what is wrong."""
    unknown = sorted(set(header) - set(HEADER_KEYS))
    if unknown:
        raise ValueError(f"unknown header key(s): {', '.join(unknown)} (known: {', '.join(HEADER_KEYS)})")
    fields: Dict[str, Any] = {
        "max_attempts": parse_positive_int(header["max_attempts"], "`max_attempts:`") if "max_attempts" in header else default_attempts,
        "title": header.get("title", ""),
    }
    if "max_seconds" in header:
        fields["max_seconds"] = parse_positive_int(header["max_seconds"], "`max_seconds:`")
    if "reopened" in header:
        fields["reopened"] = parse_positive_int(header["reopened"], "`reopened:`")
    project = header.get("project", "") or default_project(ticket_id)
    if not PROJECT_RE.fullmatch(project):
        raise ValueError(f"project name {project!r} must be lowercase letters, digits and '-'")
    fields["project"] = header.get("project", "")
    deps = tuple(d.strip() for d in header.get("depends_on", "").split(",") if d.strip())
    if ticket_id in deps:
        raise ValueError("a ticket cannot depend on itself")
    fields["depends_on"] = deps
    return fields


def _name_order(name: str) -> List[Any]:
    """Sort key that compares the numbers in a name as numbers, so CD-1000
    comes after CD-999 (a plain string sort puts it before CD-101). Split on
    a captured group, strings and ints alternate, so they never meet."""
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", name)]


def load_tickets(tasks_dir: Path, default_attempts: int) -> Tuple[List[CodrTask], Dict[str, str]]:
    """(tickets, {folder name: why it was skipped}). A ticket is every
    `<tasks_dir>/<id>/` holding both TASK.md and check.sh, oldest (by name)
    first. TASK.md may open with a header (`parse_header`, keys
    `HEADER_KEYS`), which codr never sees. Files under `seed/` are the
    ticket's starting files. Dot-folders are skipped: `queue_codr_task`
    stages a task in one before it renames it into place."""
    tasks, errors = [], {}
    for folder in sorted((p for p in tasks_dir.iterdir() if p.is_dir() and not p.name.startswith(".")),
                         key=lambda p: _name_order(p.name)) if tasks_dir.is_dir() else []:
        task_md, check = folder / "TASK.md", folder / "check.sh"
        if not (task_md.is_file() and check.is_file()):
            continue
        try:
            id_error = _ticket_id_error(folder.name)
            if id_error:
                raise ValueError(id_error)
            header, text = parse_header(task_md.read_text(encoding="utf-8"))
            fields = _ticket_fields(folder.name, header, default_attempts)
        except ValueError as e:
            errors[folder.name] = str(e)
            continue
        seed_dir = folder / "seed"
        seed = tuple(
            (f.relative_to(seed_dir).as_posix(), f.read_bytes())
            for f in sorted(seed_dir.rglob("*")) if f.is_file() and "__pycache__" not in f.parts
        ) if seed_dir.is_dir() else ()
        tasks.append(CodrTask(folder.name, text.strip(), check.read_text(encoding="utf-8"),
                              seed=seed, **fields))
    return tasks, errors


def load_tasks(tasks_dir: Path, default_attempts: int) -> List[CodrTask]:
    """The tickets `load_tickets` accepts, without the skipped ones."""
    return load_tickets(tasks_dir, default_attempts)[0]


# --- queue order --------------------------------------------------------------

OPEN, PASSED, FAILED, WAITING, HELD, BLOCKED = "open", "passed", "failed", "waiting", "held", "blocked"
# Posted once each: a ticket that will never start, or waits on a ticket nobody queued.
NOTICE_STATES = (BLOCKED, HELD)
# DP-493: the states that end a ticket for good, so the stagr conversation
# that queued it is woken (`CodrAgent._wake_waiting`). `removed` is not a
# queue state: the ticket's folder is gone and it never passed.
REMOVED = "removed"
FINAL_STATES = (PASSED, FAILED, BLOCKED, REMOVED)


def _task_failed(done: List[str], max_attempts: int, reopened: int = 0) -> bool:
    return ticket_failed(done, max_attempts, reopened)


def _dep_state(dep: str, path: Tuple[str, ...], by_id: Dict[str, CodrTask],
               outcomes: Dict[str, List[str]],
               state_fn: Callable[[str, Tuple[str, ...]], Tuple[str, str]]) -> Tuple[str, str]:
    """What `dep` makes of the ticket at the end of `path`."""
    if dep in path:
        return BLOCKED, f"its dependencies form a cycle ({' -> '.join(path + (dep,))})"
    if dep not in by_id:
        if "pass" in outcomes.get(dep, []):
            return OPEN, ""
        return HELD, f"it depends on `{dep}`, which is not in the queue"
    found = state_fn(dep, path + (dep,))[0]
    if found in (FAILED, BLOCKED):
        return BLOCKED, f"it depends on `{dep}`, which {'failed for good' if found == FAILED else 'is blocked'}"
    return (OPEN, "") if found == PASSED else (WAITING, f"it waits for `{dep}`")


def queue_states(tasks: List[CodrTask], outcomes: Dict[str, List[str]]) -> Dict[str, Tuple[str, str]]:
    """{ticket id: (state, why)} from each ticket's recorded attempt
    outcomes. `passed`; `failed` (no pass and no attempts left, or any attempt
    ended non-retryable such as timed_out or stuck); `blocked` (a dependency
    failed for good, is blocked itself, or is in a cycle: it will never start);
    `held` (a dependency is not in the queue and never passed); `waiting`
    (a dependency has not passed yet); else `open`, ready to start. `outcomes`
    may hold tickets no longer in the queue: one that passed and whose folder
    was removed still satisfies its dependents, as stagr's `queue_codr_task`
    accepts it as a dependency."""
    by_id = {t.id: t for t in tasks}
    states: Dict[str, Tuple[str, str]] = {}

    def state(tid: str, path: Tuple[str, ...]) -> Tuple[str, str]:
        if tid not in states:
            done = outcomes.get(tid, [])
            if "pass" in done:
                states[tid] = (PASSED, "")
            elif _task_failed(done, by_id[tid].max_attempts, by_id[tid].reopened):
                states[tid] = (FAILED, "")
            else:
                found = [_dep_state(dep, path, by_id, outcomes, state) for dep in by_id[tid].depends_on]
                # The worst one counts: blocked, then held, then waiting.
                states[tid] = next((f for rank in (BLOCKED, HELD, WAITING) for f in found if f[0] == rank),
                                   (OPEN, ""))
        return states[tid]

    for task in tasks:
        state(task.id, (task.id,))
    return states


# --- loop guard ---------------------------------------------------------------


def _role(message: Dict[str, Any]) -> Any:
    return (message.get("info") or {}).get("role")


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def detect_loop(turn: List[Dict[str, Any]]) -> Optional[str]:
    """Why the turn looks stuck, or None. `turn` is the turn's messages after
    the user message that started it. opencode's own doom_loop guard only sees
    repeats inside one step; these look across steps."""
    calls = [
        (p.get("tool"), json.dumps((p.get("state") or {}).get("input"), sort_keys=True))
        for m in turn if _role(m) == "assistant"
        for p in m.get("parts", [])
        if p.get("type") == "tool" and (p.get("state") or {}).get("status") != "pending"
    ]
    last = calls[-REPEAT_LIMIT:]
    if len(last) == REPEAT_LIMIT and len(set(last)) == 1:
        return f"the same `{last[0][0]}` call with the same arguments {REPEAT_LIMIT} times in a row"

    reasoning = [
        _norm(" ".join(p.get("text", "") for p in m.get("parts", []) if p.get("type") == "reasoning"))
        for m in turn if _role(m) == "assistant"
    ]
    reasoning = [r for r in reasoning if r]
    last_r = reasoning[-REPEAT_LIMIT:]
    if len(last_r) == REPEAT_LIMIT and len(set(last_r)) == 1 and len(last_r[0]) >= 40:
        return f"the same reasoning in {REPEAT_LIMIT} steps in a row"
    return None


def _final_reply(turn: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The turn's newest assistant message that is not a compaction's."""
    return next((m for m in reversed(turn) if _role(m) == "assistant" and not is_compaction(m)), {})


def failed_compaction(turn: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The turn's newest assistant message when it is a compaction summary
    that ended on an error, else {}. `turn_finished` reads a compaction as
    "the turn goes on after it" (DP-517); one that errored does not, so with
    the session idle the turn has ended there (DP-518)."""
    newest = next((m for m in reversed(turn) if _role(m) == "assistant"), {})
    info = newest.get("info") or {}
    if is_compaction(newest) and info.get("error") and (info.get("time") or {}).get("completed"):
        return newest
    return {}


def _ending_message(turn: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The message whose error, if any, ended the turn: a failed compaction
    when that is the newest step, else the final reply."""
    return failed_compaction(turn) or _final_reply(turn)


def provider_outage(turn: List[Dict[str, Any]]) -> Optional[str]:
    """Why the turn ended, when it ended because the model server was not
    there (DP-518), else None. `turn` is the turn's messages after the user
    message that started it.

    opencode 1.19.3 records a provider failure on the assistant message as
    `info.error = {"name": "APIError", "data": {"message", "statusCode"?,
    "isRetryable", ...}}` once its own retries (about five, over a minute) are
    spent (read from its bundle on codr-vm, 2026-11-13; no live example was on
    the box). `isRetryable` is the AI SDK's: true for a connection that failed
    ("Cannot connect to API: ..."), and for 408, 409, 429 and every 5xx — the
    :5001 router answers 503 when no model server is up. That is the outage.
    A non-retryable APIError (a 400: bad request, context too long) is the
    server answering, and `MessageAbortedError` is DERPR's own abort, so both
    end the attempt as before. A compaction that failed this way is the same
    outage (`failed_compaction`)."""
    error = (_ending_message(turn).get("info") or {}).get("error") or {}
    data = error.get("data") or {}
    if error.get("name") != "APIError" or data.get("isRetryable") is not True:
        return None
    status = data.get("statusCode")
    return " ".join(str(s) for s in ("APIError", status, data.get("message") or "") if s).strip()


def waiting_on_model(turn: List[Dict[str, Any]]) -> bool:
    """Whether the turn is waiting on the model server rather than on codr's
    own work: its newest message is an unfinished reply with no tool call in
    progress (a tool that hangs is codr's)."""
    last = turn[-1] if turn else {}
    if _role(last) != "assistant" or ((last.get("info") or {}).get("time") or {}).get("completed"):
        return False
    return not any(p.get("type") == "tool" and (p.get("state") or {}).get("status") in ("pending", "running")
                   for p in last.get("parts", []))


def progress_signature(turn: List[Dict[str, Any]]) -> Tuple[int, int, int]:
    """Changes whenever the turn makes visible progress (a new step, part,
    streamed text or tool state)."""
    last = turn[-1] if turn else {}
    parts = last.get("parts", [])
    size = sum(len(p.get("text") or "") + len(json.dumps(p.get("state") or {})) for p in parts)
    return len(turn), len(parts), size


# --- workspace setup ----------------------------------------------------------

_NOTIFY_JS = """// Written by DERPR (DP-449). Overwritten on its next start; edits are lost.
// DERPR reads each call of this tool from the session and posts it to Adam.
export default {
  description:
    "Send Adam, your operator, a short message in your Discord channel now, without ending your turn. " +
    "Use it for progress worth knowing or a problem he can help with, not for routine status. " +
    "At most %(per_hour)d an hour are delivered. His reply, if any, arrives later as a new message.",
  args: { message: { type: "string", description: "The message. Keep it short; long ones are split into several Discord posts." } },
  async execute(args) {
    // DP-508: a malformed call (no `message`, or the text as a JSON key) used
    // to "succeed" and post a blank line. Fail it so the model resends.
    const message = args && typeof args.message === "string" ? args.message.trim() : "";
    if (!message) {
      throw new Error('Not sent: notify_adam needs a non-empty "message" string argument, ' +
        'e.g. {"message": "..."}. Your call had none. Send it again.');
    }
    return "Queued for Adam. Keep working.";
  },
}
"""

_POOL_AGENT_MD = """---
description: Worker running the same model as you, on whichever local model server is free. Give it one self-contained subtask with everything it needs; run it in the background to keep working meanwhile. Check what it returns.
mode: subagent
model: kcpp-pool/local
---
You are a worker subagent. Do the one subtask you are given, in the files and folder it names, and report the result briefly: what you did, what you verified, what is left.
"""


def validate_mcp(mcp: Any) -> None:
    """Refuse a malformed `mcp` setting (DP-462) before it reaches codr's
    opencode.json, where opencode would reject the whole file at instance
    start. The shape is opencode's own, passed through as is."""
    if mcp is None:
        return
    if not isinstance(mcp, dict):
        raise ValueError("codr agent: `mcp` must be an object mapping server names to their config")
    for name, entry in mcp.items():
        where = f"codr agent: mcp.{name}"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be an object")
        kind = entry.get("type")
        if kind == "local":
            command = entry.get("command")
            if not (isinstance(command, list) and command and all(isinstance(c, str) and c for c in command)):
                raise ValueError(f"{where}: a local server needs `command`, a list of strings, program first")
        elif kind == "remote":
            if not (isinstance(entry.get("url"), str) and re.match(r"^https?://\S+$", entry["url"])):
                raise ValueError(f"{where}: a remote server needs `url`, an http(s) URL")
        elif not (set(entry) == {"enabled"} and isinstance(entry["enabled"], bool)):
            raise ValueError(f"{where}: `type` must be \"local\" or \"remote\" (or the entry only {{\"enabled\": bool}})")
        _validate_mcp_options(where, entry)


def _validate_mcp_options(where: str, entry: Dict[str, Any]) -> None:
    """The optional fields opencode types; a wrong one fails the whole file too."""
    if "enabled" in entry and not isinstance(entry["enabled"], bool):
        raise ValueError(f"{where}: `enabled` must be true or false")
    timeout = entry.get("timeout")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0):
        raise ValueError(f"{where}: `timeout` must be a positive whole number of milliseconds")
    for field in ("environment", "headers"):
        value = entry.get(field)
        if value is not None and not (isinstance(value, dict) and all(isinstance(v, str) for v in value.values())):
            raise ValueError(f"{where}: `{field}` must map names to strings")


def workspace_files(cfg: Dict[str, Any]) -> Dict[str, str]:
    """The files DERPR keeps in codr's workspace: `AGENTS.md` (codr's rules,
    which opencode loads into every session, DP-488) and `.opencode/`. The
    empty `node_modules/` plus package files stop opencode's npm install of its
    plugin package, which hangs ~60 s per instance start with the sandbox
    offline."""
    pkg = {"dependencies": {"@opencode-ai/plugin": "*"}}
    config = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {"kcpp-pool": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Inference router (any free local server)",
            # The router names each job's requester in its status (DP-499): codr and its subagents.
            "options": {"baseURL": cfg["pool_url"], "headerTimeout": _POOL_HEADER_TIMEOUT_MS,
                        "headers": {REQUESTER_HEADER: requester_header(cfg["persona"])}},
            "models": {"local": {"name": "the model the router is serving",
                                 "limit": {"context": int(cfg["pool_context"]), "output": 16384}}},
        }},
    }
    if cfg.get("mcp"):
        config["mcp"] = cfg["mcp"]
    return {
        "AGENTS.md": AGENTS_MD.read_text(encoding="utf-8"),
        ".opencode/tool/notify_adam.js": _NOTIFY_JS % {"per_hour": int(cfg["notify_per_hour"])},
        ".opencode/agent/pool.md": _POOL_AGENT_MD,
        ".opencode/opencode.json": json.dumps(config, indent=2) + "\n",
        ".opencode/package.json": json.dumps(pkg) + "\n",
        ".opencode/package-lock.json": json.dumps({"packages": {"": pkg}}) + "\n",
    }


def sync_script(files: Dict[str, str]) -> str:
    """Bash that writes each file only when its content differs, then prints
    whether anything changed."""
    dirs = sorted({p.rsplit("/", 1)[0] for p in files if "/" in p} | {".opencode/node_modules"})
    lines = ["set -e", f"mkdir -p {' '.join(shlex.quote(d) for d in dirs)}", "changed=0"]
    for i, (path, content) in enumerate(files.items()):
        lines += [f"cat > '{path}.new' <<'DERPR_EOF_{i}'", content.rstrip("\n"), f"DERPR_EOF_{i}",
                  f"if cmp -s '{path}.new' '{path}'; then rm -f '{path}.new'; "
                  f"else mv '{path}.new' '{path}'; changed=1; fi"]
    lines.append(f'echo "{_CHANGED_MARK}$changed"')
    return "\n".join(lines) + "\n"


# --- tickets in codr's workspace (DP-488) -------------------------------------
#
# Every script below runs from the workspace root through `run_shell`. Paths
# and names are quoted with `shlex.quote`; ticket IDs and project names are
# also limited by `BRANCH_SAFE_ID_RE` / `PROJECT_RE`.

_MEMORY_FILES = {
    "MEMORY.md": (
        "# Memory index (L0)\n\n"
        "An index only: one line per directory. Read a directory's `_overview.md` (L1) before\n"
        "any detail file (L2) in it. Write bottom-up: the detail file, then its `_overview.md`,\n"
        "then this index if a directory's summary changed, and commit in the same turn.\n\n"
        "- `tickets/`: one file per ticket: the ticket, your notes on it, DERPR's attempt lines.\n"
        "- `projects/`: one file per project: what it is, its layout, how to test it.\n"),
    "tickets/_overview.md": (
        "# Tickets (L1)\n\n"
        "One line per ticket: ID, title, state, what it left behind. Detail in `<ID>.md`.\n"),
    "projects/_overview.md": (
        "# Projects (L1)\n\n"
        "One line per project under `projects/`: what it is. Detail in `<project>.md`.\n"),
}


def _git_commit_lines(repo: str, message: str, paths: List[str]) -> List[str]:
    """Bash that commits `paths` (relative to `repo`) as DERPR, and only them,
    if any of them changed: whatever codr has staged stays out of it."""
    r, quoted = shlex.quote(repo), " ".join(shlex.quote(p) for p in paths)
    return [
        f"git -C {r} add -- {quoted}",
        f"git -C {r} diff --cached --quiet -- {quoted} || "
        f"{_GIT_AS_DERPR} -C {r} commit -q --only -m {shlex.quote(message)} -- {quoted}",
    ]


def _git_identity_lines(repo: str) -> List[str]:
    """codr commits in its repos too; give it an author if the box has none."""
    r = shlex.quote(repo)
    return [f"git -C {r} config user.name >/dev/null || git -C {r} config user.name codr",
            f"git -C {r} config user.email >/dev/null || git -C {r} config user.email codr@codr.local"]


def memory_skeleton_lines() -> List[str]:
    """Bash that makes `memory/` a git repo and writes (and commits) the
    skeleton files that are missing. A file that exists is never touched: the
    notes are codr's."""
    lines = ["mkdir -p memory/tickets memory/projects",
             "[ -e memory/.git ] || git -C memory init -q -b main", *_git_identity_lines("memory")]
    for i, (path, content) in enumerate(_MEMORY_FILES.items()):
        target = shlex.quote(f"memory/{path}")
        lines += [f"if [ ! -e {target} ]; then cat > {target} <<'DERPR_MEM_{i}'", content.rstrip("\n"),
                  f"DERPR_MEM_{i}", *_git_commit_lines("memory", f"DERPR: add {path}", [path]), "fi"]
    return lines


def memory_skeleton_script() -> str:
    return "\n".join(["set -e", *memory_skeleton_lines(), f"echo {_MEMORY_MARK}"]) + "\n"


def ticket_record(task: CodrTask) -> str:
    """The first version of `memory/tickets/<id>.md`. From then on it is
    codr's, except for the attempt lines DERPR appends."""
    title = f"{task.id}: {task.title}" if task.title else task.id
    deps = ", ".join(f"`{d}`" for d in task.depends_on) or "none"
    return (f"# {title}\n\nProject: `{task.project_name}`. Depends on: {deps}. "
            f"Worktree: `{task.worktree}/`, branch `{task.branch}`.\n\n"
            f"## Ticket\n\n{task.text}\n\n"
            "## Notes\n\nWhat you tried, what happened, what you decided.\n\n"
            "## Attempts (one line each, added by DERPR)\n\n")


def ticket_archive(task: CodrTask) -> bytes:
    """One tar.gz holding the ticket record (`ticket.md`) and the seed files
    (`seed/<path>`). It goes in through `write_file`, so a seed of any size
    fits (DP-455)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel, data in (("ticket.md", ticket_record(task).encode()),
                          *((f"seed/{rel}", data) for rel, data in task.seed)):
            info = tarfile.TarInfo(rel)
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _copy_missing(src: str, dest: str) -> str:
    """Bash copying the tree under `src` into `dest`, skipping files `dest`
    already has (what `tar --skip-old-files` does; `cp -n`'s exit status
    differs between coreutils versions)."""
    return f"tar -C {src} -cf - . | tar -xf - -C {dest} --skip-old-files"


# The first commit of a project DERPR creates. A pass commits whatever codr
# left in the worktree (`git add -A`, since removing the worktree would delete
# untracked work), so build and test output must be ignored up front.
PROJECT_GITIGNORE = """__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
htmlcov/
.venv/
venv/
*.egg-info/
build/
dist/
node_modules/
*.db
*.sqlite
*.sqlite3
*.log
.DS_Store
"""


def ticket_script(task: CodrTask, staged: str) -> str:
    """Bash that gets a ticket ready for an attempt, from `staged`
    (`ticket_archive`):

    - the `memory/` skeleton, and `memory/tickets/<id>.md` from the ticket if
      it is not there yet (committed);
    - `projects/<project>/` as a git repo whose first commit on `main` is
      `PROJECT_GITIGNORE` as `.gitignore`, unless a repo is already there (its checked-out branch is its
      main);
    - `worktrees/<id>/` on branch `ticket/<id>`, cut from main, if it is
      missing (a retry reuses it). A new one first gets the files of a
      pre-DP-488 `tasks/<id>/` folder, so an in-flight task keeps its work;
    - the seed files the worktree does not have yet, so a retry keeps what
      codr changed."""
    q = shlex.quote
    proj, wt, br, rec = q(task.project_dir), q(task.worktree), q(task.branch), f"tickets/{task.id}.md"
    legacy = q(f"tasks/{task.id}")
    return "\n".join([
        "set -e",
        f"tmp=$(mktemp -d .derpr-ticket-XXXXXX); trap 'rm -rf -- \"$tmp\" {q(staged)}' EXIT",
        f'tar -xzf {q(staged)} -C "$tmp"',
        *memory_skeleton_lines(),
        f"if [ ! -e {q('memory/' + rec)} ]; then cp -- \"$tmp/ticket.md\" {q('memory/' + rec)}",
        *_git_commit_lines("memory", f"{task.id}: ticket record", [rec]), "fi",
        f"if [ ! -e {proj}/.git ]; then",
        f"  if [ -d {proj} ] && [ -n \"$(ls -A {proj})\" ]; then",
        f"    echo {q(task.project_dir + ' exists but is not a git repo; not touching it')}; exit 1; fi",
        f"  mkdir -p {proj} && git -C {proj} init -q -b main",
        "fi",
        *_git_identity_lines(task.project_dir),
        # A new project's first commit is a .gitignore: the pass merge commits
        # everything codr left (`merge_script`), and that must not be caches.
        f"if ! git -C {proj} rev-parse -q --verify HEAD >/dev/null; then",
        f"  [ -e {proj}/.gitignore ] || printf '%s' {q(PROJECT_GITIGNORE)} > {proj}/.gitignore",
        f"  git -C {proj} add .gitignore && "
        f"{_GIT_AS_DERPR} -C {proj} commit -q -m {q('DERPR: start ' + task.project_name)} || exit 1",
        "fi",
        f"main=$(git -C {proj} symbolic-ref -q --short HEAD) || "
        f"{{ echo {q(task.project_dir + ' has no branch checked out')}; exit 1; }}",
        f"if [ ! -d {wt} ]; then",
        f"  git -C {proj} worktree prune",
        f"  if git -C {proj} show-ref -q --verify {q('refs/heads/' + task.branch)}; then",
        f"    git -C {proj} worktree add -q \"$PWD\"/{wt} {br}",
        f"  else git -C {proj} worktree add -q -b {br} \"$PWD\"/{wt} \"$main\"; fi",
        f"  if [ -d {legacy} ]; then {_copy_missing(legacy, wt)}; fi",
        "fi",
        f'if [ -d "$tmp/seed" ]; then {_copy_missing(chr(34) + "$tmp/seed" + chr(34), wt)}; fi',
        f"echo {_READY_MARK}",
    ]) + "\n"


async def prepare_ticket(client: OpencodeClient, task: CodrTask) -> None:
    """Run `ticket_script` on codr's box. Raises if it did not finish."""
    staged = f".derpr-ticket-{task.id}.tar.gz"
    await client.write_file(staged, ticket_archive(task))
    out = await client.run_shell(ticket_script(task, staged))
    if _READY_MARK not in out:
        raise RuntimeError(f"codr: preparing ticket {task.id} failed: {out[-500:]}")


def check_script(task: CodrTask, timeout_s: int) -> str:
    # The check travels as an argument, not on stdin: fed as a heredoc, any
    # command in it that reads stdin swallows the lines after it, and the check
    # exits 0 without having run them (DP-463).
    return (
        f"cd -- {shlex.quote(task.worktree)} 2>/dev/null || "
        f"{{ echo {shlex.quote(f'no {task.worktree} folder in the workspace')}; exit 1; }}\n"
        f"timeout {int(timeout_s)} bash -c {shlex.quote(task.check.rstrip())} </dev/null\n"
        f'echo "{_EXIT_MARK}$?"\n'
    )


def merge_script(task: CodrTask) -> str:
    """Bash run after a passing check: commit what codr left uncommitted,
    merge the ticket branch into the project's main with a merge commit, then
    remove the worktree (the branch stays). A conflicted merge is aborted and
    its files listed after `_CONFLICT_MARK`; the worktree stays."""
    q = shlex.quote
    proj, wt, br = q(task.project_dir), q(task.worktree), q(task.branch)
    return "\n".join([
        "set -u",
        f"main=$(git -C {proj} symbolic-ref -q --short HEAD) || "
        f"{{ echo {q('no branch checked out in ' + task.project_dir)}; exit 1; }}",
        f'echo "{_MAIN_MARK}$main"',
        f"git -C {wt} add -A || exit 1",
        f"git -C {wt} diff --cached --quiet || "
        f"{_GIT_AS_DERPR} -C {wt} commit -q -m {q(task.id + ': uncommitted at check pass')} || exit 1",
        f"if out=$({_GIT_AS_DERPR} -C {proj} merge --no-ff -m {q(task.id + ': merge ' + task.branch)} {br} 2>&1); then",
        f'  echo "{_MERGED_MARK}$(git -C {proj} rev-parse --short HEAD)"',
        f"  git -C {proj} worktree remove --force \"$PWD\"/{wt} || echo 'worktree not removed'",
        f"  git -C {proj} worktree prune",
        "else",
        f"  files=$(git -C {proj} diff --name-only --diff-filter=U)",
        f"  git -C {proj} merge --abort 2>/dev/null",
        f'  if [ -n "$files" ]; then echo "{_CONFLICT_MARK}"; echo "$files"; else echo "$out"; fi',
        "fi",
    ]) + "\n"


def parse_merge(output: str) -> Tuple[Optional[str], Optional[str], str]:
    """(merge commit, main branch, problem). A conflict's problem lists its
    files; no merge commit and no conflict = the merge failed some other way."""
    main = re.search(rf"{_MAIN_MARK}(\S+)", output)
    merged = re.search(rf"{_MERGED_MARK}(\S+)", output)
    branch = main.group(1) if main else None
    if merged:
        return merged.group(1), branch, ""
    if _CONFLICT_MARK in output:
        files = output.split(_CONFLICT_MARK, 1)[1].strip()
        return None, branch, f"merging into `{branch}` conflicted in:\n{files}"
    return None, branch, f"the merge into the project's main failed:\n{output.strip()[-1500:]}"


def ticket_note_script(task_id: str, line: str) -> str:
    """Bash that appends one line to `memory/tickets/<id>.md` and commits it."""
    rec = f"tickets/{task_id}.md"
    return "\n".join([
        "set -e",
        f"printf '%s\\n' {shlex.quote(line)} >> {shlex.quote('memory/' + rec)}",
        *_git_commit_lines("memory", f"{task_id}: {line[:60]}", [rec]),
        f"echo {_NOTED_MARK}",
    ]) + "\n"


def context_files(task: CodrTask) -> List[str]:
    """The memory files a ticket's first prompt carries (DP-484): the index,
    the project's note and the tickets' overview."""
    return ["memory/MEMORY.md", f"memory/projects/{task.project_name}.md", "memory/tickets/_overview.md"]


def context_script(task: CodrTask) -> str:
    """Bash printing each of `context_files` that exists, between markers."""
    lines = []
    for path in context_files(task):
        q = shlex.quote(path)
        lines += [f"if [ -f {q} ]; then echo {shlex.quote(_FILE_MARK + path)}; "
                  f"head -c {CONTEXT_FILE_CHARS} -- {q}; echo; echo {_FILE_END}; fi"]
    return "\n".join(lines) + "\n"


def parse_context(output: str) -> Dict[str, str]:
    """{path: content} from `context_script`'s output."""
    found = re.findall(rf"^{_FILE_MARK}(.+?)\n(.*?)\n?{_FILE_END}$", output, flags=re.M | re.S)
    return {path: body.strip("\n") for path, body in found}


def parse_check(output: str) -> Tuple[bool, str]:
    """(passed, output without the exit marker). No marker = failed."""
    match = re.search(rf"{_EXIT_MARK}(\d+)\s*$", output)
    body = output[:match.start()] if match else output
    return bool(match and match.group(1) == "0"), body


VERDICT_CHARS = 200


def check_verdict(tail: str) -> str:
    """The check's own one-line verdict for the result line (DP-525): its last
    line with the word `FAIL` (`FAIL: claim b`, unittest's `FAIL: test_x`; not
    its `FAILED (failures=1)` summary), else its last non-empty line, cut short."""
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    found = next((ln for ln in reversed(lines) if re.search(r"\bFAIL\b", ln)), lines[-1] if lines else "")
    return found if len(found) <= VERDICT_CHARS else found[:VERDICT_CHARS - 1] + "…"


# --- waking stagr (DP-493) ----------------------------------------------------

_WAKE_INSTRUCTION = {
    PASSED: ("codr's ticket finished after your turn ended; nobody has just asked you about it. It "
             "passed its check and was merged. Say so in a line or two. If this conversation agreed "
             "on a next ticket, prepare it and queue it now with queue_codr_task; if not, stop."),
    FAILED: ("codr's ticket ended after your turn ended without passing (failed its check with no "
             "attempts left, timed out, or stayed stuck after the loop guard's nudge). Say what "
             "went wrong from the last check output or reason; codr's box is free now, so look at the "
             "worktree when the output is not enough. If the fix stays inside the work this "
             "conversation already agreed (your check was wrong, or the same scope needs another go), "
             "queue the corrected ticket with queue_codr_task now. If it timed out or was stuck and its "
             "worktree shows the work nearly done, reopen it with retry_codr_ticket instead (a longer "
             "max_seconds if time ran out): codr carries on from its own commits. Report and wait for Adam only when "
             "the next step needs his decision: changing the scope, dropping the work, or something "
             "you cannot fix. Do not queue a NEW ticket that builds on this one."),
    BLOCKED: ("codr's ticket will never start: a ticket it depends on failed for good or is blocked. "
              "Report it and wait for Adam."),
    REMOVED: ("codr's ticket was taken out of the queue (its folder is gone) before it passed. "
              "Report it and wait for Adam."),
}


def wake_result(task_id: str, state: str, why: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The tool result a waiting `queue_codr_task` is patched with: the
    ticket's final state and its last attempt, read from the action log."""
    last = rows[-1] if rows else {}
    try:
        detail = json.loads(last.get("outcome_payload") or "{}")
    except (TypeError, ValueError):
        detail = {}
    result: Dict[str, Any] = {"ticket": task_id, "state": state, "attempts": len(rows),
                              "instruction": _WAKE_INSTRUCTION[state]}
    if why:
        result["why"] = why
    if last:
        result["last_outcome"] = last.get("outcome")
    for key in ("merged", "main_branch", "reason", "check_tail", "seconds"):
        if detail.get(key) not in (None, ""):
            result[key] = detail[key]
    return result


#: The tool result a call that found codr busy is patched with (DP-517).
IDLE_WAKE_RESULT: Dict[str, Any] = {
    "codr": "idle",
    "instruction": ("codr's box is free now. The call above did not run when you made it; if you have "
                    "not run it since, run what you still need on codr's box now (codr starts no ticket "
                    "while this turn runs), then carry on with what you were doing."),
}


# --- the agent ----------------------------------------------------------------


class CodrAgent(Agent):
    agent_name: str = "codr"
    schedule: Dict[str, Any] = {"interval": 30}

    def __init__(
        self,
        chat_system: ChatSystem,
        notification_router: NotificationRouter,
        agent_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(chat_system, inject_personas=False)
        self.notification_router = notification_router
        self.agent_config = agent_config or {}
        self.cfg = {**DEFAULTS, **{k: v for k, v in self.agent_config.items() if not k.startswith("_")}}
        validate_mcp(self.cfg.get("mcp"))
        self.persona_name: str = self.cfg["persona"]
        self.root, self.slug, self.directory = workspace_directory(self.persona_name)
        self._workspace_synced = False
        self._dispose_pending = False
        self._limiter = HourlyLimiter(int(self.cfg["notify_per_hour"]))
        self._dropped = 0
        self._undelivered = 0
        self._progress: Tuple[Any, float] = (None, 0.0)
        self.mirror = TranscriptMirror(chat_system.turn_persistence, self.persona_name)
        # Sessions seen idle with no open task turn, by their `time.updated`:
        # not read again until they change (DP-484, one session per ticket).
        self._settled: Dict[str, Any] = {}
        # DP-493: tickets whose stagr wake is running, and those runs (held so
        # they are not garbage-collected).
        self._waking: Set[str] = set()
        self._wake_runs: Set["asyncio.Task[None]"] = set()
        self._unsettled: Set[str] = set()       # wakes their resolve left pending (DP-517)
        # DP-518: owed continuations whose last try failed: token -> (failures,
        # monotonic time of the next try). In memory: a restart tries at once.
        self._resume_backoff: Dict[str, Tuple[int, float]] = {}
        self._resume_since: Dict[str, float] = {}   # token -> monotonic time of its first failed try
        # DP-519: last observed manually paused ticket (for status display only;
        # durable state lives in `derpr_auto.pause` on the opencode server).
        self._paused_ticket: Optional[str] = None

    def status_extra(self) -> Dict[str, Any]:
        return {"paused_ticket": self._paused_ticket} if self._paused_ticket else {}

    # -- plumbing

    def _tasks(self) -> List[CodrTask]:
        return load_tasks(global_config.CODR_TASKS_DIR, int(self.cfg["max_attempts"]))

    def _all_attempts(self) -> Dict[str, List[Dict[str, Any]]]:
        """Recorded attempts by ticket id, oldest first."""
        rows = self.memory_manager.get_agent_actions(self.agent_name, limit=10000, action_type=ATTEMPT_ACTION)
        by_task: Dict[str, List[Dict[str, Any]]] = {}
        for r in reversed(rows):
            context = str(r.get("trigger_context") or "")
            if context.startswith(attempt_context("")):
                by_task.setdefault(context[len(attempt_context("")):], []).append(r)
        return by_task

    def _attempts(self, task_id: str) -> List[Dict[str, Any]]:
        """Recorded attempts of `task_id`, oldest first."""
        return self._all_attempts().get(task_id, [])

    async def _notice_once(self, task_id: str, message: str) -> None:
        """Log and post `message` about a ticket, once: the action log keeps
        which notices went out, so a restart does not repeat them either. A
        changed message (a different problem) is a new notice."""
        key = f"notice:{task_id}:{hashlib.sha1(message.encode()).hexdigest()[:12]}"
        rows = self.memory_manager.get_agent_actions(self.agent_name, limit=2000, action_type=NOTICE_ACTION)
        if any(r.get("trigger_context") == key for r in rows):
            return
        logger.warning("codr agent: ticket %s: %s", task_id, message)
        self._log_task_root(NOTICE_ACTION, trigger_context=key, action_payload={"message": message},
                            outcome="posted")
        await self._post(f"codr ticket `{task_id}`: {message}")

    async def _post(self, body: str) -> bool:
        target = self.cfg.get("notification_target") or {}
        if not target.get("recipient"):
            logger.warning("codr agent: no notification_target configured; not posting: %s", body[:200])
            return False
        try:
            return await self.notification_router.send(
                channel=target.get("channel", "discord_channel"), recipient=str(target["recipient"]),
                subject="", body=body)
        except Exception as e:  # noqa: BLE001 — a failed post must not stop the agent
            logger.warning("codr agent: post failed: %s", e)
            return False

    # -- the tick

    def _ticket_of(self, session: Dict[str, Any]) -> Optional[str]:
        """The ticket a session of this persona belongs to; None for its own."""
        title, own = str(session.get("title") or ""), session_title(self.persona_name)
        return title[len(own) + 1:] if title.startswith(f"{own}:") else None

    async def deploy(self) -> None:
        """One tick. Each ticket has its own session (DP-484); the persona's
        own session is chat's, and holds the task turns started before
        that. Every one of them is read, except one already seen idle with no
        open task turn and not changed since (`_settled`). One task turn is
        open at a time."""
        ensure_opencode_supported()
        self._wake_waiting()
        async with aiohttp.ClientSession(headers=auth_headers()) as http:
            client = OpencodeClient(http, self.directory)
            await client.ensure_session(self.root, self.slug, session_title(self.persona_name))
            if not self._workspace_synced:
                await self._sync_workspace(client)
            status = await client.request("GET", "/session/status") or {}
            busy = {sid for sid, st in status.items() if (st or {}).get("type", "idle") != "idle"}
            found = await self._scan(client, busy)
            if found is not None:
                await self._tend(client, *found, state=status.get(found[0]) or {})
                return
            self._paused_ticket = None

            if self._dispose_pending and not busy:
                await self._dispose(client)
            # DP-517: no open task turn, nothing busy and nobody holding the
            # workspace lock is codr idle, the same test stagr's tools refuse
            # on. A call they refused waits for this; it is woken before the
            # next ticket can start (the wake is in `_waking`, so
            # `_start_next` waits for it).
            if not busy and not workspace_lock(self.directory).locked():
                self._wake_idle_waiters()
            # DP-493: while stagr is being told a ticket ended, start nothing,
            # so a ticket queued ahead of time waits for stagr's turn (it may
            # prepare the box with codr_shell, or step in) instead of starting
            # on the next tick behind its back.
            if not busy and self.cfg["start_tasks"] and not self._waking:
                await self._start_next(client)

    async def _tend(self, client: OpencodeClient, sid: str, ticket: Optional[str],
                    msgs: List[Dict[str, Any]], start: int, state: Dict[str, Any]) -> None:
        """The open task turn: finish it when it has ended, else watch it.
        `state` is the session's `/session/status` entry."""
        auto = open_auto(msgs[start]) or {}
        # DP-519: manually paused turn stays open and untouched until `resume()`
        # is called explicitly — no check, no `_record`, no guards, queue held.
        if auto.get("pause"):
            self._paused_ticket = str(auto.get("task") or ticket or "") or None
            if ticket is not None:
                await self._mirror(client, sid, ticket, msgs)
            return
        self._paused_ticket = None
        # A later turn (a chat message sent between ticks) means this one ended.
        end = turn_end(msgs, start)
        # DP-518: a compaction that errored with the session idle ended the turn too.
        compaction_died = (state.get("type", "idle") == "idle"
                           and bool(failed_compaction(msgs[start + 1:end])))
        if end < len(msgs) or turn_finished(msgs, start) or compaction_died:
            outage = provider_outage(msgs[start + 1:end])
            task = None if outage is None else next(
                (t for t in self._tasks() if t.id == auto.get("task")), None)
            if outage is not None and task is not None:
                await self._outage(client, sid, ticket, msgs[:end], start, auto, outage, task)
            else:
                await self._finish(client, sid, ticket, msgs[:end], start, auto)
            return
        if ticket is not None:
            await self._mirror(client, sid, ticket, msgs)
        await self._watch(client, sid, msgs, start, auto, state)

    async def _scan(self, client: OpencodeClient, busy: Set[str]
                    ) -> Optional[Tuple[str, Optional[str], List[Dict[str, Any]], int]]:
        """Read each of the persona's sessions that is busy or changed since
        it was last seen settled, relay its `notify_adam` calls, and return
        the open task turn (session, ticket, messages, start index), if any.
        Newest first: if two sessions somehow both hold an open turn, the
        older one waits for a later tick."""
        sessions = persona_sessions(await client.request("GET", "/session") or [], self.persona_name)
        found = None
        for s in sorted(sessions, key=lambda s: -int((s.get("time") or {}).get("updated") or 0)):
            sid, stamp = str(s["id"]), (s.get("time") or {}).get("updated")
            if sid not in busy and stamp is not None and self._settled.get(sid) == stamp:
                continue
            ticket = self._ticket_of(s)
            msgs = await client.turn_messages(sid)
            await self._relay(msgs, ticket)
            start = open_task_turn(msgs)
            if start is None and sid not in busy:
                self._settled[sid] = stamp
            elif start is not None and found is None:
                found = (sid, ticket, msgs, start)
        return found

    async def _mirror(self, client: OpencodeClient, sid: str, ticket: str,
                      msgs: Optional[List[Dict[str, Any]]] = None) -> None:
        """Copy the ticket's session into its channel. Best effort: the
        transcript must never stop the agent from watching or finishing."""
        try:
            await self.mirror.sync(client, sid, ticket, msgs)
        except Exception as e:  # noqa: BLE001
            logger.warning("codr agent: could not mirror %s into its channel: %r", ticket, e)

    async def _sync_workspace(self, client: OpencodeClient) -> None:
        out = await client.run_shell(sync_script(workspace_files(self.cfg)))
        if f"{_CHANGED_MARK}1" in out:
            # opencode reads `.opencode/` and `AGENTS.md` when it starts the
            # directory's instance; disposing it (only while idle) makes it
            # read them again.
            self._dispose_pending = True
        elif f"{_CHANGED_MARK}0" not in out:
            raise RuntimeError(f"codr workspace setup failed: {out[-500:]}")
        out = await client.run_shell(memory_skeleton_script())
        if _MEMORY_MARK not in out:
            raise RuntimeError(f"codr workspace setup failed (memory/): {out[-500:]}")
        self._workspace_synced = True

    async def _dispose(self, client: OpencodeClient) -> None:
        lock = workspace_lock(self.directory)
        if lock.locked():
            return                  # a chat turn is starting; next tick
        async with lock:
            await client.request("POST", "/instance/dispose")
        self._dispose_pending = False
        logger.info("codr agent: workspace config changed; opencode instance reloaded.")

    # -- relay

    def _relayed(self) -> Set[str]:
        rows = self.memory_manager.get_agent_actions(self.agent_name, limit=2000, action_type=RELAY_ACTION)
        return {str(r.get("trigger_context")) for r in rows}

    async def _relay(self, msgs: List[Dict[str, Any]], ticket: Optional[str] = None) -> None:
        """Post each `notify_adam` call not relayed yet. Which ones were is
        kept in the action log, not on the part: opencode sends an assistant
        part's metadata to the model as provider metadata, and a foreign key
        there breaks every later request in the session (verified 2026-10-21:
        "messages do not match the ModelMessage[] schema")."""
        done: Optional[Set[str]] = None
        for m in msgs:
            for p in m.get("parts", []):
                state = p.get("state") or {}
                if p.get("tool") != NOTIFY_TOOL or state.get("status") != "completed":
                    continue
                done = self._relayed() if done is None else done
                key = f"part:{p.get('id')}"
                if key in done:
                    continue
                done.add(key)
                text = str((state.get("input") or {}).get("message") or "").strip()
                if not text:
                    # DP-508: never post a bare prefix. The tool itself now
                    # rejects such a call; this guards any that still complete.
                    self._log_task_root(RELAY_ACTION, trigger_context=key,
                                        action_payload={"input": str(state.get("input"))[:1500]},
                                        outcome="empty")
                    logger.warning("codr agent: notify_adam call %s has no message; not posted", key)
                    continue
                allowed = self._limiter.allow()
                # Record first: a crash after the post must not post it twice.
                row = self._log_task_root(RELAY_ACTION, trigger_context=key,
                                          action_payload={"message": text[:1500]},
                                          outcome="sent" if allowed else "dropped")
                if not allowed:
                    self._dropped += 1
                    logger.info("codr agent: notify_adam rate limit hit; dropped: %s", text[:200])
                    continue
                # Whole, here and in `_post`: the Discord client splits long
                # posts (DP-485). Only the action-log copy is capped, to fit its row.
                prefix = f"codr [{ticket}]" if ticket else "codr"
                if not await self._notify(f"{prefix}: {text}", text):
                    self.memory_manager.update_agent_action_outcome(row, "failed")
                    self._undelivered += 1

    async def _notify(self, body: str, text: str) -> bool:
        """Post a relayed `notify_adam` message and store `text` as codr's
        reply in the conversation it was posted to, so derpr's history has
        codr's side of the chat. Same path as the native tool (DP-512)."""
        target = self.cfg.get("notification_target") or {}
        if not target.get("recipient"):
            logger.warning("codr agent: no notification_target configured; not posting: %s", body[:200])
            return False
        return await post_as_persona(
            self.notification_router, self.chat_system.turn_persistence,
            persona_name=self.persona_name, user_identifier=f"agent:{self.agent_name}",
            channel=target.get("channel", "discord_channel"), recipient=str(target["recipient"]),
            body=body, reply_text=text)

    # -- waking stagr (DP-493)

    def _wake_waiting(self) -> None:
        """Wake each stagr conversation whose queued ticket has ended for good.

        `queue_codr_task` declares a `codr_ticket` deferral under the ticket
        ID, so the park row holds stagr's conversation. Each tick, every such
        park whose ticket is passed, failed, blocked or removed is settled in
        the background (`_wake_conversations`): claimed exactly once, durable
        across a restart, and reported by one continuation turn in that
        conversation, whose reply is posted after the ticket's result line.
        Polled rather than called from `_record`, so a restart between the
        attempt being logged and the wake loses nothing."""
        confirmations = getattr(self.chat_system, "confirmations", None)
        if confirmations is None:
            return
        fresh: Dict[str, Tuple[str, Any]] = {}
        keys: Dict[str, Any] = {}
        waiting = [p for p in confirmations.pending_of_kind(DEFERRAL_KIND_CODR_TICKET)
                   if p.token not in self._waking and p.token not in self._unsettled]
        if waiting:
            tasks, skipped = load_tickets(global_config.CODR_TASKS_DIR, int(self.cfg["max_attempts"]))
            attempts = self._all_attempts()
            outcomes = {tid: [str(a.get("outcome")) for a in rows] for tid, rows in attempts.items()}
            states = queue_states(tasks, outcomes)
            for park in waiting:
                tid = park.token
                if tid in skipped:
                    continue        # still in the queue, unreadable until fixed: not removed
                state, why = states.get(tid) or ((PASSED, "") if "pass" in outcomes.get(tid, []) else (REMOVED, ""))
                if state in FINAL_STATES:
                    fresh[tid] = (state, wake_result(tid, state, why, attempts.get(tid, [])))
                    keys[tid] = park.key
        self._wake_conversations(DEFERRAL_KIND_CODR_TICKET, fresh, keys,
                                 lambda tokens: f"stagr [{', '.join(tokens)}]")

    def _wake_idle_waiters(self) -> None:
        """Wake each stagr conversation with a call that found codr busy
        (DP-517, `codr_idle`). Called only on a tick that saw codr idle, so a
        codr_idle reply still owed from an earlier try (DP-518) is asked
        again only here too: its result says codr is free."""
        confirmations = getattr(self.chat_system, "confirmations", None)
        if confirmations is None:
            return
        waiting = [p for p in confirmations.pending_of_kind(DEFERRAL_KIND_CODR_IDLE)
                   if p.token not in self._waking and p.token not in self._unsettled]
        self._wake_conversations(DEFERRAL_KIND_CODR_IDLE,
                                 {p.token: ("idle", dict(IDLE_WAKE_RESULT)) for p in waiting},
                                 {p.token: p.key for p in waiting}, lambda _tokens: "stagr")

    def _wake_conversations(self, kind: str, fresh: Dict[str, Tuple[str, Any]], keys: Dict[str, Any],
                            label: Callable[[List[str]], str]) -> None:
        """One wake per stagr conversation, settling its `fresh` results
        ({token: (status, result)}, conversation in `keys`) and the replies of
        `kind` it still owes (DP-518: the turn reporting them errored or was
        cut off by a restart) as ONE batch with one continuation. Separate
        wakes of one conversation each ran a turn, and each was told only
        part of what happened (DP-517 folded only one wake's own calls).

        An owed token whose last try failed waits (`_resume_backoff`: one
        tick, doubling to 10 minutes), so a long outage neither floods the
        log nor holds the queue on every tick, unless its conversation has a
        fresh result: that turn runs anyway, and reports both."""
        now = time.monotonic()
        groups: Dict[Any, Tuple[Dict[str, Tuple[str, Any]], List[str]]] = {}
        for token, value in fresh.items():
            groups.setdefault(keys[token], ({}, []))[0][token] = value
        for decision in self.chat_system.confirmations.owed_of_kind(kind):
            token, key = decision.park.token, decision.park.key
            if token in self._waking:
                continue
            if self._resume_backoff.get(token, (0, 0.0))[1] > now and key not in groups:
                continue
            groups.setdefault(key, ({}, []))[1].append(token)
        for batch, owed in groups.values():
            self._spawn_wake(batch, owed, kind, label(list(batch) + owed))

    def _spawn_wake(self, fresh: Dict[str, Tuple[str, Any]], owed: List[str], kind: str, label: str) -> None:
        """Start one background wake for one conversation. Its tokens are
        held in `_waking` while it runs, so no ticket starts and no tick
        starts it again."""
        self._waking.update(fresh)
        self._waking.update(owed)
        run = asyncio.create_task(self._wake(fresh, owed, kind, label))
        self._wake_runs.add(run)
        run.add_done_callback(self._wake_runs.discard)

    async def _wake(self, fresh: Dict[str, Tuple[str, Any]], owed: List[str], kind: str, label: str) -> None:
        """Settle one conversation's `fresh` deferrals and run the turn it
        owes for `owed` (`ChatSystem.stream_settle_deferrals`), and post
        stagr's reply to codr's channel."""
        tokens = list(fresh) + list(owed)
        error: Optional[ErrorEvent] = None
        given_up: List[str] = []
        try:
            reply, parked, error = await self._stagr_turn(
                self.chat_system.stream_settle_deferrals(fresh, kind=kind, owed=owed))
            if reply.strip():
                line = f"{label}: {reply.strip()}"
                if parked:
                    line += "\n(stagr parked an action for your approval in its channel)"
                await self._post(line)
        except Exception:  # noqa: BLE001 — a failed wake must not stop the agent
            logger.exception("codr agent: waking stagr for %s failed", ", ".join(tokens))
        finally:
            self._waking.difference_update(tokens)
            self._mark_unsettled(tokens, kind)
            given_up = self._note_owed(tokens, kind)
        if error is not None and not error.retryable:
            # ChatSystem closed the mark: the same turn would fail the same way.
            await self._post(f"{label}: stagr's reply failed and will not be asked again: {error.message}")
        elif given_up:
            hours = float(self.cfg["max_reply_retry_seconds"]) / 3600
            await self._post(f"{label}: stagr's reply kept failing for {hours:g} h and will not be asked "
                             "again. The result is in stagr's conversation for its next turn.")

    @staticmethod
    async def _stagr_turn(events: AsyncIterator[Any]) -> Tuple[str, bool, Optional[ErrorEvent]]:
        """(reply, whether it parked an approval, its error) from a wake's events."""
        reply, parked, error = "", False, None
        async for event in events:
            if isinstance(event, PendingConfirmationEvent):
                parked = True
            elif isinstance(event, DoneEvent):
                reply = event.text or ""
            elif isinstance(event, ErrorEvent):
                error = event
        return reply, parked, error

    def _note_owed(self, tokens: List[str], kind: str) -> List[str]:
        """After a wake: back off each of `tokens` whose reply is still owed
        (the turn failed), forget the rest (DP-518). A reply still failing
        `max_reply_retry_seconds` (24 h) after its first failed try is given
        up on (the mark closed, durable) and returned. A time limit, not a
        count: what still reaches here is an outage-type failure (a failure
        that would repeat closes the mark itself, `ErrorEvent.retryable`), and
        five tries on this backoff spanned under ten minutes, far shorter
        than the outages the retry exists for (codr waits two hours). In
        memory: a restart starts the 24 h again, bounded by the row's
        retention."""
        confirmations = getattr(self.chat_system, "confirmations", None)
        if confirmations is None:
            return []
        owed = {d.park.token for d in confirmations.owed_of_kind(kind)}
        tick = float(self.schedule.get("interval") or 30)
        given_up: List[str] = []
        for token in tokens:
            if token not in owed:
                self._resume_backoff.pop(token, None)
                self._resume_since.pop(token, None)
                continue
            now = time.monotonic()
            failures = self._resume_backoff.get(token, (0, 0.0))[0] + 1
            since = self._resume_since.setdefault(token, now)
            if now - since >= float(self.cfg["max_reply_retry_seconds"]):
                self._resume_backoff.pop(token, None)
                self._resume_since.pop(token, None)
                decision = confirmations.take_owed(token, kind)
                if decision is not None:
                    confirmations.close_continuations([decision])
                given_up.append(token)
                logger.error("codr agent: stagr's reply about %s failed for %.0f s (%d tries); giving up",
                             token, now - since, failures)
                continue
            self._resume_backoff[token] = (failures, now + min(600.0, tick * 2 ** (failures - 1)))
            logger.warning("codr agent: stagr's reply about %s did not complete (try %d); asking again later",
                           token, failures)
        return given_up

    def _mark_unsettled(self, tokens: List[str], kind: str) -> None:
        """Remember each of `tokens` the wake left pending (DP-517). The
        resolve restores a park it may not settle (its persona is gone, a
        kind mismatch) rather than drop it; woken again every tick, it would
        hold `_waking` and so stop every ticket from starting until it
        expired. In memory: a restart tries each once more."""
        confirmations = getattr(self.chat_system, "confirmations", None)
        if confirmations is None:
            return
        pending = {p.token for p in confirmations.pending_of_kind(kind)}
        for token in tokens:
            if token in pending and token not in self._unsettled:
                self._unsettled.add(token)
                logger.error("codr agent: stagr's %s deferral %s was not settled; not waking it again "
                             "until DERPR restarts", kind, token)

    # -- start

    async def _start_next(self, client: OpencodeClient) -> None:
        """Start the oldest open ticket (`queue_states`), after posting, once
        each, the tickets that were skipped or will not start."""
        tasks, errors = load_tickets(global_config.CODR_TASKS_DIR, int(self.cfg["max_attempts"]))
        attempts = self._all_attempts()
        # Every attempted ticket, queued or not: a passed one whose folder is gone still counts.
        states = queue_states(tasks, {tid: [str(a.get("outcome")) for a in rows]
                                      for tid, rows in attempts.items()})
        for task_id, error in errors.items():
            await self._notice_once(task_id, f"skipped: {error}")
        for task in tasks:
            state, why = states[task.id]
            if state in NOTICE_STATES:
                await self._notice_once(task.id, f"{state}: {why}")
        for task in tasks:
            if states[task.id][0] == OPEN:
                done = attempts.get(task.id, [])
                if not await self._start(client, task, len(done) + 1, done[-1] if done else None):
                    return
                # Its project could not be prepared: try the next open ticket
                # rather than stall the whole queue behind it.

    def _task_prompt(self, task: CodrTask, attempt: int, previous: Optional[Dict[str, Any]],
                     context: Optional[Dict[str, str]] = None) -> str:
        """The prompt that starts an attempt. `context` (the first attempt in
        the ticket's session only) holds the memory files it carries."""
        title = f" {task.title}" if task.title else ""
        lines = [
            f"[Ticket `{task.id}`{title}, attempt {attempt} of {task.attempts_allowed}, "
            f"project `{task.project_name}`, started by DERPR's task queue]",
            "",
            task.text,
            "",
            f"Work only in your worktree `{task.worktree}/` (branch `{task.branch}`, cut from the main "
            f"branch of `{task.project_dir}/`), and commit there. Follow `AGENTS.md`.",
            f"Your notes on this ticket go in `memory/tickets/{task.id}.md`: what you tried, what "
            "happened, what you decided. Read it before you start. This session holds this ticket only; "
            "earlier tickets, other projects and the rest of your notes are in `memory/` when you need them.",
            f"`{NOTIFY_TOOL}` tells Adam something now without ending your turn. Your final reply is not "
            f"posted, so when you are done, tell Adam with `{NOTIFY_TOOL}` what you did and anything he "
            f"should know, then end your turn. DERPR then runs its own check in `{task.worktree}/`; you "
            "will see its output if it fails. If it passes, DERPR merges your branch into main.",
            "For an independent subtask you can use the `pool` subagent (task tool, background if you "
            "want to keep working).",
        ]
        for path in context_files(task):
            if context and context.get(path):
                lines += ["", f"`{path}`:", "```", context[path], "```"]
        if previous:
            lines += self._previous_lines(task, previous)
        return "\n".join(lines)

    @staticmethod
    def _previous_lines(task: CodrTask, previous: Dict[str, Any]) -> List[str]:
        try:
            detail = json.loads(previous.get("outcome_payload") or "{}")
        except ValueError:
            detail = {}
        lines = ["", f"The previous attempt ended `{previous.get('outcome')}`."]
        if task.reopened and previous.get("outcome") != "fail":
            # DP-531: only a reopen lets a ticket go on after such an ending.
            lines.append(f"stagr reopened this ticket for another attempt. Your branch `{task.branch}` and "
                         f"its commits are as you left them: read `git log` and `memory/tickets/{task.id}.md`, "
                         "finish what is left rather than starting over, then report and end your turn.")
        if detail.get("reason"):
            lines.append(f"Reason: {detail['reason']}")
        if detail.get("merge_conflict"):
            main = detail.get("main_branch") or "main"
            lines.append(f"The check passed, but merging `{task.branch}` into `{main}` conflicted, so "
                         f"nothing was merged. Merge `{main}` into your branch in `{task.worktree}/`, "
                         "resolve the conflicts, run the tests and commit.")
        if detail.get("check_tail"):
            lines += ["Check output (tail):", "```", detail["check_tail"], "```"]
        return lines

    async def _start(self, client: OpencodeClient, task: CodrTask, attempt: int,
                     previous: Optional[Dict[str, Any]]) -> bool:
        """Start `task` in its own session (DP-484), which its retries
        continue. True only when its project could not be prepared, so the
        caller may try the next open ticket; False once it started, or when
        nothing can start this tick (busy, locked, no persona)."""
        persona = self.chat_system.personas.get(self.persona_name)
        if persona is None:
            logger.error("codr agent: persona %r not found; not starting tasks.", self.persona_name)
            return False
        lock = workspace_lock(self.directory)
        if lock.locked():
            return False            # a chat turn is starting or running; next tick
        async with lock:
            sid = await client.find_or_create_session(ticket_session_title(self.persona_name, task.id))
            msgs = await client.turn_messages(sid)
            start = current_turn_start(msgs)
            if await client.is_busy(sid) or (start is not None and not turn_finished(msgs, start)
                                             and open_auto(msgs[start]) is not None):
                return False
            try:
                await prepare_ticket(client, task)
            except RuntimeError as e:
                # Retried every tick, but posted once: e.g. a non-repo folder
                # in the project's place needs a human.
                await self._notice_once(task.id, f"could not start: {e}")
                return True
            # Only the ticket's first prompt carries the memory files: a
            # retry's session already holds them, or its compaction summary
            # does. (Adam may have talked in the channel before it started.)
            first = not any(message_meta(m, AUTO_FIELD) for m in msgs)
            context = parse_context(await client.run_shell(context_script(task))) if first else None
            meta = {"task": task.id, "attempt": attempt, "nudges": 0, "started": time.time()}
            if task.max_seconds is not None:
                meta["max_seconds"] = task.max_seconds
            await self._prompt(client, sid, persona, self._task_prompt(task, attempt, previous, context), meta)
            await self._mirror(client, sid, task.id)
        logger.info("codr agent: started task %s attempt %d", task.id, attempt)
        return False

    async def _prompt(self, client: OpencodeClient, sid: str, persona: Any, text: str,
                      meta: Dict[str, Any]) -> None:
        body: Dict[str, Any] = {
            "parts": [{"type": "text", "text": text, "metadata": {AUTO_FIELD: meta}}],
            "system": persona.get_prompt(),
        }
        model = opencode_model(persona.get_model_name())
        if model:
            body["model"] = model
        await client.prompt_async(sid, body)
        self._progress = (None, time.monotonic())
        await self._wait_posted(client, sid, meta)

    async def _wait_posted(self, client: OpencodeClient, sid: str, meta: Dict[str, Any],
                           limit: float = 15.0) -> None:
        """Hold the caller's workspace lock until the prompt is in the session.
        `prompt_async` returns before the message is written, and a chat call
        that looks in that gap sees no running task and posts a blocking turn
        that folds into this one."""
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            msgs = await client.turn_messages(sid)
            start = current_turn_start(msgs)
            if start is not None and message_meta(msgs[start], AUTO_FIELD) == meta:
                return
            await asyncio.sleep(0.5)
        logger.warning("codr agent: prompt not visible in the session after %.0f s", limit)

    # -- watch

    def _stuck_reason(self, turn: List[Dict[str, Any]], auto: Dict[str, Any]) -> Tuple[Optional[str], bool]:
        """(reason, nudgeable). An overrun is never nudged: the attempt is out of time."""
        raw_limit = auto.get("max_seconds")
        limit = (self.cfg["max_turn_seconds"] if raw_limit is None
                 else max(raw_limit, self.cfg["min_turn_seconds"]))
        started = auto.get("started")
        started_ts = time.time() if started is None else float(started)
        # DP-518: time the model server was down does not count (`_outage`).
        if time.time() - started_ts - float(auto.get("paused") or 0) > float(limit):
            return f"the attempt ran past {int(limit)} s", False
        reason = detect_loop(turn)
        if reason:
            return reason, True
        sig, since = self._progress
        now = time.monotonic()
        current = progress_signature(turn)
        if current != sig:
            self._progress = (current, now)
        elif now - since > float(self.cfg["stall_seconds"]):
            return _STALL.format(int(self.cfg["stall_seconds"])), True
        return None, False

    async def _watch(self, client: OpencodeClient, sid: str, msgs: List[Dict[str, Any]],
                     start: int, auto: Dict[str, Any], state: Optional[Dict[str, Any]] = None) -> None:
        turn = msgs[start + 1:]
        reason, nudgeable = self._stuck_reason(turn, auto)
        if not reason:
            return
        if (reason.startswith(_STALL_PREFIX) or not nudgeable) and await self._model_server_stall(turn, state):
            # DP-518: the model server's wait, not codr's: neither a stall nor
            # time the attempt used. The span since the last progress goes
            # into `paused`, which the overrun guard leaves out, and the stall
            # clock starts again.
            now, (sig, since), current = time.monotonic(), self._progress, progress_signature(turn)
            # Only a span this process watched with no progress (not one from
            # before a restart, or one the turn moved in).
            waited = now - since if sig == current and since > 0 else 0.0
            self._progress = (current, now)
            if waited >= 1.0:
                await client.patch_part(self._auto_part(msgs[start]),
                                        **{AUTO_FIELD: {**auto, "paused": float(auto.get("paused") or 0) + waited}})
            logger.info("codr agent: task %s waits on the model server; not counted (%s)", auto.get("task"), reason)
            return
        # Held from the abort to the nudge being in the session: with the turn
        # stopped, a chat message would otherwise start a turn in between and
        # the nudge would land inside it.
        async with workspace_lock(self.directory):
            await self._stop(client, sid, msgs, start, auto, reason, nudgeable)

    async def _stop(self, client: OpencodeClient, sid: str, msgs: List[Dict[str, Any]], start: int,
                    auto: Dict[str, Any], reason: str, nudgeable: bool) -> None:
        # Re-read under `workspace_lock` so a concurrent pause() cannot be
        # overwritten or turned into a nudge/stuck outcome.
        fresh = await client.turn_messages(sid)
        fresh_start = open_task_turn(fresh)
        if fresh_start is None:
            return
        fresh_auto = open_auto(fresh[fresh_start]) or {}
        if fresh_auto.get("pause"):
            return
        await self._abort_tree(client, sid)
        start_part = self._auto_part(fresh[fresh_start])
        auto = fresh_auto
        task = next((t for t in self._tasks() if t.id == auto.get("task")), None)
        persona = self.chat_system.personas.get(self.persona_name)
        if nudgeable and int(auto.get("nudges", 0)) == 0 and task and persona:
            await client.patch_part(start_part, **{AUTO_FIELD: {**auto, "result": "nudged", "reason": reason}})
            nudge = (f"[DERPR loop guard] I stopped your turn: {reason}. Change approach rather than "
                     f"repeating it, then carry on with task `{task.id}`.")
            await self._prompt(client, sid, persona, nudge, {**auto, "nudges": 1})
            logger.info("codr agent: nudged task %s: %s", task.id, reason)
            return
        if not nudgeable:
            outcome = "timed_out"
        elif task is None:
            outcome = "aborted"
        else:
            outcome = "stuck"
        await client.patch_part(start_part, **{AUTO_FIELD: {**auto, "result": outcome, "reason": reason}})
        await self._record(auto, outcome, {"reason": reason}, task)
        if task is not None:
            await self._note_attempt(client, task, auto, outcome, {"reason": reason})

    async def _model_server_stall(self, turn: List[Dict[str, Any]], state: Optional[Dict[str, Any]]) -> bool:
        """Whether a stall is the model server's (DP-518): opencode reports the
        session retrying a failed request, or the turn waits on the model and
        the server does not answer."""
        if (state or {}).get("type") == "retry":
            return True
        return waiting_on_model(turn) and not await self._model_server_up()

    async def _model_server_up(self) -> bool:
        """Whether the model server codr uses answers: `GET <pool_url>/models`.
        The :5001 router answers that from a server that is up and 503s when
        none is (`services/inference-router`, `_serve`). No credentials: the
        opencode session's basic auth must not go to the router."""
        url = f"{str(self.cfg['pool_url']).rstrip('/')}/models"
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as http:
                async with http.get(url) as resp:
                    return resp.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            return False

    async def _outage(self, client: OpencodeClient, sid: str, ticket: Optional[str], msgs: List[Dict[str, Any]],
                      start: int, auto: Dict[str, Any], outage: str, task: CodrTask) -> None:
        """codr's turn ended because the model server was not there (DP-518,
        `provider_outage`). Not an attempt: no check runs and nothing is
        recorded. The first tick that sees it posts it once and notes when it
        began on the turn (`outage`, durable on the server like the rest of
        `AUTO_FIELD`); each tick after asks the server, and once it answers,
        the turn is closed as `inference_down` and a new one in the same
        session tells codr to carry on, with the same attempt, nudges and
        start, plus the time the server was down in `paused` (which the
        overrun guard leaves out)."""
        if ticket is not None:
            await self._mirror(client, sid, ticket, msgs)
        start_part = self._auto_part(msgs[start])
        if not auto.get("outage"):
            completed = ((_ending_message(msgs[start + 1:]).get("info") or {}).get("time") or {}).get("completed")
            # opencode stamps in epoch ms; an outage cannot begin before the attempt did.
            since = max(float(completed) / 1000 if completed else time.time(), float(auto.get("started") or 0))
            await client.patch_part(start_part, **{AUTO_FIELD: {**auto, "outage": {"since": since, "error": outage}}})
            await self._post(f"codr ticket `{task.id}` attempt {auto.get('attempt')}: the model server did not "
                             f"answer ({outage}). Not counted as an attempt; codr carries on when it answers.")
            logger.warning("codr agent: task %s attempt %s stopped by a model server outage: %s",
                           task.id, auto.get("attempt"), outage)
            return
        since = float((auto.get("outage") or {}).get("since") or time.time())
        persona = self.chat_system.personas.get(self.persona_name)
        lock = workspace_lock(self.directory)
        if persona is None or lock.locked():
            return
        if not await self._model_server_up():
            limit = float(self.cfg["max_outage_seconds"])
            if time.time() - since > limit:
                await self._give_up_outage(client, start_part, auto, outage, task, limit)
            return
        async with lock:
            # Re-read under the lock so a concurrent pause() is never undone.
            fresh = await client.turn_messages(sid)
            fresh_start = open_task_turn(fresh)
            if fresh_start is None:
                return
            fresh_auto = open_auto(fresh[fresh_start]) or {}
            if fresh_auto.get("pause"):
                return
            # A chat message Adam sent meanwhile runs a turn of its own (chat
            # takes this lock only to start one): carry on once it is done, so
            # the prompt is a turn of its own and not delivered into his.
            if await client.is_busy(sid):
                return
            await self._carry_on(
                client, sid, persona, self._auto_part(fresh[fresh_start]), fresh_auto,
                since=float((fresh_auto.get("outage") or {}).get("since") or since),
                result="inference_down", reason=outage,
                prompt=(
                    f"[DERPR] Your turn stopped because the model server did not answer ({outage}). It answers "
                    f"again now. Carry on with ticket `{task.id}` where you left off; this is still attempt "
                    f"{fresh_auto.get('attempt')}, and the outage does not count against it."
                ),
            )
        logger.info("codr agent: model server back; task %s attempt %s carries on", task.id, auto.get("attempt"))

    async def _carry_on(
        self, client: OpencodeClient, sid: str, persona: Any,
        start_part: Dict[str, Any], auto: Dict[str, Any], *,
        since: float, result: str, reason: str, prompt: str,
    ) -> Dict[str, Any]:
        """Close a non-attempt hold (`outage` or manual `pause`) and prompt a
        carry-on turn in the same session, preserving `attempt`/`nudges`/`started`
        and adding the held duration to `paused` so the overrun guard excludes
        it (DP-518, DP-519). Caller holds `workspace_lock`."""
        meta = {k: v for k, v in auto.items() if k not in ("outage", "pause")}
        meta["paused"] = float(auto.get("paused") or 0) + max(0.0, time.time() - since)
        await client.patch_part(start_part, **{AUTO_FIELD: {**auto, "result": result, "reason": reason}})
        await self._prompt(client, sid, persona, prompt, meta)
        return meta

    # -- pause / resume (DP-519)

    async def _find_open_turn(
        self, client: OpencodeClient,
    ) -> Optional[Tuple[str, Optional[str], List[Dict[str, Any]], int, Dict[str, Any]]]:
        """Newest open task turn across all of this persona's root sessions."""
        sessions = persona_sessions(await client.request("GET", "/session") or [], self.persona_name)
        for s in sorted(sessions, key=lambda s: -int((s.get("time") or {}).get("updated") or 0)):
            sid = str(s["id"])
            msgs = await client.turn_messages(sid)
            start = open_task_turn(msgs)
            if start is not None:
                auto = open_auto(msgs[start])
                if auto is not None:
                    return sid, self._ticket_of(s), msgs, start, auto
        return None

    async def pause(self) -> str:
        """Pause the currently running codr ticket to free the inference server
        (DP-519). Marks the turn paused in `derpr_auto` before aborting so a
        concurrent tick or restart never runs `_finish` on the aborted turn,
        aborts the session and any busy `pool` child sessions, and holds the
        queue until `resume()` is called."""
        ensure_opencode_supported()
        async with workspace_lock(self.directory), aiohttp.ClientSession(headers=auth_headers()) as http:
            client = OpencodeClient(http, self.directory)
            found = await self._find_open_turn(client)
            if found is None:
                self._paused_ticket = None
                raise ValueError(
                    "codr has no running ticket to pause (use action='stop' to stop the agent while idle)."
                )
            sid, ticket, msgs, start, auto = found
            task_id = str(auto.get("task") or ticket or "unknown")
            if auto.get("pause"):
                self._paused_ticket = task_id
                raise ValueError(f"codr ticket '{task_id}' is already paused.")
            status = await client.request("GET", "/session/status") or {}
            end = turn_end(msgs, start)
            state = status.get(sid) or {}
            compaction_died = (state.get("type", "idle") == "idle"
                               and bool(failed_compaction(msgs[start + 1:end])))
            ended = end < len(msgs) or turn_finished(msgs, start) or compaction_died
            is_outage = bool(auto.get("outage")) or (ended and provider_outage(msgs[start + 1:end]) is not None)
            if ended and not is_outage:
                raise ValueError(
                    f"codr ticket '{task_id}' has already finished its turn and is awaiting its check."
                )
            now = time.time()
            paused_acc = float(auto.get("paused") or 0)
            if auto.get("outage"):
                outage_since = float((auto.get("outage") or {}).get("since") or now)
                paused_acc += max(0.0, now - outage_since)
            updated_auto: Dict[str, Any] = {k: v for k, v in auto.items() if k != "outage"}
            updated_auto["pause"] = {"since": now}
            if paused_acc:
                updated_auto["paused"] = paused_acc
            # Patch BEFORE aborting: a tick or restart seeing the aborted turn
            # must see `pause` already set and never run `_finish`.
            await client.patch_part(self._auto_part(msgs[start]), **{AUTO_FIELD: updated_auto})
            aborted_children = await self._abort_tree(client, sid)
            self._progress = (None, 0.0)
            self._paused_ticket = task_id
            if ticket is not None:
                await self._mirror(client, sid, ticket)
        await self._post(
            f"codr ticket `{task_id}` attempt {auto.get('attempt')}: paused. Queue held until resumed."
        )
        logger.info("codr agent: paused task %s attempt %s (aborted %d child session(s))",
                    task_id, auto.get("attempt"), aborted_children)
        extra = f" (and {aborted_children} child session(s))" if aborted_children else ""
        return f"Paused codr ticket '{task_id}' (attempt {auto.get('attempt')}){extra}. Queue is held until resumed."

    async def resume(self) -> str:
        """Resume a manually paused codr ticket in the same session (DP-519),
        reusing `_carry_on` so no attempt is used and paused time is excluded
        from `max_seconds`."""
        ensure_opencode_supported()
        async with workspace_lock(self.directory), aiohttp.ClientSession(headers=auth_headers()) as http:
            client = OpencodeClient(http, self.directory)
            found = await self._find_open_turn(client)
            if found is None or not found[4].get("pause"):
                self._paused_ticket = None
                raise ValueError("codr has no paused ticket to resume.")
            sid, ticket, msgs, start, auto = found
            task_id = str(auto.get("task") or ticket or "unknown")
            task = next((t for t in self._tasks() if t.id == auto.get("task")), None)
            if task is None:
                await self._finish(client, sid, ticket, msgs[:turn_end(msgs, start)], start, auto)
                self._paused_ticket = None
                return (f"Ticket '{task_id}' is no longer in the queue; closed as aborted "
                        "and freed the queue.")
            persona = self.chat_system.personas.get(self.persona_name)
            if persona is None:
                raise ValueError(f"Persona '{self.persona_name}' not found; cannot resume.")
            if await client.is_busy(sid):
                raise ValueError(
                    f"codr ticket '{task.id}' session is currently busy; try resuming once that turn finishes."
                )
            since = float((auto.get("pause") or {}).get("since") or time.time())
            await self._carry_on(
                client, sid, persona, self._auto_part(msgs[start]), auto,
                since=since, result="paused", reason="paused by operator",
                prompt=(
                    f"[DERPR] Your turn was paused by the operator. Carry on with ticket `{task.id}` "
                    f"where you left off; this is still attempt {auto.get('attempt')}, and the pause "
                    "does not count against it."
                ),
            )
            self._paused_ticket = None
            if ticket is not None:
                await self._mirror(client, sid, ticket)
        await self._post(f"codr ticket `{task.id}` attempt {auto.get('attempt')}: resumed.")
        logger.info("codr agent: resumed task %s attempt %s", task.id, auto.get("attempt"))
        return f"Resumed codr ticket '{task.id}' (attempt {auto.get('attempt')})."

    async def _abort_tree(self, client: OpencodeClient, sid: str) -> int:
        """Abort `sid` and any busy descendant (`pool` subagent) sessions, then
        wait for all of them to go idle. Returns how many children were aborted."""
        await client.abort(sid)
        sessions = await client.request("GET", "/session") or []
        status = await client.request("GET", "/session/status") or {}
        busy_children = [cid for cid in descendant_sessions(sessions, sid)
                         if (status.get(cid) or {}).get("type", "idle") != "idle"]
        for cid in busy_children:
            await client.abort(cid)
        await self._wait_all_idle(client, [sid, *busy_children])
        return len(busy_children)

    async def _wait_all_idle(self, client: OpencodeClient, sids: List[str], limit: float = 20.0) -> None:
        tracked = set(sids)
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            status = await client.request("GET", "/session/status") or {}
            if not any((status.get(s) or {}).get("type", "idle") != "idle" for s in tracked):
                return
            await asyncio.sleep(1.0)

    async def _give_up_outage(self, client: OpencodeClient, start_part: Dict[str, Any], auto: Dict[str, Any],
                              outage: str, task: CodrTask, limit: float) -> None:
        """The model server has not answered DERPR's probe for `limit` s
        (`max_outage_seconds`). The probe runs from DERPR's host, not codr's,
        so it may never see a server codr can reach; waiting on it without end
        would hold the whole queue. The attempt ends `outage_timeout`, which
        like any non-`fail` outcome ends the ticket for good: Adam is told
        (`_record`), stagr is woken, and the queue moves on. Re-queue the
        ticket to try it again."""
        reason = (f"the model server did not answer DERPR for {int(limit) // 60} min ({outage}); "
                  "re-queue the ticket once it is back")
        await client.patch_part(start_part, **{AUTO_FIELD: {**auto, "result": "outage_timeout", "reason": reason}})
        await self._record(auto, "outage_timeout", {"reason": reason}, task)
        await self._note_attempt(client, task, auto, "outage_timeout", {"reason": reason})
        logger.error("codr agent: task %s gave up after a %d s model server outage", task.id, int(limit))

    async def _wait_idle(self, client: OpencodeClient, sid: str, limit: float = 20.0) -> None:
        await self._wait_all_idle(client, [sid], limit=limit)

    @staticmethod
    def _auto_part(message: Dict[str, Any]) -> Dict[str, Any]:
        return next(p for p in message.get("parts", []) if AUTO_FIELD in part_meta(p))

    # -- finish

    async def _finish(self, client: OpencodeClient, sid: str, ticket: Optional[str],
                      msgs: List[Dict[str, Any]], start: int, auto: Dict[str, Any]) -> None:
        if ticket is not None:
            # The turn's last steps, before its result is posted (and the
            # catch-up for a turn that ended while DERPR was down).
            await self._mirror(client, sid, ticket, msgs)
        task = next((t for t in self._tasks() if t.id == auto.get("task")), None)
        final = _final_reply(msgs[start + 1:])
        reply = "\n".join(p.get("text", "") for p in final.get("parts", [])
                          if p.get("type") == "text" and not p.get("synthetic")).strip()
        error = ((_ending_message(msgs[start + 1:]).get("info") or {}).get("error") or {})
        detail: Dict[str, Any] = {"reply": reply[:600]}
        if task is None:
            outcome, detail["reason"] = "aborted", f"task {auto.get('task')!r} is no longer in the queue"
        else:
            outcome = await self._check(client, task, detail)
        if error:
            detail["turn_error"] = f"{error.get('name', 'error')} {(error.get('data') or {}).get('message', '')}".strip()
        # Claim before recording and posting, so a crash cannot post twice.
        await client.patch_part(self._auto_part(msgs[start]), **{AUTO_FIELD: {**auto, "result": outcome}})
        await self._record(auto, outcome, detail, task)
        if task is not None:
            await self._note_attempt(client, task, auto, outcome, detail)

    async def _check(self, client: OpencodeClient, task: CodrTask, detail: Dict[str, Any]) -> str:
        """Run the check in the ticket's worktree and, if it passes, merge the
        branch (`merge_script`). Fills `detail`; returns the outcome. A merge
        that does not go through makes the attempt a `fail`."""
        output = await client.run_shell(
            check_script(task, int(self.cfg["check_timeout_seconds"])),
            timeout=aiohttp.ClientTimeout(total=int(self.cfg["check_timeout_seconds"]) + 60))
        passed, body = parse_check(output)
        detail["check_tail"] = body[-CHECK_TAIL_CHARS:]
        if not passed:
            return "fail"
        merged, main, problem = parse_merge(await client.run_shell(merge_script(task)))
        detail["main_branch"] = main
        if merged:
            detail["merged"] = merged
            return "pass"
        detail["reason"] = problem.split("\n", 1)[0]
        detail["merge_conflict"] = "conflicted" in detail["reason"]
        detail["check_tail"] = problem[-CHECK_TAIL_CHARS:]
        return "fail"

    async def _note_attempt(self, client: OpencodeClient, task: CodrTask, auto: Dict[str, Any],
                            outcome: str, detail: Dict[str, Any]) -> None:
        """One line in `memory/tickets/<id>.md` per recorded attempt. Best
        effort: the attempt is already recorded and posted."""
        line = f"- attempt {auto.get('attempt')}: {outcome}"
        if detail.get("merged"):
            line += f", merged into `{detail.get('main_branch')}` as {detail['merged']}"
        elif detail.get("reason"):
            line += f": {detail['reason']}"
        try:
            out = await client.run_shell(ticket_note_script(task.id, line))
        except Exception as e:  # noqa: BLE001 — the note must not undo the recorded attempt
            out = str(e)
        if _NOTED_MARK not in out:
            logger.warning("codr agent: could not note %s attempt %s in memory/: %s",
                           task.id, auto.get("attempt"), out[-300:])

    def _fit_payload(self, detail: Dict[str, Any]) -> Dict[str, Any]:
        """Shrink `detail` until its stored (escaped) form fits the action
        log's cap. Cut as stored, the JSON would not parse and the next
        attempt's prompt would lose the reason and the check output. The reply
        goes first (the next prompt does not use it), then the start of the
        check output (its end says what failed)."""
        detail = dict(detail)
        for field, keep_end in (("reply", False), ("check_tail", True)):
            while detail.get(field):
                over = len(json.dumps(detail, default=str, ensure_ascii=True)) - self.MAX_PAYLOAD_CHARS
                if over <= 0:
                    return detail
                value = detail[field]
                cut = max(over, 50)
                detail[field] = value[cut:] if keep_end else value[:-cut]
        return detail

    async def _record(self, auto: Dict[str, Any], outcome: str, detail: Dict[str, Any],
                      task: Optional[CodrTask]) -> None:
        task_id = str(auto.get("task"))
        seconds = int(time.time() - float(auto.get("started") or time.time()))
        detail = {**detail, "seconds": seconds, "nudges": int(auto.get("nudges", 0))}
        action_id = self._log_task_root(
            ATTEMPT_ACTION, trigger_context=attempt_context(task_id),
            action_payload={"task": task_id, "attempt": auto.get("attempt")},
            contexts=[("task", task_id)])
        self._finalize_action(action_id, outcome, self._fit_payload(detail))
        total = task.attempts_allowed if task else "?"
        title = f" ({task.title})" if task and task.title else ""
        line = (f"codr task `{task_id}`{title} attempt {auto.get('attempt')}/{total}: **{outcome.upper()}** "
                f"({seconds // 60} min)")
        if detail.get("merged") and task:
            line += f", merged into `{task.project_name}` {detail.get('main_branch')}"
        why = detail.get("reason") or ("" if outcome == "pass" else check_verdict(str(detail.get("check_tail") or "")))
        if why:
            line += f": {why}"
        if self._dropped:
            line += f" ({self._dropped} notify_adam message(s) dropped by the rate limit)"
            self._dropped = 0
        if self._undelivered:
            line += f" ({self._undelivered} notify_adam message(s) failed to post)"
            self._undelivered = 0
        if task is not None:
            line += "\n" + self._project_progress(task.project_name)
        await self._post(line)
        self._channel_note(task_id, auto, line, detail)
        logger.info("codr agent: task %s attempt %s -> %s", task_id, auto.get("attempt"), outcome)

    def _project_progress(self, project: str) -> str:
        """Where `project` stands, for the result line (DP-525): its queued
        tickets passed, ended for good, and still to run."""
        tasks = [t for t in self._tasks() if t.project_name == project]
        states = queue_states(tasks, {tid: [str(a.get("outcome")) for a in rows]
                                      for tid, rows in self._all_attempts().items()})
        counts = {"passed": 0, "failed": 0, "queued": 0}
        for t in tasks:
            state = states[t.id][0]
            counts["passed" if state == PASSED else "failed" if state in (FAILED, BLOCKED) else "queued"] += 1
        return f"`{project}`: " + " · ".join(f"{n} {k}" for k, n in counts.items())

    def _channel_note(self, task_id: str, auto: Dict[str, Any], line: str, detail: Dict[str, Any]) -> None:
        """The attempt's result in the ticket's channel (DP-484), under the
        turn it closes, with the check output when it failed."""
        body = line
        if detail.get("check_tail") and not detail.get("merged"):
            body += f"\n\nCheck output (tail):\n```\n{detail['check_tail']}\n```"
        try:
            self.chat_system.turn_persistence.upsert_keyed_row(
                platform_message_id=f"codr-attempt:{task_id}:{auto.get('attempt')}",
                persona_name=self.persona_name, user_identifier=f"agent:{self.agent_name}",
                channel=ticket_channel(task_id), role="assistant", author_name="DERPR",
                content=body, timestamp=datetime.now(timezone.utc))
        except Exception as e:  # noqa: BLE001 — the attempt is already recorded and posted
            logger.warning("codr agent: attempt note for %s not stored in its channel: %r", task_id, e)
