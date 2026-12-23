# src/interfaces/infra_panel.py
"""Portal INFRA panel: operator access to the Proxmox tools (DP-439).

The panel is a second *caller* of the existing ``proxmox`` tools, not a second
implementation of them. Every read and every action goes through
``ToolManager.execute_tool`` against the handlers ``ProxmoxIntegration``
registered, so the panel and ``hypr`` share guest resolution, unit discovery,
the :5001 contender logic, the node SSH gate — and its failure modes.

What differs is who approves. A ``hypr`` write is parked by ConfirmationManager
for a human; a panel action *is* the human, authenticated by the operator token
(the control-plane middleware gates every POST). Parking it would ask the
operator to approve their own click. The audit row the adapter writes for each
action is what keeps it on the record.

DP-465 adds the sandbox boxes' network switches the same way: the ``stagr``
tools ``sandbox_net_status`` (read) and ``set_sandbox_net`` (action). A switch
that would cut live connections, or put a box's LAN and WAN on together,
answers ``status: "confirm"`` and changes nothing; the client shows why and
re-sends with ``confirm``.

DP-532 adds ``copy_codr_to_dt21``: the latest codr ticket's project copied
into the dt21 folder, stagr's LAN turned on just for it.

DP-536 adds ``hypr``'s HuggingFace provisioning: ``install_model`` is an action
like the others, and ``hf_search`` / ``hf_files`` / ``install_status`` are
*lookups* — reads that take an argument, so they are not part of the polled
status and run only on request. A lookup reaches HuggingFace or the node, so it
is a POST (operator-gated by the same middleware) but writes no audit row.
``install_model`` and a cold-tier ``set_active_model`` declare a deferral so a
``hypr`` conversation is resumed when the node job ends; a panel call has no
conversation to resume, so the declaration is stripped here and the node's
completion ping finds nothing parked, which it already treats as normal.

DP-540 adds the LOGS panel's two lookups, ``list_containers`` and
``container_logs``. Logs hold customer mail and prompts, so they must stay
lookups (operator-gated POSTs) and never join the open status GET.

DP-556 joins measured speed and battery scores onto the ``list_models`` rows
from ``config/model_benchmarks.json``. Display only: the tool result ``hypr``
reads is unchanged.

``offered`` is the exposure policy for this caller (DP-404): the fixed set
below, intersected with what is actually registered. A tool outside it is
refused by ``execute_tool`` itself, so the route cannot be used to reach an
arbitrary handler by naming it.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, Optional, Tuple

from config.global_config import CONFIG_DIR
from src.deferral_kinds import without_declaration

if TYPE_CHECKING:
    from src.tools.tool_manager import ToolManager

logger = logging.getLogger(__name__)

BENCHMARKS_FILE = CONFIG_DIR / "model_benchmarks.json"

#: Reads the status route gathers. Ungated tools — the same ones a persona may
#: call without a park.
INFRA_READS: Tuple[str, ...] = ("pve_status", "gpu_status", "list_models", "sandbox_net_status")

#: Action → the request fields it accepts. Anything else in the body is refused
#: rather than ignored, so a client bug cannot quietly act on the wrong guest.
#: Guests are addressed by vmid + kind, both read from ``pve_status`` by the
#: client; the handler re-resolves them on the node before acting.
INFRA_ACTIONS: Dict[str, FrozenSet[str]] = {
    "start_guest": frozenset({"vmid", "kind", "name"}),
    "stop_guest": frozenset({"vmid", "kind", "name"}),
    "reboot_guest": frozenset({"vmid", "kind", "name"}),
    "set_active_model": frozenset({"name"}),
    "reboot_node": frozenset(),
    "set_sandbox_net": frozenset({"box", "zone", "state", "confirm"}),
    "copy_codr_to_dt21": frozenset(),
    # sha256: the digest the operator approved; the handler refuses a mismatch.
    "install_model": frozenset({"repo", "file", "name", "contextsize", "kv_precision", "sha256"}),
}

#: Lookup → the request fields it accepts (DP-536). Reads with an argument,
#: run on request rather than polled, and not audited.
INFRA_LOOKUPS: Dict[str, FrozenSet[str]] = {
    "hf_search": frozenset({"query", "limit"}),
    "hf_files": frozenset({"repo"}),
    "install_status": frozenset({"job_id"}),
    "list_containers": frozenset(),
    "container_logs": frozenset({"container", "lines"}),
}

#: What each request still needs once its fields are well-typed.
_REQUIRED: Dict[str, Tuple[str, ...]] = {
    "set_active_model": ("name",),
    "set_sandbox_net": ("box", "zone", "state"),
    "install_model": ("repo", "file", "name", "kv_precision", "sha256"),
    "hf_search": ("query",),
    "hf_files": ("repo",),
    "install_status": ("job_id",),
    "container_logs": ("container",),
}

INFRA_TOOLS: FrozenSet[str] = (
    frozenset(INFRA_READS) | frozenset(INFRA_ACTIONS) | frozenset(INFRA_LOOKUPS)
)


def _offered(tool_manager: "ToolManager") -> FrozenSet[str]:
    registered = {
        t.get("function", {}).get("name")
        for t in tool_manager.get_tool_definitions()
    }
    return INFRA_TOOLS & frozenset(n for n in registered if n)


def _unwrap(envelope: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten execute_tool's ``{'result': …}`` / ``{'error': …}`` envelope into
    the handler's own ``{'status': 'ok'|'error', …}`` shape."""
    if "error" in envelope:
        return {"status": "error", "message": str(envelope["error"])}
    result = without_declaration(envelope).get("result")
    if isinstance(result, dict):
        return result
    return {"status": "error", "message": f"unexpected tool result: {result!r}"}


def _load_benchmarks() -> Dict[str, Any]:
    """The measured numbers by unit; ``{}`` if unreadable, so the model list
    itself never depends on them."""
    try:
        units = json.loads(BENCHMARKS_FILE.read_text(encoding="utf-8"))["units"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning("model benchmarks unreadable: %s", e)
        return {}
    return units if isinstance(units, dict) else {}


def _with_benchmarks(models: Dict[str, Any]) -> Dict[str, Any]:
    """``models`` with ``bench`` on each measured row. A unit that now serves a
    different model gets none: the numbers belong to the old one. ``size_bytes``
    is compared too because ``file`` is a basename, and a stock model and its
    abliterated build can share one."""
    rows = models.get("models")
    if not isinstance(rows, list):
        return models
    units = _load_benchmarks()
    out = []
    for row in rows:
        entry = units.get(row.get("unit"))
        if isinstance(entry, dict) and all(
            entry.get(k) and entry[k] == row.get(k) for k in ("file", "size_bytes")
        ):
            row = {**row, "bench": {k: entry[k] for k in ("speed", "battery") if k in entry}}
        out.append(row)
    return {**models, "models": out}


async def read_status(tool_manager: "ToolManager") -> Dict[str, Any]:
    """Run the reads concurrently; each section succeeds or fails alone."""
    offered = _offered(tool_manager)
    envelopes = await asyncio.gather(*(
        tool_manager.execute_tool(name, offered) for name in INFRA_READS
    ))
    pve, gpu, models, net = (_unwrap(e) for e in envelopes)
    return {"pve": pve, "gpu": gpu, "models": _with_benchmarks(models), "net": net}


def validate_action(body: Any) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    """``(action, args, error)`` for a POST body. Exactly one of action/error is
    set. Values are coerced to strings; the handler validates their content."""
    return _validate(body, "action", INFRA_ACTIONS)


def validate_lookup(body: Any) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    """``(lookup, args, error)`` for a lookup body, as ``validate_action``."""
    return _validate(body, "lookup", INFRA_LOOKUPS)


def _validate(
    body: Any, key: str, table: Dict[str, FrozenSet[str]],
) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    if not isinstance(body, dict):
        return None, {}, "body must be a JSON object"
    action = body.get(key)
    if not isinstance(action, str) or action not in table:
        return None, {}, f"{key} must be one of {sorted(table)}"
    allowed = table[action]
    extra = sorted(set(body) - allowed - {key})
    if extra:
        return None, {}, f"{action} does not accept {extra}"
    args: Dict[str, Any] = {}
    for key in allowed:
        value = body.get(key)
        if value is None:
            continue
        if key == "confirm" and isinstance(value, bool):
            args[key] = value
            continue
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            return None, {}, f"{key} must be a string"
        args[key] = str(value)
    missing = _missing(action, args)
    if missing:
        return None, {}, missing
    return action, args, None


def _missing(action: str, args: Dict[str, Any]) -> Optional[str]:
    """What a well-typed body still lacks for its action, or None."""
    if action.endswith("_guest") and not (args.get("vmid") or args.get("name")):
        return f"{action} requires vmid (with kind) or name"
    required = _REQUIRED.get(action, ())
    if not all(args.get(k) for k in required):
        names = list(required)
        listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
        return f"{action} requires {listed}"
    return None


async def run_action(
    tool_manager: "ToolManager", action: str, args: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute one validated action through the registered handler."""
    return _unwrap(await tool_manager.execute_tool(action, _offered(tool_manager), **args))


async def run_lookup(
    tool_manager: "ToolManager", lookup: str, args: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute one validated lookup. The same chokepoint as an action; the
    difference is only that the route writes no audit row for it."""
    return await run_action(tool_manager, lookup, args)
