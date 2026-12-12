"""Docker containers and their logs, for the portal's LOGS panel (DP-540).

Every production container runs in CT100 on host ``derpr``. Both reads go over
the *second* node key (``PVE_NET_SSH_*``, DP-465) to one read-only node verb,
``services/sandbox-net/derpr-docker-logs``, through ``run_node_command`` like
every other node call. The chatbot deliberately does not mount the docker
socket: that would make it root on CT100.

Log text is whatever a container printed, so it is scrubbed of known secrets
here, line by line, after the pieces docker splits a long line into are joined,
and ``container_logs`` is ``produces_untrusted``. No persona ships with either.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from src.proxmox.ssh import SSHRunner, derpr_host_runner, run_node_command
from src.security.scrubber import MAX_PATTERN_SCAN_LEN, get_scrubber, redact_patterns

if TYPE_CHECKING:
    from src.tools.tool_manager import ToolManager

DOCKER_LOGS = "/usr/local/sbin/derpr-docker-logs"
DEFAULT_LINES = 500
#: Mirrors the node verb's own limit.
MAX_LINES = 5000

#: The same gate as the wrapper and the node verb.
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
#: ``docker logs --timestamps`` puts an RFC 3339 UTC stamp before every line.
_STAMP_RE = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z) ?(.*)", re.S)
#: Docker stores a line in 16 KiB pieces and stamps each one, so a long line
#: arrives with stamps inside it. The slack covers a character split between two
#: pieces, which decodes to longer replacement characters.
_PIECE_RE = re.compile(
    rb"(.{16384,16400}?)\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{9}Z(?: |$)", re.S)
#: Terminal colour and cursor sequences.
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _error(message: str) -> Dict[str, Any]:
    return {"status": "error", "message": message}


def _scrub(text: str) -> str:
    text = str(get_scrubber().scrub(text))
    # The scrubber skips its pattern pass on strings this long; logs need it.
    return redact_patterns(text) if len(text) > MAX_PATTERN_SCAN_LEN else text


def _join_pieces(text: str) -> str:
    """Drop the stamps docker put inside a long line. Runs before the scrub: a
    stamp in the middle of a secret would hide it."""
    data = text.encode("utf-8")
    out, pos = [], 0
    while m := _PIECE_RE.match(data, pos):
        out.append(m.group(1))
        pos = m.end()
    return (b"".join(out) + data[pos:]).decode("utf-8") if out else text


def _failure(res: Dict[str, Any]) -> Dict[str, Any]:
    """Docker's own words when it gave any: the verb merges them into stdout."""
    # Scrub before cutting: half a secret is not recognised.
    said = (_scrub(str(res.get("stderr") or "")).strip()
            or _scrub(str(res.get("stdout") or "")).strip()[-500:])
    message = _scrub(str(res.get("message") or "unknown error"))
    return _error(f"{message}: {said}" if said else message)


def _parse_lines(stdout: str) -> List[Dict[str, Optional[str]]]:
    """``{"ts", "text"}`` per line. A first line without a stamp is what the
    node's byte cap left of a longer one, so it is dropped."""
    out: List[Dict[str, Optional[str]]] = []
    for i, raw in enumerate(stdout.split("\n") if stdout else []):
        m = _STAMP_RE.fullmatch(raw)
        if m is None and i == 0:
            continue
        ts, text = (m.group(1), _join_pieces(m.group(2))) if m else (None, raw)
        out.append({"ts": ts, "text": _scrub(_ANSI_RE.sub("", text).rstrip("\r"))})
    return out


class ContainerLogsHandler:
    def __init__(self, runner: SSHRunner | None = None) -> None:
        self._ssh = runner

    def register(self, manager: "ToolManager") -> None:
        manager.register("list_containers", self._list_containers)
        manager.register("container_logs", self._container_logs)

    async def _run(self, *args: str) -> Dict[str, Any]:
        return await run_node_command(
            self._ssh or derpr_host_runner(), [DOCKER_LOGS, *args], exit_label="derpr-docker-logs")

    async def _list_containers(self) -> Dict[str, Any]:
        res = await self._run("list")
        if res.get("status") != "ok":
            return _failure(res)
        containers = []
        for line in str(res.get("stdout") or "").splitlines():
            parts = line.split("|")
            if len(parts) == 4:
                containers.append(dict(zip(("name", "state", "status", "image"), parts)))
        return {"status": "ok", "containers": sorted(containers, key=lambda c: c["name"])}

    async def _container_logs(self, container: str, lines: int | str = DEFAULT_LINES) -> Dict[str, Any]:
        if not _NAME_RE.fullmatch(str(container)):
            return _error(f"not a container name: {container!r}")
        try:
            count = int(lines)
        except (TypeError, ValueError):
            count = 0
        if not 1 <= count <= MAX_LINES:
            return _error(f"lines must be a whole number from 1 to {MAX_LINES}, got {lines!r}")
        res = await self._run("tail", str(container), str(count))
        if res.get("status") != "ok":
            return _failure(res)
        return {"status": "ok", "container": container, "lines": _parse_lines(str(res.get("stdout") or ""))}
