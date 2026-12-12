"""DP-540: the LOGS panel's two reads, and the node verb behind them."""

from __future__ import annotations

import shutil
import subprocess
from typing import List, Sequence

import pytest

from config import global_config
from src.proxmox.artifacts import NET_SERVICES_DIR
from src.proxmox.container_logs import DOCKER_LOGS, ContainerLogsHandler
from src.proxmox.ssh import SSHResult
from src.security.scrubber import get_scrubber, reset_scrubber

_BASH = shutil.which("bash")


class Runner:
    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "") -> None:
        self.calls: List[List[str]] = []
        self._result = SSHResult(returncode, stdout, stderr)

    async def run(self, argv: Sequence[str]) -> SSHResult:
        self.calls.append(list(argv))
        return self._result


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(global_config, "PVE_TOOLS_ENABLED", True)
    reset_scrubber()
    yield
    reset_scrubber()


def _handler(runner: Runner) -> ContainerLogsHandler:
    return ContainerLogsHandler(runner)  # type: ignore[arg-type]


async def test_containers_are_parsed_and_sorted():
    runner = Runner("gatus|running|Up 9 days|twinproduction/gatus:latest\n"
                    "chatbot|exited|Exited (0) 2 hours ago|ghcr.io/x/y:latest")
    res = await _handler(runner)._list_containers()
    assert res["status"] == "ok"
    assert [c["name"] for c in res["containers"]] == ["chatbot", "gatus"]
    assert res["containers"][0] == {"name": "chatbot", "state": "exited",
                                    "status": "Exited (0) 2 hours ago", "image": "ghcr.io/x/y:latest"}


async def test_lines_are_split_from_their_stamps_and_stripped_of_colour():
    runner = Runner("2026-12-12T09:18:21.642482406Z \x1b[31mred\x1b[0m line\n"
                    "2026-12-12T09:18:22Z   indented\n"
                    "2026-12-12T09:18:23Z ")
    res = await _handler(runner)._container_logs("chatbot", "200")
    assert runner.calls == [[DOCKER_LOGS, "tail", "chatbot", "200"]]
    assert res["lines"] == [
        {"ts": "2026-12-12T09:18:21.642482406Z", "text": "red line"},
        {"ts": "2026-12-12T09:18:22Z", "text": "  indented"},
        {"ts": "2026-12-12T09:18:23Z", "text": ""},
    ]


async def test_the_fragment_left_by_the_byte_cap_is_dropped():
    res = await _handler(Runner("lf of a long line\n2026-12-12T09:18:22Z whole"))._container_logs("chatbot")
    assert [ln["text"] for ln in res["lines"]] == ["whole"]


async def test_secrets_are_redacted_even_in_a_log_past_the_pattern_scan_limit():
    get_scrubber().register("hunter2-hunter2", "SOME_KEY")
    filler = "\n".join(f"2026-12-12T09:18:22Z {'x' * 100}" for _ in range(2000))
    res = await _handler(Runner(
        f"2026-12-12T09:18:21Z pw hunter2-hunter2 key sk-{'a' * 30}\n{filler}"))._container_logs("chatbot")
    assert res["lines"][0]["text"] == "pw [REDACTED:SOME_KEY] key [REDACTED:pattern]"


@pytest.mark.parametrize("name,lines", [
    ("--details", 10), ("a b", 10), ("../x", 10), ("", 10),
    ("chatbot", 0), ("chatbot", 5001), ("chatbot", "all"),
])
async def test_bad_arguments_never_reach_the_node(name, lines):
    runner = Runner()
    res = await _handler(runner)._container_logs(name, lines)
    assert res["status"] == "error"
    assert runner.calls == []


async def test_a_docker_failure_carries_dockers_message():
    runner = Runner("Error response from daemon: No such container: nope", returncode=1)
    res = await _handler(runner)._container_logs("nope")
    assert res["status"] == "error"
    assert "No such container: nope" in res["message"]


@pytest.mark.skipif(_BASH is None, reason="needs bash to run the verb")
@pytest.mark.parametrize("args,expected", [
    (["list"], "100 -- docker ps -a --format {{.Names}}|{{.State}}|{{.Status}}|{{.Image}}"),
    (["tail", "chatbot", "50"],
     '100 -- sh -c docker logs --timestamps --tail "$1" "$2" 2>&1 _ 50 chatbot'),
    (["tail", "chatbot", "5001"], None),
    (["tail", "--details", "50"], None),
    (["tail", "chatbot"], None),
    (["rm", "chatbot"], None),
    ([], None),
])
def test_the_node_verb_runs_only_its_two_reads(tmp_path, args, expected):
    """The real script, with `pct` replaced by a function that echoes its argv."""
    source = (NET_SERVICES_DIR / "derpr-docker-logs").read_text(encoding="utf-8")
    stubbed = source.replace("exec pct exec", "pct exec").replace(
        "set -euo pipefail\n", 'set -euo pipefail\npct() { shift; echo "PCT $*"; }\n', 1)
    script = tmp_path / "verb.sh"
    script.write_text(stubbed, encoding="utf-8", newline="\n")
    proc = subprocess.run([str(_BASH), str(script), *args], capture_output=True, text=True)
    if expected is None:
        assert proc.returncode != 0 and "PCT" not in proc.stdout
    else:
        assert proc.stdout.strip() == f"PCT {expected}"
