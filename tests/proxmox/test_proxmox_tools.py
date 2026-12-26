"""Unit tests for the Proxmox management tools (DP-262).

No network: a FakeRunner records the argv each tool sends and returns canned
results, so we assert on the exact commands + the disabled/validation guards.
"""

from __future__ import annotations

import json
from typing import List, Sequence
from unittest.mock import AsyncMock

import pytest

from config import global_config
from src.proxmox.handler import (
    ProxmoxToolHandler, _MODELS_SCRIPT as MODELS_SCRIPT, _TIER_SCRIPT as TIER_SCRIPT,
)
from src.proxmox.ssh import SSHError, SSHResult, SSHRunner, _reject_bad_args, derpr_host_runner


#: /sys/class/drm on the GPU CT: one card, its connector nodes, the render node.
DEFAULT_DRM = "\n".join(
    ["card1", "card1-DP-1", "card1-DP-2", "card1-Writeback-1", "renderD128", "version"]
)

#: R9700, as measured on the live box: 32 GiB total, a model already resident.
DEFAULT_VRAM = {"card1": (34208743424, 29990813696)}


class FakeRunner:
    """Stand-in for SSHRunner: records calls, returns queued/canned results."""

    def __init__(
        self,
        result: SSHResult | None = None,
        drm: str | None = None,
        vram: dict[str, tuple[int, int]] | None = None,
        tiers: dict | str | None = None,
        inventory: dict | str | None = None,
        activate: SSHResult | None = None,
    ) -> None:
        self.calls: List[List[str]] = []
        self._result = result or SSHResult(0, "ok-stdout", "")
        self._drm = DEFAULT_DRM if drm is None else drm
        # card -> (total_bytes, used_bytes); a card absent here has no mem_info.
        self._vram = DEFAULT_VRAM if vram is None else vram
        # DP-340: gguf basename -> tier entry. None means this node has no
        # `derpr-model-tier` at all. A str means "exited 0 and said this".
        self._tiers = tiers
        # DP-538: `derpr-models list`, same None/str convention.
        self._inventory = inventory
        self._activate = activate or SSHResult(0, '{"state": "queued"}', "")

    @staticmethod
    def _answer(payload: dict | str | None) -> SSHResult:
        if payload is None:
            return SSHResult(1, "", "derpr-pve: not allowed")
        return SSHResult(0, payload if isinstance(payload, str) else json.dumps(payload), "")

    async def run(self, argv: Sequence[str]) -> SSHResult:
        a = list(argv)
        self.calls.append(a)
        if a[:2] == [TIER_SCRIPT, "list"]:
            if isinstance(self._tiers, dict):
                return self._answer({"status": "ok", "models": list(self._tiers.values())})
            return self._answer(self._tiers)
        if a[:2] == [TIER_SCRIPT, "promote"]:
            return SSHResult(0, json.dumps({
                "job_id": a[3], "state": "queued", "step": "starting",
                "file": a[2], "kind": "promote",
            }), "")
        if a[:2] == [MODELS_SCRIPT, "list"]:
            return self._answer(self._inventory)
        if a[:2] == [MODELS_SCRIPT, "activate"]:
            return self._activate
        # `ls /sys/class/drm` → the card + connector nodes (DP-332 gpu_status).
        if a[-2:] == ["ls", "/sys/class/drm"]:
            return SSHResult(0, self._drm, "")
        # `cat <card>/device/mem_info_vram_total <...>_used` → two byte counts.
        if len(a) >= 3 and a[-3] == "cat":
            card = a[-1].split("/")[4]
            values = self._vram.get(card)
            if values is None:
                return SSHResult(1, "", "cat: No such file or directory")
            return SSHResult(0, f"{values[0]}\n{values[1]}", "")
        return self._result


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(global_config, "PVE_TOOLS_ENABLED", True)
    monkeypatch.setattr(global_config, "PVE_MODEL_HOST_VMID", "101")


# -- disabled guard ----------------------------------------------------------

@pytest.mark.asyncio
async def test_tools_disabled_short_circuit(monkeypatch):
    monkeypatch.setattr(global_config, "PVE_TOOLS_ENABLED", False)
    runner = FakeRunner()
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    for coro in (h._pve_status(), h._reboot_node(), h._list_models(),
                 h._gpu_status(), h._reboot_guest("100", "ct"),
                 h._set_active_model("fable")):
        res = await coro
        assert res["status"] == "error"
        assert "disabled" in res["message"]
    assert runner.calls == []  # never attempted SSH


# -- read tools --------------------------------------------------------------

@pytest.mark.asyncio
async def test_pve_status_runs_three_reads(enabled):
    runner = FakeRunner()
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    res = await h._pve_status()
    assert res["status"] == "ok"
    assert ["uptime"] in runner.calls
    assert ["pct", "list"] in runner.calls
    assert ["qm", "list"] in runner.calls


# -- DP-332: discovery replaces the PVE_MODEL_UNITS map ------------------------


# -- write tools -------------------------------------------------------------

@pytest.mark.asyncio
async def test_reboot_node(enabled):
    runner = FakeRunner()
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    res = await h._reboot_node()
    assert res["status"] == "ok"
    assert runner.calls == [["reboot"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,cli", [("ct", "pct"), ("vm", "qm")])
async def test_guest_actions_pick_correct_cli(enabled, kind, cli):
    runner = FakeRunner()
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    await h._reboot_guest("100", kind)
    await h._start_guest("100", kind)
    await h._stop_guest("100", kind)
    assert runner.calls == [
        [cli, "reboot", "100"], [cli, "start", "100"], [cli, "stop", "100"],
    ]


@pytest.mark.asyncio
async def test_guest_rejects_bad_vmid(enabled):
    runner = FakeRunner()
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    res = await h._reboot_guest("100; rm -rf /", "ct")
    assert res["status"] == "error"
    assert "integer" in res["message"]
    assert runner.calls == []


@pytest.mark.asyncio
async def test_guest_rejects_bad_kind(enabled):
    runner = FakeRunner()
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    res = await h._reboot_guest("100", "container")
    assert res["status"] == "error"
    assert runner.calls == []


@pytest.mark.asyncio
async def test_remote_nonzero_exit_surfaced(enabled):
    runner = FakeRunner(SSHResult(1, "", "boom"))
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    res = await h._reboot_node()
    assert res["status"] == "error"
    assert res["stderr"] == "boom"


@pytest.mark.asyncio
async def test_ssh_transport_error_mapped(enabled):
    class Boom:
        async def run(self, argv):
            raise SSHError("no route to host")

    h = ProxmoxToolHandler(Boom())  # type: ignore[arg-type]
    res = await h._reboot_node()
    assert res["status"] == "error"
    assert "no route to host" in res["message"]


# -- ssh runner guard --------------------------------------------------------

def test_reject_bad_args_blocks_metacharacters():
    with pytest.raises(SSHError):
        _reject_bad_args(["reboot", "; rm -rf /"])
    with pytest.raises(SSHError):
        _reject_bad_args(["$(whoami)"])
    # clean argv passes
    _reject_bad_args(["pct", "reboot", "100"])


def test_ssh_runner_config_defaults(monkeypatch):
    monkeypatch.setattr(global_config, "PVE_SSH_HOST", "1.2.3.4")
    monkeypatch.setattr(global_config, "PVE_SSH_USER", "root")
    monkeypatch.setattr(global_config, "PVE_SSH_KEY", "/k")
    monkeypatch.setattr(global_config, "PVE_SSH_TIMEOUT", 9.0)
    r = SSHRunner()
    assert r._host == "1.2.3.4" and r._user == "root" and r._key == "/k" and r._timeout == 9.0


@pytest.mark.asyncio
async def test_the_ssh_client_is_configurable(monkeypatch):
    """DP-560: Windows' ssh.exe hangs under derpr on some boxes, so the client can be named."""
    proc = AsyncMock(returncode=0)
    proc.communicate.return_value = (b"ok", b"")
    spawn = AsyncMock(return_value=proc)
    monkeypatch.setattr("src.proxmox.ssh.asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr(global_config, "PVE_SSH_BIN", "C:/Git/ssh.exe")
    assert (await SSHRunner(host="1.2.3.4").run(["pct", "list"])).stdout == "ok"
    assert spawn.await_args.args[0] == "C:/Git/ssh.exe"


@pytest.mark.asyncio
async def test_unset_node_address_refuses_before_ssh(monkeypatch):
    """DP-328: no address ships, so an unset one must fail clearly and start no ssh."""
    spawn = AsyncMock()
    monkeypatch.setattr("src.proxmox.ssh.asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr(global_config, "PVE_SSH_HOST", "")
    with pytest.raises(SSHError, match="not configured"):
        await SSHRunner().run(["pct", "list"])
    spawn.assert_not_awaited()


@pytest.mark.asyncio
async def test_unset_second_host_never_reaches_the_first(monkeypatch):
    """The sandbox LAN switch must not land on the GPU node when its own host is unset."""
    spawn = AsyncMock()
    monkeypatch.setattr("src.proxmox.ssh.asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr(global_config, "PVE_SSH_HOST", "1.2.3.4")
    monkeypatch.setattr(global_config, "PVE_NET_SSH_HOST", "")
    with pytest.raises(SSHError, match="PVE_NET_SSH_HOST"):
        await derpr_host_runner().run(["agent-net", "stagr", "lan", "status"])
    spawn.assert_not_awaited()


# -- DP-332: gpu_status ------------------------------------------------------

@pytest.mark.asyncio
async def test_gpu_status_reads_vram_from_the_discovered_card(enabled):
    """The card index is discovered, not assumed: the live box exposes card1,
    so a hardcoded card0 reads a path that does not exist. The connector nodes
    (card1-DP-1) and renderD128 sitting beside it are not cards."""
    runner = FakeRunner()
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    res = await h._gpu_status()
    assert res["status"] == "ok"
    assert res["host_vmid"] == "101"
    assert res["gpus"] == [{
        "card": "card1",
        "vram_total_mib": 32624,
        "vram_used_mib": 28601,
        "vram_free_mib": 4022,
    }]
    assert "errors" not in res
    assert ["pct", "exec", "101", "--", "ls", "/sys/class/drm"] in runner.calls


@pytest.mark.asyncio
async def test_gpu_status_reports_no_card_rather_than_guessing(enabled):
    runner = FakeRunner(drm="renderD128\nversion")
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    res = await h._gpu_status()
    assert res["status"] == "error"
    assert "no DRM card" in res["message"]


@pytest.mark.asyncio
async def test_gpu_status_reports_an_unreadable_card_without_hiding_the_others(enabled):
    """A second, non-amdgpu card has no mem_info_vram_* — that must be reported
    beside the card we care about, not turned into a failed call."""
    runner = FakeRunner(drm="card0\ncard1", vram=DEFAULT_VRAM)
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    res = await h._gpu_status()
    assert res["status"] == "ok"
    assert [g["card"] for g in res["gpus"]] == ["card1"]
    assert any("card0" in e for e in res["errors"])


@pytest.mark.asyncio
async def test_gpu_status_errors_when_no_card_is_readable(enabled):
    runner = FakeRunner(drm="card0", vram={})
    h = ProxmoxToolHandler(runner)  # type: ignore[arg-type]
    res = await h._gpu_status()
    assert res["status"] == "error"
    assert "no VRAM readable" in res["message"]


@pytest.mark.asyncio
async def test_gpu_status_never_raises_when_the_ct_is_unreachable(enabled):
    class Boom:
        async def run(self, argv):
            raise SSHError("no route to host")

    h = ProxmoxToolHandler(Boom())  # type: ignore[arg-type]
    res = await h._gpu_status()
    assert res["status"] == "error"
    assert "no route to host" in res["message"]
