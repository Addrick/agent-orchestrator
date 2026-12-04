"""DP-534: the model tools read every model CT, and see CT103's Radiance units.

One R9700, three containers that can hold it: CT101 (koboldcpp units), CT102
(Strata, no per-model units), CT103 (``radiance-<name>.service``). At most one
runs, so a stopped CT is the normal case, not an error.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import pytest

from config import global_config
from src.proxmox.handler import ProxmoxToolHandler, _model_hosts, _mount_source
from src.proxmox.ssh import SSHResult

RAD = "/srv/models/rad/qwen3.8-27b-iq5r-v4.rad"
RADIANCE_EXEC = (
    "{ path=/usr/bin/docker ; argv[]=/usr/bin/docker run --rm --name radiance --network host "
    f"--mount type=bind,src={RAD},dst=/models/qwen3.8-27b-iq5r-v4.rad,readonly "
    "stilldeadcode/radiance@sha256:35ee --config /etc/radiance/qwen38-27b-iq5r.yaml ; }"
)


class HostsRunner:
    """vmid -> `list-unit-files` body, or None for a stopped CT."""

    def __init__(self, hosts: Dict[str, Optional[str]], present: Optional[set[str]] = None) -> None:
        self.hosts = hosts
        self.present = present
        self.calls: List[List[str]] = []

    async def run(self, argv: Sequence[str]) -> SSHResult:
        a = list(argv)
        self.calls.append(a)
        if a[0] != "pct":  # derpr-model-tier: this node has tiering, and it knows ggufs only
            return SSHResult(0, '{"status": "ok", "models": []}', "")
        vmid = a[2]
        if self.hosts.get(vmid) is None:
            return SSHResult(255, "", f"CT {vmid} not running")
        if "list-unit-files" in a:
            return SSHResult(0, self.hosts[vmid] or "", "")
        if "--property=ExecStart" in a:
            unit = a[6]
            if unit.startswith("radiance-"):
                return SSHResult(0, RADIANCE_EXEC, "")
            return SSHResult(0, f"argv[]=/opt/kcpp --model /opt/koboldcpp/models/{unit}.gguf ;", "")
        if a[4:6] == ["test", "-f"]:
            ok = self.present is None or a[6] in self.present
            return SSHResult(0 if ok else 1, "", "")
        if "is-active" in a:
            return SSHResult(0, "active", "")
        if a[-2:] == ["ls", "/sys/class/drm"]:
            return SSHResult(0, "card1\nrenderD128", "")
        if "cat" in a:
            return SSHResult(0, "34208743424\n33947136000", "")
        return SSHResult(0, "", "")


RADIANCE_UNITS = "radiance-qwen38-27b-iq5r.service enabled enabled\ndocker.service enabled enabled"
KCPP_UNITS = "koboldcpp-fable.service disabled enabled"


@pytest.fixture
def three_hosts(monkeypatch):
    monkeypatch.setattr(global_config, "PVE_TOOLS_ENABLED", True)
    monkeypatch.setattr(global_config, "PVE_MODEL_HOST_VMID", "101,102,103")


@pytest.mark.parametrize("value, hosts", [("101", ["101"]), ("101, 103,", ["101", "103"])])
def test_model_hosts_reads_one_id_or_a_list(monkeypatch, value, hosts):
    """A single id (the pre-DP-534 form, and any old .env) still works."""
    monkeypatch.setattr(global_config, "PVE_MODEL_HOST_VMID", value)
    assert _model_hosts() == hosts


def test_a_model_host_that_is_not_a_vmid_is_refused(monkeypatch):
    monkeypatch.setattr(global_config, "PVE_MODEL_HOST_VMID", "101,ct103")
    with pytest.raises(ValueError):
        _model_hosts()


def test_a_radiance_unit_names_its_model_in_its_mount():
    assert _mount_source(RADIANCE_EXEC.split()) == RAD
    assert _mount_source("docker run -v /srv/models/rad:/models:ro img".split()) is None


@pytest.mark.asyncio
async def test_list_models_sees_radiance_on_ct103_and_reports_stopped_cts(three_hosts):
    runner = HostsRunner({"101": None, "102": None, "103": RADIANCE_UNITS})
    res = await ProxmoxToolHandler(runner)._list_models()  # type: ignore[arg-type]
    assert res["status"] == "ok"
    assert res["host_vmid"] == "103"
    assert res["models"] == [{
        "name": "qwen38-27b-iq5r", "unit": "radiance-qwen38-27b-iq5r.service", "state": "active",
        "tier": "hot", "engine": "radiance", "host_vmid": "103",
    }]
    assert [u["host_vmid"] for u in res["unavailable"]] == ["101", "102"]
    # Its presence was checked on CT103's own path, not looked up in the gguf tiers.
    assert ["pct", "exec", "103", "--", "test", "-f", RAD] in runner.calls


@pytest.mark.asyncio
async def test_a_radiance_model_whose_file_is_gone_is_not_listed(three_hosts):
    runner = HostsRunner({"103": RADIANCE_UNITS}, present=set())
    res = await ProxmoxToolHandler(runner)._list_models()  # type: ignore[arg-type]
    assert res["models"] == []


@pytest.mark.asyncio
async def test_nothing_running_is_an_error_not_an_empty_list(three_hosts):
    res = await ProxmoxToolHandler(HostsRunner({}))._list_models()  # type: ignore[arg-type]
    assert res["status"] == "error"
    assert "CT 103" in res["message"]


@pytest.mark.asyncio
async def test_gpu_status_reads_through_the_running_ct(three_hosts):
    res = await ProxmoxToolHandler(HostsRunner({"103": RADIANCE_UNITS}))._gpu_status()  # type: ignore[arg-type]
    assert res["status"] == "ok" and res["host_vmid"] == "103"


@pytest.mark.asyncio
async def test_set_active_model_never_moves_the_gpu_between_cts(three_hosts):
    """Another running CT holds the card: refuse, name the guest to stop, touch nothing."""
    runner = HostsRunner({"101": KCPP_UNITS, "102": "", "103": None})
    res = await ProxmoxToolHandler(runner)._set_active_model("fable")  # type: ignore[arg-type]
    assert res["status"] == "error"
    assert "CT 102 is also running" in res["message"]
    assert not any("enable" in c or "disable" in c for c in runner.calls)


@pytest.mark.asyncio
async def test_a_model_in_a_stopped_ct_says_so(three_hosts):
    runner = HostsRunner({"101": None, "102": None, "103": RADIANCE_UNITS})
    res = await ProxmoxToolHandler(runner)._set_active_model("fable")  # type: ignore[arg-type]
    assert res["status"] == "error"
    assert "unknown model 'fable'" in res["message"] and "stopped CT" in res["message"]


@pytest.mark.asyncio
async def test_set_active_model_swaps_a_radiance_unit_inside_ct103(three_hosts):
    runner = HostsRunner({"101": None, "102": None, "103": RADIANCE_UNITS})
    res = await ProxmoxToolHandler(runner)._set_active_model("qwen38-27b-iq5r")  # type: ignore[arg-type]
    assert res["status"] == "ok", res
    assert res["host_vmid"] == "103"
    assert ["pct", "exec", "103", "--", "systemctl", "enable", "--now",
            "radiance-qwen38-27b-iq5r.service"] in runner.calls
