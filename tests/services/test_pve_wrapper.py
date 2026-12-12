"""The forced-command wrapper must admit exactly what the handlers emit (DP-265).

`services/pve/derpr-pve-wrapper` is what sshd runs instead of whatever derpr
asked for. It is the *second half* of every proxmox and HuggingFace tool, and it
is the half no other test touched — which is how DP-332 shipped `list_models` and
`gpu_status` with three new command shapes and no wrapper update. Unit tests,
mypy and a live read-only smoke test all passed; both tools were dead on the
deployed container, because a developer's own node key is unrestricted and a
workstation smoke test therefore exercises neither the wrapper nor the deployed
path.

So this drives the **real handlers** against a recording runner, takes the argv
they actually send, and feeds each one through the **real wrapper** under bash.
A new command shape that nobody allowlisted fails here instead of in production.

Skipped where bash is unavailable; CI is ubuntu, and dev boxes have git-bash.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pytest

from config import global_config
from src.huggingface.client import HFFile
from src.huggingface.handler import HuggingFaceToolHandler
from src.proxmox.artifacts import NODE_ARTIFACTS, check_node_artifacts
from src.proxmox.handler import ProxmoxToolHandler
from src.proxmox.ssh import SSHResult
from src.stagr.handler import StagrToolHandler

_BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(_BASH is None, reason="needs bash to run the wrapper")

_WRAPPER = Path(__file__).resolve().parents[2] / "services" / "pve" / "derpr-pve-wrapper"

SHA = "a" * 64
SIZE = 24_000_000_000
TIER = "/usr/local/sbin/derpr-model-tier"
MODELS = "/usr/local/sbin/derpr-models"


@pytest.fixture(scope="module")
def wrapper(tmp_path_factory):
    """The real wrapper with `allow` and `log` stubbed.

    Only two lines change: `allow` prints a marker instead of `exec`-ing the
    command (there is no `pct` here, and running one would be the wrong test),
    and `log` drops its argument (`logger` is a syslog binary, not a portable
    one). Every regex, every arity check and the whole `case` structure — the
    parts that decide ALLOW from DENY — are exercised as deployed.
    """
    source = _WRAPPER.read_text(encoding="utf-8")
    stubbed = source.replace(
        'allow() { log "ALLOW: $cmd"; exec "${a[@]}"; }',
        'allow() { echo "__ALLOW__"; exit 0; }',
    ).replace(
        'log()  { logger -t derpr-pve -- "$1"; }',
        'log()  { :; }',
    )
    assert "__ALLOW__" in stubbed, "allow() stub did not apply — wrapper changed shape"
    assert "logger" not in stubbed, "log() stub did not apply — wrapper changed shape"
    path = tmp_path_factory.mktemp("pve") / "wrapper.sh"
    path.write_text(stubbed, encoding="utf-8")
    return path


def _verdict(wrapper: Path, argv: Sequence[str]) -> str:
    """ALLOW or DENY for one argv, decided by the actual wrapper."""
    proc = subprocess.run(
        [str(_BASH), str(wrapper)],
        env={"SSH_ORIGINAL_COMMAND": shlex.join(argv), "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True,
    )
    return "ALLOW" if "__ALLOW__" in proc.stdout else "DENY"


class Recorder:
    """Captures every argv a handler sends, answering plausibly enough to run on."""

    def __init__(self) -> None:
        self.calls: List[List[str]] = []
        self.wan_on: Dict[str, bool] = {}

    async def run(self, argv: Sequence[str]) -> SSHResult:
        a = list(argv)
        self.calls.append(a)
        if a == [MODELS, "list"]:
            def row(name: str, **extra: Any) -> Dict[str, Any]:
                return {"name": name, "unit": f"koboldcpp-{name}.service", "engine": "koboldcpp",
                        "host_vmid": "101", "state": "inactive", "file": f"{name}.gguf", **extra}
            return SSHResult(0, json.dumps({
                "status": "ok", "hosts": [{"vmid": "101", "running": True}],
                "models": [row("fable")],
                "skipped": [row("archived", problem="its model file is missing")],
            }), "")
        # DP-340: the tier inventory. `fable` is hot, `archived` is cold, so
        # driving set_active_model over both exercises the straight swap AND
        # the promotion path — and therefore emits both argv families.
        if a[:2] == [TIER, "list"]:
            return SSHResult(0, json.dumps({
                "status": "ok",
                "hot_dir": "/srv/models",
                "archive_dir": "/srv/archive/models",
                "hot_free_bytes": 40_000_000_000,
                "active": "fable.gguf",
                "models": [
                    {"file": "fable.gguf", "tier": "hot",
                     "size_bytes": SIZE, "pinned": False,
                     "last_served": 1, "archived": True},
                    {"file": "archived.gguf", "tier": "cold",
                     "size_bytes": SIZE, "pinned": False,
                     "last_served": 0, "archived": True},
                ],
            }), "")
        if a[-2:] == ["ls", "/sys/class/drm"]:
            return SSHResult(0, "card1\ncard1-DP-1\nrenderD128", "")
        if len(a) >= 3 and a[-3] == "cat":
            return SSHResult(0, "34208743424\n29990813696", "")
        if a[:2] == ["pct", "list"]:
            return SSHResult(0, "VMID       Status     Lock         Name\n"
                                "101        running                 gpu", "")
        if a[:2] == ["qm", "list"]:
            return SSHResult(0, "      VMID NAME    STATUS", "")
        # DP-465: a WAN switch that remembers, so on and off both get emitted.
        if a[0] == "/usr/local/sbin/derpr-egress" and a[2] in ("status", "on", "off"):
            if a[2] != "status":
                self.wan_on[a[1]] = a[2] == "on"
            return SSHResult(0, f"wan: {'on' if self.wan_on.get(a[1]) else 'off'}", "")
        return SSHResult(0, "ok", "")


class NullRunner:
    """The second node target, which this wrapper never sees."""

    async def run(self, argv: Sequence[str]) -> SSHResult:
        return SSHResult(0, "lan: off", "")


class StubHF:
    async def find_gguf_file(self, repo: str, file_path: str) -> HFFile:
        return HFFile(path=file_path, size_bytes=SIZE, sha256=SHA)

    async def search_models(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        return []

    async def list_gguf_files(self, repo: str) -> Tuple[List[HFFile], bool]:
        return [], False


@pytest.fixture
def emitted(monkeypatch) -> List[List[str]]:
    """Every argv the two handlers send across their whole tool surface."""
    import asyncio

    monkeypatch.setattr(global_config, "PVE_TOOLS_ENABLED", True)
    monkeypatch.setattr(global_config, "HF_TOOLS_ENABLED", True)
    monkeypatch.setattr(global_config, "PVE_MODEL_HOST_VMID", "101")

    recorder = Recorder()
    pve = ProxmoxToolHandler(recorder)  # type: ignore[arg-type]
    hf = HuggingFaceToolHandler(StubHF(), recorder)  # type: ignore[arg-type]

    async def drive() -> None:
        await pve._pve_status()
        await pve._list_models()
        await pve._gpu_status()
        await pve._reboot_node()
        await pve._reboot_guest(vmid="101", kind="ct")
        await pve._start_guest(vmid="101", kind="ct")
        await pve._stop_guest(vmid="101", kind="ct")
        await pve._set_active_model("fable")
        # DP-340: the cold target promotes instead of swapping, which is a
        # different argv family and therefore a different wrapper entry.
        await pve._set_active_model("archived")
        await hf._install_model(
            "owner/m-GGUF", "model-Q6_K.gguf", "newmodel", kv_precision="q8"
        )
        await hf.job_status("newmodel-abc123def456")
        # DP-418: the startup drift check is a node caller too.
        await check_node_artifacts(recorder)  # type: ignore[arg-type]
        # DP-456/DP-465: each box's WAN switch and allowlist ride the same
        # gate. The LAN half goes to the other host; test_net_wrapper.py.
        stagr = StagrToolHandler(recorder, NullRunner())  # type: ignore[arg-type]
        await stagr._list_web_access()
        await stagr._request_web_access("files.example.org", "test")
        for box in ("codr", "stagr"):
            await stagr._set_sandbox_net(box, "wan", "on", confirm=True)
        # With WAN on, status also asks for the open tunnels.
        await stagr._sandbox_net_status()
        for box in ("codr", "stagr"):
            await stagr._set_sandbox_net(box, "wan", "off", confirm=True)

    asyncio.run(drive())
    assert recorder.calls
    return recorder.calls


def test_every_argv_the_handlers_emit_is_allowlisted(wrapper, emitted):
    """The parity check. A command shape added to a handler without a matching
    wrapper entry is dead on the deployed container and green everywhere else —
    this is the one place that notices."""
    refused = [shlex.join(a) for a in emitted if _verdict(wrapper, a) != "ALLOW"]
    assert not refused, (
        "these argvs are emitted by a handler but DENIED by the forced-command "
        f"wrapper — they would fail only in production: {refused}"
    )


def test_the_dp332_shapes_are_covered(wrapper, emitted):
    """Named explicitly, because these are the three that were missing. A
    regression here is the exact outage that happened."""
    joined = [shlex.join(a) for a in emitted]
    assert f"{MODELS} list" in joined
    assert any(c.startswith(f"{MODELS} activate 101 koboldcpp-fable.service fable-") for c in joined)
    assert any("/sys/class/drm" in c and " ls " in f" {c} " for c in joined)
    assert any("mem_info_vram_total" in c for c in joined)


def test_the_dp340_tier_shapes_are_covered(wrapper, emitted):
    """Named explicitly so the parity check above cannot pass vacuously.

    If the cold-tier branch stopped firing, `test_every_argv...` would still be
    green — it only checks the argvs that *were* emitted. These assert the new
    shapes actually reach the wrapper at all.
    """
    joined = [shlex.join(a) for a in emitted]
    assert any(c.endswith("derpr-model-tier list") for c in joined),         "list_models/set_active_model never asked the node for its tiers"
    assert any("derpr-model-tier promote archived.gguf" in c for c in joined),         "a cold model did not produce a promotion argv"


def test_a_cold_target_promotes_and_touches_nothing_else(emitted):
    """The safety property: promoting must not disable the running model.

    :5001 keeps serving until a *second* set_active_model swaps to the promoted
    file, so a promotion that fails costs time and nothing else.
    """
    joined = [shlex.join(a) for a in emitted]
    promote_at = next(i for i, c in enumerate(joined) if "tier promote" in c)
    after = joined[promote_at:]
    assert not any(f"{MODELS} activate" in c for c in after), (
        "set_active_model started a swap while promoting a cold model — "
        f":5001 would go dark for the length of the copy: {after}"
    )


@pytest.mark.parametrize("cmd", [
    "id",
    "bash",
    "cat /root/.ssh/authorized_keys",
    "pct exec 101 -- rm -rf /",
    "pct exec 101 -- cat /etc/shadow",
    "pct push 101 /tmp/x /etc/systemd/system/evil.service",
    # `run` is systemd's entry point, not sshd's: admitting it would let a
    # caller skip the free-space precheck and the existing-unit refusal.
    "/usr/local/sbin/derpr-model-install run owner/m model.gguf n 8192 1 "
    + "a" * 64 + " job1 q8",
    # Arity and charset gates on the install verb.
    "/usr/local/sbin/derpr-model-install install owner/m model.gguf n 8192",
    "/usr/local/sbin/derpr-model-install install ../../etc model.gguf n 8192 1 "
    + "a" * 64 + " job1 q8",
    "/usr/local/sbin/derpr-model-install install owner/m model.gguf UPPER 8192 1 "
    + "a" * 64 + " job1 q8",
    "/usr/local/sbin/derpr-model-install install owner/m model.gguf n 8192 1 "
    "nothexdigest job1 q8",
    # DP-364: the pre-DP-364 shape is gone -- a unit written from it would
    # carry no approved precision -- and the precision is a closed vocabulary.
    # The cache mode is not an argument at all: the node reads it off the file.
    "/usr/local/sbin/derpr-model-install install owner/m model.gguf n 8192 1 "
    + "a" * 64 + " job1",
    "/usr/local/sbin/derpr-model-install install owner/m model.gguf n 8192 1 "
    + "a" * 64 + " job1 q8-grid",
    "/usr/local/sbin/derpr-model-install install owner/m model.gguf n 8192 1 "
    + "a" * 64 + " job1 int8",
    "/usr/local/sbin/derpr-model-install install owner/m model.gguf n 8192 1 "
    + "a" * 64 + " job1 q8 grid",
    "/usr/local/sbin/derpr-model-install status ../../etc/passwd",
    # DP-340 tiering. `run-promote` is systemd's local entry point: admitting it
    # over ssh would let a caller skip the job-record and duplicate-job gates.
    "/usr/local/sbin/derpr-model-tier run-promote model.gguf job1",
    # Path traversal and charset gates on the tier verbs.
    "/usr/local/sbin/derpr-model-tier promote ../../etc/passwd job1",
    "/usr/local/sbin/derpr-model-tier promote ../evil.gguf job1",
    "/usr/local/sbin/derpr-model-tier promote /srv/models/m.gguf job1",
    "/usr/local/sbin/derpr-model-tier promote model.txt job1",
    "/usr/local/sbin/derpr-model-tier promote model.gguf",
    "/usr/local/sbin/derpr-model-tier pin ../../root/.ssh/id_rsa",
    "/usr/local/sbin/derpr-model-tier pin",
    "/usr/local/sbin/derpr-model-tier list extra-arg",
    "/usr/local/sbin/derpr-model-tier evict model.gguf",
    # A sysfs read outside the VRAM counters.
    "pct exec 101 -- cat /sys/class/drm/card1/device/mem_info_vram_total /etc/shadow",
    # A directory listing that is not the DRM one.
    "pct exec 101 -- ls /root",
    # DP-538: the per-unit probes and the enable/disable pair are gone from the
    # key; the swap is one verb, for registry units only, and `run-activate` is
    # systemd's entry point.
    "pct exec 101 -- systemctl disable --now ssh.service",
    "pct exec 101 -- systemctl enable --now koboldcpp-fable.service",
    "pct exec 101 -- test -f /opt/koboldcpp/models/x.gguf",
    "/usr/local/sbin/derpr-models run-activate 101 koboldcpp-fable.service job1",
    "/usr/local/sbin/derpr-models activate 101 ssh.service job1",
    "/usr/local/sbin/derpr-models activate 101 koboldcpp-fable.service",
    "/usr/local/sbin/derpr-models activate 101 koboldcpp-fable.service JOB",
    "/usr/local/sbin/derpr-models activate ct101 koboldcpp-fable.service job1",
    "/usr/local/sbin/derpr-models list extra",
    # DP-465 egress verb: unknown boxes, IP literals, extra args, other verbs,
    # the DP-456 shape, and egress-ctl's systemd-only `filter`.
    "/usr/local/sbin/derpr-egress allow example.com 30",
    "/usr/local/sbin/derpr-egress list",
    "/usr/local/sbin/derpr-egress dt21 on",
    "/usr/local/sbin/derpr-egress stagr allow 10.0.0.70",
    "/usr/local/sbin/derpr-egress stagr allow localhost",
    "/usr/local/sbin/derpr-egress stagr allow example.com extra",
    "/usr/local/sbin/derpr-egress stagr allow",
    "/usr/local/sbin/derpr-egress stagr revoke example.com",
    "/usr/local/sbin/derpr-egress stagr list extra",
    "/usr/local/sbin/derpr-egress stagr filter",
    "/usr/local/sbin/agent-net stagr lan on",
])
def test_hostile_shapes_are_refused(wrapper, cmd):
    assert _verdict(wrapper, shlex.split(cmd)) == "DENY"


def test_the_install_verb_is_admitted_in_full(wrapper):
    argv = [
        "/usr/local/sbin/derpr-model-install", "install",
        "unsloth/gemma-4-31b-it-GGUF", "gemma-4-31b-it-Q4_K_M.gguf",
        "gemma31b", "8192", str(SIZE), SHA, "gemma31b-0123456789ab", "q8",
    ]
    assert _verdict(wrapper, argv) == "ALLOW"


def test_the_schema_offers_exactly_the_precisions_the_wrapper_admits(wrapper):
    """The enum on `install_model.kv_precision` and the wrapper's regex are
    two copies of one vocabulary. A value in the enum the wrapper refuses is a
    tool that fails only in production -- the DP-332 shape."""
    from src.tools.tool_defs.huggingface import HUGGINGFACE_TOOLS

    tool = next(t for t in HUGGINGFACE_TOOLS if t["function"]["name"] == "install_model")
    enum = tool["function"]["parameters"]["properties"]["kv_precision"]["enum"]
    assert enum == ["f16", "q8", "q4"]
    for kv in enum:
        argv = [
            "/usr/local/sbin/derpr-model-install", "install", "owner/m",
            "model.gguf", "n", "8192", "1", SHA, "job1", kv,
        ]
        assert _verdict(wrapper, argv) == "ALLOW", kv


_HASH_ARGV = ["sha256sum", *(node_path for _, node_path in NODE_ARTIFACTS)]


def test_the_dp418_hash_shape_is_covered(emitted):
    assert _HASH_ARGV in emitted


@pytest.mark.parametrize("argv", [
    _HASH_ARGV[:-1],                                  # one path short
    [*_HASH_ARGV, "/etc/shadow"],                     # one path extra
    ["sha256sum", "/etc/shadow"],                     # any other file
    ["sha256sum", *reversed(_HASH_ARGV[1:])],         # same paths, other order
    ["sha256sum", "-c", *_HASH_ARGV[1:]],             # a flag
])
def test_the_hash_verb_admits_only_its_one_argv(wrapper, argv):
    """DP-418: hashing is a read of the node, so it is pinned to one exact
    argv. Anything else would let the key read arbitrary files' digests."""
    assert _verdict(wrapper, argv) == "DENY"


def test_the_dp465_egress_shapes_are_covered(emitted):
    for verb in ("status", "list", "conns", "log"):
        assert ["/usr/local/sbin/derpr-egress", "stagr", verb] in emitted, verb
    assert ["/usr/local/sbin/derpr-egress", "stagr", "allow", "files.example.org"] in emitted
    for box in ("codr", "stagr"):
        for verb in ("on", "off"):
            assert ["/usr/local/sbin/derpr-egress", box, verb] in emitted, (box, verb)


def test_every_registry_engine_can_be_activated_through_the_wrapper(wrapper):
    """The wrapper spells out the unit families; `engines.json` is where a new
    engine is added. One in the registry but not the wrapper could be listed
    and never activated, and only in production."""
    registry = json.loads((_WRAPPER.parent / "engines.json").read_text(encoding="utf-8"))
    for engine in registry["engines"]:
        for unit in (f"{engine['unit_prefix']}.service", f"{engine['unit_prefix']}-Some.name_1.service"):
            argv = [MODELS, "activate", engine["vmid"], unit, "job1"]
            assert _verdict(wrapper, argv) == "ALLOW", argv
