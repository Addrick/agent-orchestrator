"""The node-side model list and activation (DP-538), run against a fake node.

``FakeNode`` answers the argv ``derpr_models.run`` would execute and keeps the
state that matters: which CTs run, and each unit's active/enabled state. The
real ``engines.json`` is used, so a registry edit that breaks discovery fails
here.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pytest

PVE = Path(__file__).resolve().parents[2] / "services" / "pve"
_spec = importlib.util.spec_from_file_location("derpr_models", PVE / "derpr_models.py")
assert _spec and _spec.loader
dm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dm)

KCPP = "koboldcpp-fable.service"
ATOMIC = "strata-atomic.service"
MAINLINE = "strata.service"
RADIANCE = "radiance-qwen38.service"
PAITON = "paiton-qwen4-35b-4bit.service"


class FakeNode:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.running = {"101": False, "102": True, "103": False}
        self.units: Dict[str, Dict[str, Dict[str, Any]]] = {
            "101": {KCPP: self.unit("/opt/koboldcpp/koboldcpp --model /opt/koboldcpp/models/fable.gguf "
                                    "--port 5001 --contextsize 8192 --quantkv 1", enabled=True)},
            "102": {
                ATOMIC: self.unit(self.strata("q4/atomic.json"), enabled=True, active=True),
                MAINLINE: self.unit(self.strata("Strata/dau.json")),
                "strata-restore.service": self.unit("/opt/strata/strata-slot-persist restore"),
                "ssh.service": self.unit("/usr/sbin/sshd", enabled=True, active=True),
            },
            "103": {
                RADIANCE: self.unit(
                    "/usr/bin/docker run --rm --mount type=bind,src=/srv/models/rad/q.rad,"
                    "dst=/models/q.rad,readonly img --config /etc/radiance/q.yaml"),
                PAITON: self.unit(
                    "/usr/bin/docker run --rm --name paiton -p 5001:8000 --mount "
                    "type=bind,src=/srv/paiton/qwen4-35b,dst=/models/cache img --weights 4bit --offline"),
            },
        }
        self.calls: List[List[str]] = []
        self.wont_load: Set[str] = set()
        self.wont_stop: Set[str] = set()
        self._files()

    @staticmethod
    def unit(argv: str, enabled: bool = False, active: bool = False) -> Dict[str, Any]:
        return {"argv": argv, "enabled": enabled, "active": active}

    @staticmethod
    def strata(preset: str) -> str:
        return f"python serve/server.py --engine strata --config /opt/strata/{preset} --port 5001"

    def _files(self) -> None:
        def touch(rel: str, data: str = "x" * 10) -> None:
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data, encoding="utf-8")

        def preset(exe: str, native: str) -> str:
            return json.dumps({"exe": exe, "args": [
                "--native", native, "--pack", "/opt/strata/pack", "--max-context", "262144",
                "--kv", "int8"]})

        touch("models/fable.gguf")
        touch("models/qwen4/a-00001-of-00002.gguf")
        touch("models/qwen4/a-00002-of-00002.gguf")
        touch("models/rad/q.rad")
        touch("models/paiton/qwen4-35b/hf/w.safetensors")
        touch("models/paiton/qwen4-35b/runtime/k.bin")
        touch("models/strata/flash.gguf")
        (self.root / "models/strata/pack").mkdir()
        touch("models/strata/q4/atomic.json", preset(
            "/opt/strata/Strata/components/q4-lite/strata", "/opt/models/qwen4/a-00001-of-00002.gguf"))
        touch("models/strata/Strata/dau.json", preset(
            "/opt/strata/Strata/engine/strata", "/opt/strata/flash.gguf"))

    def mounts(self, vmid: str) -> Dict[str, str]:
        models = (self.root / "models").as_posix()
        return {
            "101": {"/opt/koboldcpp/models": models},
            "102": {"/opt/models": models, "/opt/strata": f"{models}/strata"},
            "103": {"/srv/models/rad": f"{models}/rad", "/srv/paiton": f"{models}/paiton"},
        }[vmid]

    # -- what derpr_models.run() reaches

    def run(self, argv: List[str], timeout: float = 60) -> Tuple[int, str]:
        self.calls.append(argv)
        if argv[:2] == ["pct", "list"]:
            rows = [f"{v}  {'running' if on else 'stopped'}  ct{v}" for v, on in self.running.items()]
            return 0, "\n".join(["VMID Status Lock Name", *rows])
        if argv[:2] == ["pct", "config"]:
            return 0, f"net0: name=eth0,bridge=vmbr0,ip=192.0.2.{argv[2]}/24,type=veth"
        if argv[:2] == ["pct", "shutdown"]:
            self.running[argv[2]] = False
            for unit in self.units[argv[2]].values():
                unit["active"] = False
            return 0, ""
        if argv[:2] == ["pct", "start"]:
            self.running[argv[2]] = True
            for name, unit in self.units[argv[2]].items():  # enabled units come up with the CT
                unit["active"] = unit["enabled"]
            return 0, ""
        if argv[:2] == ["pct", "exec"]:
            if not self.running[argv[2]]:
                return 255, ""
            return self.systemctl(self.units[argv[2]], argv[5:])
        return 0, ""

    def systemctl(self, units: Dict[str, Dict[str, Any]], args: List[str]) -> Tuple[int, str]:
        if args[0] == "list-unit-files":
            return 0, "\n".join(f"{n} disabled enabled" for n in units)
        if args[0] == "show":
            return 0, "\n\n".join(
                f"Id={n}\nActiveState={'active' if units[n]['active'] else 'inactive'}\n"
                f"UnitFileState={'enabled' if units[n]['enabled'] else 'disabled'}\nNRestarts=0\n"
                f"ExecStart={{ path=/x ; argv[]={units[n]['argv']} ; ignore_errors=no ; }}"
                for n in args[1:] if n in units)
        name = args[-1]
        if args[0] == "is-active":
            return (0 if units[name]["active"] else 3), ""
        if args[0] == "disable":
            if name in self.wont_stop:
                return 1, ""
            units[name].update(active=False, enabled=False)
        if args[0] == "enable":
            units[name].update(active=name not in self.wont_load, enabled=True)
        return 0, ""

    def serving(self) -> List[Tuple[str, str]]:
        return [(v, n) for v, units in self.units.items() if self.running[v]
                for n, u in units.items() if u["active"] and n != "ssh.service"]

    def ready(self, engine: Dict[str, Any], address: str) -> bool:
        return any(v == engine["vmid"] for v, _ in self.serving())


@pytest.fixture
def node(tmp_path, monkeypatch) -> FakeNode:
    fake = FakeNode(tmp_path)
    monkeypatch.setattr(dm, "REGISTRY", str(PVE / "engines.json"))
    monkeypatch.setattr(dm, "JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(dm, "STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(dm, "LAST_CT_FILE", str(tmp_path / "r9700" / "last-ct"))
    monkeypatch.setattr(dm, "CALLBACK_URL", "")
    monkeypatch.setattr(dm, "POLL_S", 0.0)
    monkeypatch.setattr(dm, "GPU_RELEASE_WAIT_S", 0.0)
    monkeypatch.setattr(dm, "run", fake.run)
    monkeypatch.setattr(dm, "is_ready", fake.ready)
    monkeypatch.setattr(dm, "gpu_used", lambda: (0, 0))
    monkeypatch.setattr(dm, "log", lambda message: None)
    # The fake's `pct config` names no host path: a tmp dir is not one `mpN` could hold.
    monkeypatch.setattr(dm, "ct_config", lambda vmid: f"vmid={vmid}\n" + fake.run(["pct", "config", vmid])[1])
    monkeypatch.setattr(dm, "ct_mounts", lambda config: fake.mounts(config[5:8]))

    @dm.contextlib.contextmanager
    def lock():
        yield True
    monkeypatch.setattr(dm, "activation_lock", lock)
    return fake


def inventory() -> Dict[str, Any]:
    return dm.inventory(dm.load_engines())


def seed_snapshots(node: FakeNode) -> None:
    """Every CT has been read running once, as after the deploy step."""
    for vmid in node.running:
        was, node.running[vmid] = node.running[vmid], True
        dm.ct_units(dm.load_engines(), vmid, True)
        node.running[vmid] = was


def activate(vmid: str, unit: str) -> Dict[str, Any]:
    dm.cmd_run([vmid, unit, "job1"])
    doc: Dict[str, Any] = json.loads(Path(dm.JOBS_DIR, "job1.json").read_text(encoding="utf-8"))
    return doc


# -- list --------------------------------------------------------------------


def test_every_engine_is_listed_including_stopped_cts(node):
    seed_snapshots(node)
    inv = inventory()
    rows = {m["unit"]: m for m in inv["models"]}
    assert set(rows) == {KCPP, ATOMIC, MAINLINE, RADIANCE, PAITON}
    # DP-549: the model is the weight-cache directory mounted at the registry's model_mount_dst.
    assert {k: rows[PAITON][k] for k in ("name", "engine", "host_vmid", "port", "file", "size_bytes")} == {
        "name": "qwen4-35b-4bit", "engine": "paiton", "host_vmid": "103", "port": 5001,
        "file": "qwen4-35b", "size_bytes": 20}
    assert rows[ATOMIC] == {
        "name": "atomic", "unit": ATOMIC, "engine": "strata-q4lite", "host_vmid": "102",
        "state": "active", "enabled": True, "port": 5001, "contextsize": 262144, "quantkv": 1,
        "file": "a-00001-of-00002.gguf", "size_bytes": 20,
    }
    assert rows[MAINLINE]["name"] == "strata" and rows[MAINLINE]["engine"] == "strata-flashnext"
    assert rows[KCPP]["state"] == "inactive" and rows[KCPP]["enabled"] is True
    assert rows[RADIANCE]["file"] == "q.rad"
    assert inv["skipped"] == []
    assert [h["vmid"] for h in inv["hosts"] if h.get("as_of")] == ["101", "103"]


@pytest.mark.parametrize("engine, args, extra", [
    ("glimmer", ["--ctx", "131072", "--kv", "q8_0", "--draft", "/opt/models/draft.bin"], {}),
    ("nemochonk", ["--ctx", "131072", "--kv", "q8_0"], {"nemochonk_dmtp5": "/opt/models/draft.bin"}),
])
def test_a_per_model_strata_engine_is_listed(node, engine, args, extra):
    """DP-559: these engines say --model/--ctx, and were skipped as naming no model."""
    models = node.root / "models"
    (models / "m.gguf").write_text("x" * 10, encoding="utf-8")
    (models / "draft.bin").write_text("x" * 5, encoding="utf-8")
    (models / "strata/new.json").write_text(json.dumps({
        "exe": f"/opt/strata/Strata/components/{engine}/strata-{engine}",
        "args": ["--model", "/opt/models/m.gguf", *args], **extra}), encoding="utf-8")
    unit = f"strata-{engine}-x.service"
    node.units["102"][unit] = node.unit(node.strata("new.json"))
    row = next(m for m in inventory()["models"] if m["unit"] == unit)
    assert {k: row[k] for k in ("engine", "file", "size_bytes", "contextsize", "quantkv")} == {
        "engine": f"strata-{engine}", "file": "m.gguf", "size_bytes": 15,
        "contextsize": 131072, "quantkv": 1}
    (models / "draft.bin").unlink()
    assert unit in {m["unit"] for m in inventory()["skipped"]}


def test_a_stopped_ct_never_read_says_so_rather_than_looking_empty(node):
    hosts = {h["vmid"]: h for h in inventory()["hosts"]}
    assert "never been read" in hosts["101"]["error"]
    assert "error" not in hosts["102"]


def test_a_split_model_missing_one_part_is_not_activatable(node):
    (node.root / "models/qwen4/a-00002-of-00002.gguf").unlink()
    inv = inventory()
    assert [(r["unit"], r["problem"]) for r in inv["skipped"]] == [
        (ATOMIC, "its model file is missing")]


def test_a_unit_on_another_port_is_not_a_model(node):
    node.units["102"]["strata-draft.service"] = node.unit(
        node.strata("q4/atomic.json").replace("5001", "5002"))
    assert "strata-draft.service" not in {m["unit"] for m in inventory()["models"]}


@pytest.mark.parametrize("path", [
    "/etc/shadow", "/opt/models/../../etc/shadow", "/opt/modelsX/a.gguf", "relative.gguf", "/opt/models/a b"])
def test_a_path_outside_the_mounts_is_not_followed(path):
    assert dm.host_path({"/opt/models": "/srv/models"}, path) is None


def test_symlinks_resolve_as_the_ct_sees_them(tmp_path, monkeypatch):
    links = {"/host/data/m": "/opt/models/q", "/host/data/out": "/etc"}
    monkeypatch.setattr(dm.os.path, "islink", lambda p: p in links)
    monkeypatch.setattr(dm.os, "readlink", lambda p: links[p])
    mounts = {"/opt/strata": "/host", "/opt/models": "/srv/models"}
    assert dm.host_path(mounts, "/opt/strata/data/m/a.gguf") == "/srv/models/q/a.gguf"
    assert dm.host_path(mounts, "/opt/strata/data/out/shadow") is None


def test_ct_mounts_reads_pct_config():
    assert dm.ct_mounts(
        "mp0: /srv/models,mp=/opt/models,backup=0,ro=1\nmp1: /srv/models/strata,mp=/opt/strata,backup=0\n"
        "rootfs: local-lvm:vm-102-disk-0,size=80G"
    ) == {"/opt/models": "/srv/models", "/opt/strata": "/srv/models/strata"}


# -- activate ----------------------------------------------------------------


def test_swap_inside_one_ct(node):
    doc = activate("102", MAINLINE)
    assert (doc["state"], doc["step"], doc["kind"]) == ("done", "serving", "activate")
    assert node.serving() == [("102", MAINLINE)]
    assert node.units["102"][ATOMIC]["enabled"] is False
    assert node.units["102"]["ssh.service"]["active"], "only registry units may be stopped"
    assert not any(c[:2] == ["pct", "shutdown"] for c in node.calls)


def test_swap_across_cts_stops_one_and_starts_the_other(node):
    seed_snapshots(node)
    doc = activate("103", RADIANCE)
    assert doc["state"] == "done", doc
    assert node.running == {"101": False, "102": False, "103": True}
    assert node.serving() == [("103", RADIANCE)]
    # CT102's model stays enabled, so it comes back if that CT is started.
    assert node.units["102"][ATOMIC]["enabled"] is True


def test_paiton_and_radiance_share_ct103_one_at_a_time(node):
    """DP-549: both bind :5001 in CT103, so activating one stops the other."""
    seed_snapshots(node)
    assert activate("103", RADIANCE)["state"] == "done"
    doc = activate("103", PAITON)
    assert doc["state"] == "done", doc
    assert node.serving() == [("103", PAITON)]
    assert node.units["103"][RADIANCE]["enabled"] is False


def test_the_boot_ct_follows_an_activation_even_without_a_ct_start(node):
    """DP-549: the hookscript records a CT only when it starts. A swap into an already-running
    CT left last-ct naming the CT just shut down, so a node reboot brought the old model back."""
    Path(dm.LAST_CT_FILE).parent.mkdir(parents=True)
    Path(dm.LAST_CT_FILE).write_text("101\n", encoding="utf-8")
    assert activate("102", MAINLINE)["state"] == "done"
    assert not any(c[:2] == ["pct", "start"] for c in node.calls)
    assert Path(dm.LAST_CT_FILE).read_text(encoding="utf-8") == "102\n"


def test_an_unwritable_boot_record_does_not_end_the_activation(node, monkeypatch, tmp_path):
    """The other CT is already down when the boot record is written: an OSError there must
    not crash the job before the unit starts, leaving :5001 dark with no rollback."""
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setattr(dm, "LAST_CT_FILE", str(blocker / "last-ct"))
    assert activate("102", MAINLINE)["state"] == "done"


def test_a_mount_without_the_model_target_names_no_model():
    tokens = "docker run --mount type=bind,src=/srv/paiton/x,dst=/elsewhere img".split()
    assert dm.docker_mount_source(tokens, "/models/cache") is None
    assert dm.docker_mount_source(tokens) is None  # not a .rad either


def test_a_model_that_will_not_load_is_rolled_back(node):
    seed_snapshots(node)
    node.wont_load.add(RADIANCE)
    doc = activate("103", RADIANCE)
    assert (doc["state"], doc["step"], doc["reason"]) == ("failed", "load", "engine_exited")
    assert doc["previous"] == "restored"
    assert node.serving() == [("102", ATOMIC)]
    assert node.units["103"][RADIANCE]["enabled"] is False


def test_a_rollback_that_fails_says_so(node):
    node.wont_load.update({MAINLINE, ATOMIC})
    doc = activate("102", MAINLINE)
    assert (doc["state"], doc["previous"]) == ("failed", "not_restored")


def test_a_unit_that_will_not_stop_aborts_before_the_start(node):
    node.wont_stop.add(ATOMIC)
    doc = activate("102", MAINLINE)
    assert (doc["step"], doc["reason"]) == ("stop", "unit_would_not_stop")
    assert node.serving() == [("102", ATOMIC)]


def test_a_card_that_is_not_released_is_not_started_into(node, monkeypatch):
    """ExecCondition would skip the start with exit 0; the job must not call that a start."""
    monkeypatch.setattr(dm, "gpu_used", lambda: (20 << 30, 0))
    assert activate("102", MAINLINE)["reason"] == "gpu_still_busy"


def test_a_spill_into_gtt_is_reported(node, monkeypatch):
    used = iter([(0, 0), (30 << 30, 4 << 30)])
    monkeypatch.setattr(dm, "gpu_used", lambda: next(used))
    doc = activate("102", MAINLINE)
    assert (doc["state"], doc["reason"], doc["gtt_used_mib"]) == ("done", "spilled_to_gtt", 4096)


def test_a_second_activation_fails_instead_of_racing(node, monkeypatch):
    @dm.contextlib.contextmanager
    def taken():
        yield False
    monkeypatch.setattr(dm, "activation_lock", taken)
    assert activate("102", MAINLINE)["reason"] == "another_activation_running"
    with pytest.raises(dm.Refused, match="another activation"):
        dm.cmd_activate(["102", MAINLINE, "job2"])
    assert node.serving() == [("102", ATOMIC)]


@pytest.mark.parametrize("args", [
    ["102", "ssh.service", "j"], ["102", KCPP, "j"], ["102", "../x.service", "j"],
    ["10x", ATOMIC, "j"], ["102", ATOMIC, "BAD"], ["102", ATOMIC]])
def test_bad_targets_are_refused_without_a_job(node, args):
    with pytest.raises(dm.Refused):
        dm.cmd_activate(args)
    assert not Path(dm.JOBS_DIR).exists()


def test_activate_detaches_and_returns_the_queued_job(node, capsys):
    assert dm.cmd_activate(["102", MAINLINE, "job1"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "queued"
    launched = next(c for c in node.calls if c[0] == "systemd-run")
    assert launched[-4:] == ["run-activate", "102", MAINLINE, "job1"]
    assert node.serving() == [("102", ATOMIC)]


def test_a_crash_ends_the_job(node, monkeypatch):
    monkeypatch.setattr(dm.Activation, "execute", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        dm.cmd_run(["102", MAINLINE, "job1"])
    doc = json.loads(Path(dm.JOBS_DIR, "job1.json").read_text(encoding="utf-8"))
    assert (doc["state"], doc["reason"]) == ("failed", "crashed")


# -- readiness ---------------------------------------------------------------


@pytest.mark.parametrize("ready, body, expected", [
    ({"path": "/health", "json_true": "loaded"}, b'{"loaded": true}', True),
    ({"path": "/health", "json_true": "loaded"}, b'{"loaded": false}', False),
    ({"path": "/health", "json_true": "loaded"}, b"not json", False),
    ({"path": "/v1/models"}, b"anything", True),
])
def test_ready_means_loaded_where_the_engine_can_say(monkeypatch, ready, body, expected):
    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *exc: Any) -> Optional[bool]:
            return None

        def read(self, n: int) -> bytes:
            return body

    monkeypatch.setattr(dm.urllib.request, "urlopen", lambda url, timeout: Response())
    assert dm.is_ready({"ready": ready}, "192.0.2.1") is expected
