#!/usr/bin/env python3
"""derpr-models: one model list and one activate verb across every inference CT (DP-538).

Deployed to the Proxmox node as ``/usr/local/sbin/derpr-models``.

    derpr-models list
    derpr-models activate     <vmid> <unit> <job>
    derpr-models run-activate <vmid> <unit> <job>    (systemd only, not in the wrapper)

The R9700 is shared by several containers (``engines.json`` is the registry of
what runs where) and only one engine may hold it. ``list`` reports every model
unit of every engine, including those in stopped containers; ``activate`` moves
:5001 to one of them, across containers if need be.

Design rules that are load-bearing:

* **A stopped CT's units come from a snapshot**, taken whenever it is read
  running and again right before ``activate`` stops it. Units change only while
  a CT runs, so the snapshot is the truth, and nothing has to mount a stopped
  rootfs (which takes a PVE lock that blocks the next ``pct start``).
* **Model files are checked on the host**, through the CT's own ``mpN`` lines,
  so presence is known for a stopped CT too.
* **``activate`` detaches** like an install: it takes longer than an SSH call
  may. ``done`` means the endpoint answered with the model loaded, not that
  systemd forked a process (DP-353).
* **A failed activation puts the previous model back**, so a model that will
  not start does not leave :5001 empty.
* A CT writes its own files. Every string taken from one is matched against a
  fixed pattern before it is published, and a path is followed only through the
  CT's bind mounts.
"""

from __future__ import annotations

import contextlib
import glob
import importlib
import json
import os
import posixpath
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

SETTINGS_FILE = "/etc/default/derpr-model-install"


def _settings() -> Dict[str, str]:
    """The installer's KEY=value settings file, under the environment."""
    out: Dict[str, str] = {}
    with contextlib.suppress(OSError):
        with open(SETTINGS_FILE, encoding="utf-8") as fh:
            for line in fh:
                key, sep, value = line.split("#", 1)[0].strip().partition("=")
                if sep and re.fullmatch(r"[A-Z_]+", key):
                    out[key] = value.strip().strip("'\"")
    return {**out, **os.environ}


_ENV = _settings()
REGISTRY = _ENV.get("ENGINES_FILE", "/usr/local/share/derpr/engines.json")
JOBS_DIR = _ENV.get("JOBS_DIR", "/srv/archive/.jobs")
STATE_DIR = _ENV.get("MODELS_STATE_DIR", "/var/lib/derpr-models")
CALLBACK_URL = _ENV.get("DERPR_CALLBACK_URL", "")
SYSFS_GLOB = _ENV.get("GPU_SYSFS_GLOB", "/sys/class/drm/card*/device")
#: The CT r9700-lastused.service starts on boot. The CT hookscript writes it only on a CT
#: start, so a swap inside an already-running CT has to write it here (DP-549).
LAST_CT_FILE = _ENV.get("LAST_CT_FILE", "/var/lib/r9700/last-ct")

SERVE_PORT = 5001
#: The DP-421 ExecCondition's own threshold: above it a unit refuses to start.
GPU_IDLE_BYTES = 2 << 30
#: GTT held past this means weights spilled out of VRAM, which halves decode.
GTT_SPILL_BYTES = 1 << 30
GPU_RELEASE_WAIT_S = 90.0
CT_BOOT_WAIT_S = 90.0
POLL_S = 2.0

_VMID_RE = re.compile(r"[0-9]+")
_JOB_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
_UNIT_NAME_RE = re.compile(r"[A-Za-z0-9._-]+\.service")
_PATH_RE = re.compile(r"/[A-Za-z0-9._/-]+")
_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
#: Strata's --kv names as koboldcpp's --quantkv numbers, so rows compare.
_KV = {"f16": 0, "bf16": 0, "fp16": 0, "int8": 1, "q8_0": 1, "int4": 2, "q4_0": 2, "q4_1": 2}


class Refused(Exception):
    """A request that changes nothing, with the reason to print."""


class StepFailed(Exception):
    """An activation step failed: (step, reason), both from a fixed vocabulary."""

    def __init__(self, step: str, reason: str) -> None:
        super().__init__(f"{step}: {reason}")
        self.step = step
        self.reason = reason


def log(message: str) -> None:
    with contextlib.suppress(OSError):
        subprocess.run(["logger", "-t", "derpr-models", "--", message], check=False)


def run(argv: List[str], timeout: float = 60) -> Tuple[int, str]:
    """Exit code and stdout; a timeout or a missing binary is a non-zero exit."""
    try:
        res = subprocess.run(
            argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            errors="replace", timeout=timeout, check=False)
    except (subprocess.TimeoutExpired, OSError) as e:
        return 124, str(e)
    return res.returncode, res.stdout


def in_ct(vmid: str, *argv: str, timeout: float = 60) -> Tuple[int, str]:
    return run(["pct", "exec", vmid, "--", *argv], timeout)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: str, doc: Dict[str, Any]) -> None:
    """Rename into place, so a reader never sees half a document."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    os.replace(tmp, path)


def record_last_ct(vmid: str) -> None:
    """Boot into ``vmid`` after a node restart; renamed into place like the hookscript does.

    Best effort: by now the other CT is already down, and a failure here must not end the
    activation without its start or rollback.
    """
    try:
        os.makedirs(os.path.dirname(LAST_CT_FILE), exist_ok=True)
        tmp = f"{LAST_CT_FILE}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(f"{vmid}\n")
        os.replace(tmp, LAST_CT_FILE)
    except OSError as e:
        log(f"could not record CT {vmid} in {LAST_CT_FILE}: {e}")


# -- registry ----------------------------------------------------------------


def load_engines() -> List[Dict[str, Any]]:
    with open(REGISTRY, encoding="utf-8") as fh:
        engines: List[Dict[str, Any]] = json.load(fh)["engines"]
    return engines


def hosts_of(engines: List[Dict[str, Any]]) -> List[str]:
    return sorted({e["vmid"] for e in engines})


def engines_for_unit(
    engines: List[Dict[str, Any]], vmid: str, unit: str,
) -> List[Dict[str, Any]]:
    """The registry entries whose prefix names ``unit`` on this CT.

    ``<prefix>-<name>.service``, or the bare ``<prefix>.service``: CT102's
    mainline Strata is ``strata.service`` with the model in a drop-in.
    """
    return [
        e for e in engines
        if e["vmid"] == vmid and re.fullmatch(
            rf"{re.escape(e['unit_prefix'])}(-[A-Za-z0-9._-]+)?\.service", unit)
    ]


def friendly_name(prefix: str, unit: str) -> str:
    return unit[: -len(".service")][len(prefix) + 1:] or prefix


# -- one unit ----------------------------------------------------------------


def flag(tokens: List[str], name: str) -> Optional[str]:
    """``--flag value`` or ``--flag=value``."""
    for i, token in enumerate(tokens):
        if token == name and i + 1 < len(tokens):
            return tokens[i + 1]
        if token.startswith(name + "="):
            return token[len(name) + 1:]
    return None


def as_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def exec_tokens(exec_start: str) -> List[str]:
    """The argv out of systemd's ``{ path=… ; argv[]=… ; ignore_errors=… }``."""
    match = re.search(r"argv\[\]=(.*?) ;", exec_start)
    return (match.group(1) if match else exec_start).split()


def ct_mounts(config: str) -> Dict[str, str]:
    """CT path -> host path, from ``pct config``'s bind-mount ``mpN`` lines."""
    mounts: Dict[str, str] = {}
    for line in config.splitlines():
        match = re.match(r"mp\d+: (/[^,]+),(.*)$", line)
        if not match:
            continue
        options = dict(o.split("=", 1) for o in match.group(2).split(",") if "=" in o)
        if options.get("mp"):
            mounts[options["mp"].rstrip("/")] = match.group(1).rstrip("/")
    return mounts


def host_path(mounts: Dict[str, str], path: str, depth: int = 0) -> Optional[str]:
    """``path`` inside the CT as a host path, or None if no bind mount covers it.

    Symlinks are resolved here, as the CT would see them: an absolute target
    read by the host would name a host file, and the CT can write some of these
    directories.
    """
    if not _PATH_RE.fullmatch(path) or ".." in path.split("/") or depth > 16:
        return None
    path = posixpath.normpath(path)
    inside = next((m for m in sorted(mounts, key=len, reverse=True)
                   if path.startswith(m + "/")), None)
    if inside is None:
        return None
    parts = path[len(inside) + 1:].split("/")
    real = mounts[inside]
    for i, part in enumerate(parts):
        real = f"{real}/{part}"
        if os.path.islink(real):
            parent = posixpath.join(inside, *parts[:i])
            target = posixpath.join(parent, os.readlink(real), *parts[i + 1:])
            return host_path(mounts, posixpath.normpath(target), depth + 1)
    return real


def gguf_parts(path: str) -> List[str]:
    """Every part of a split gguf, or the one path."""
    match = _SPLIT_RE.search(path)
    if not match:
        return [path]
    total = int(match.group(2))
    stem = path[: match.start()]
    return [f"{stem}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]


def strata_preset(mounts: Dict[str, str], tokens: List[str]) -> Dict[str, Any]:
    """The preset a Strata unit's ``--config`` names, or ``{}``."""
    path = host_path(mounts, flag(tokens, "--config") or "")
    if path is None:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def docker_mount_source(tokens: List[str], dst: Optional[str] = None) -> Optional[str]:
    """The ``src=`` of the bind mount that holds the model.

    With ``dst`` (the registry's ``model_mount_dst``), the mount whose target is
    that path: Paiton mounts its weight-cache directory at ``/models/cache``
    (DP-549). Without it, the ``--mount type=bind,src=<file>.rad,…``
    Radiance's units carry.
    """
    for i, token in enumerate(tokens):
        value = tokens[i + 1] if token == "--mount" and i + 1 < len(tokens) else (
            token[len("--mount="):] if token.startswith("--mount=") else "")
        fields = dict(p.split("=", 1) for p in value.split(",") if "=" in p)
        src = fields.get("src") or fields.get("source") or ""
        target = fields.get("dst") or fields.get("destination") or fields.get("target") or ""
        if src and (target.rstrip("/") == dst.rstrip("/") if dst else src.endswith(".rad")):
            return src
    return None


def _engine_for(candidates: List[Dict[str, Any]], exe: str) -> Dict[str, Any]:
    """Which build runs the unit. Strata's geometry is compiled in, so two
    builds share a CT and a prefix and only the binary tells them apart; the
    entry that names no ``exe_roots`` takes the rest."""
    for engine in candidates:
        if any(exe.startswith(root) for root in engine.get("exe_roots", [])):
            return engine
    return next((e for e in candidates if not e.get("exe_roots")), candidates[0])


def _runs(engine: Dict[str, Any], tokens: List[str], mounts: Dict[str, str]) -> Dict[str, Any]:
    """What a unit's argv says it runs: ``model``, the ``extra`` paths it also
    needs, ``exe``, ``contextsize`` and ``quantkv``, each where it is stated."""
    source = engine["model_source"]
    if source == "docker-mount":
        return {"model": docker_mount_source(tokens, engine.get("model_mount_dst"))}
    if source == "strata-preset":
        preset = strata_preset(mounts, tokens)
        args = [str(a) for a in preset.get("args") or []]
        # The per-model engines (glimmer, nemochonk; DP-559) say --model / --ctx, and
        # NemoChonk's drafter is a preset key that the server turns into a flag.
        extra = (flag(args, "--pack"), flag(args, "--mtp"), flag(args, "--draft"),
                 preset.get("nemochonk_dmtp5"))
        return {
            "model": flag(args, "--native") or flag(args, "--model"),
            "extra": [str(p) for p in extra if p],
            "exe": str(preset.get("exe") or ""),
            "contextsize": as_int(flag(args, "--max-context") or flag(args, "--ctx")),
            "quantkv": _KV.get(flag(args, "--kv") or ""),
        }
    return {
        "model": flag(tokens, "--model"),
        "contextsize": as_int(flag(tokens, "--contextsize")),
        "quantkv": as_int(flag(tokens, "--quantkv")),
    }


def describe(
    engines: List[Dict[str, Any]], vmid: str, unit: Dict[str, str], mounts: Dict[str, str],
) -> Dict[str, Any]:
    """One unit as a model row. ``problem`` says why it cannot be activated."""
    candidates = engines_for_unit(engines, vmid, unit["Id"])
    tokens = exec_tokens(unit.get("ExecStart", ""))
    runs = _runs(candidates[0], tokens, mounts)
    model = runs["model"]
    engine = _engine_for(candidates, runs.get("exe", ""))
    row: Dict[str, Any] = {
        "name": friendly_name(engine["unit_prefix"], unit["Id"]),
        "unit": unit["Id"],
        "engine": engine["id"],
        "host_vmid": vmid,
        "state": unit.get("ActiveState") or "unknown",
        "enabled": unit.get("UnitFileState") == "enabled",
        "port": as_int(flag(tokens, "--port")) or engine["default_port"],
    }
    row.update({k: runs[k] for k in ("contextsize", "quantkv") if runs.get(k) is not None})
    if not model:
        row["problem"] = "its unit names no readable model"
        return row
    size = 0
    for path in gguf_parts(model) + runs.get("extra", []):
        real = host_path(mounts, path)
        if real is None:
            row["problem"] = "its model path is not on a shared mount"
        elif not os.path.exists(real):
            row["problem"] = "its model file is missing"
        elif os.path.isfile(real):
            size += os.path.getsize(real)
        elif os.path.isdir(real):  # a weight directory (Paiton, DP-549): its files, links not followed
            for root, _, files in os.walk(real):
                size += sum(os.path.getsize(p) for p in (os.path.join(root, f) for f in files)
                            if os.path.isfile(p) and not os.path.islink(p))
    if _PATH_RE.fullmatch(model):
        row["file"] = posixpath.basename(model)
    row["size_bytes"] = size
    return row


# -- one CT ------------------------------------------------------------------


def ct_states() -> Dict[str, str]:
    code, out = run(["pct", "list"])
    if code != 0:
        raise Refused("pct list failed")
    rows = (line.split() for line in out.splitlines()[1:])
    return {r[0]: r[1] for r in rows if len(r) >= 2}


def ct_config(vmid: str) -> str:
    return run(["pct", "config", vmid])[1]


def read_units(engines: List[Dict[str, Any]], vmid: str) -> Optional[List[Dict[str, str]]]:
    """Every registry unit on a RUNNING CT, or None if the CT did not answer."""
    code, out = in_ct(vmid, "systemctl", "list-unit-files", "--type=service",
                      "--no-legend", "--no-pager")
    if code != 0:
        return None
    names = [t[0] for t in (line.split() for line in out.splitlines())
             if t and engines_for_unit(engines, vmid, t[0])]
    if not names:
        return []
    code, out = in_ct(vmid, "systemctl", "show", *names, "--no-pager",
                      "--property=Id,ActiveState,UnitFileState,ExecStart")
    if code != 0:
        return None
    units = []
    for block in out.split("\n\n"):
        unit = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if unit.get("Id") in names:
            units.append(unit)
    return units


def snapshot_path(vmid: str) -> str:
    return os.path.join(STATE_DIR, f"units-{vmid}.json")


def ct_units(
    engines: List[Dict[str, Any]], vmid: str, running: bool,
) -> Tuple[Optional[List[Dict[str, str]]], Optional[str]]:
    """``(units, as_of)``; ``as_of`` is None for a live read. A live read
    refreshes the snapshot; a stopped CT answers from it, with nothing active."""
    if running:
        units = read_units(engines, vmid)
        if units is not None:
            with contextlib.suppress(OSError):
                write_json(snapshot_path(vmid), {"as_of": now(), "units": units})
        return units, None
    try:
        with open(snapshot_path(vmid), encoding="utf-8") as fh:
            snap = json.load(fh)
    except (OSError, ValueError):
        return None, None
    return [{**u, "ActiveState": "inactive"} for u in snap["units"]], snap["as_of"]


def inventory(engines: List[Dict[str, Any]]) -> Dict[str, Any]:
    states = ct_states()
    hosts: List[Dict[str, Any]] = []
    models: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for vmid in hosts_of(engines):
        running = states.get(vmid) == "running"
        host: Dict[str, Any] = {"vmid": vmid, "running": running}
        hosts.append(host)
        units, as_of = ct_units(engines, vmid, running)
        if as_of:
            host["as_of"] = as_of
        if units is None:
            host["error"] = (
                "running, but its units could not be read" if running else
                "stopped, and its units have never been read: start it once")
            continue
        mounts = ct_mounts(ct_config(vmid))
        for unit in units:
            row = describe(engines, vmid, unit, mounts)
            # A unit on another port, or naming none where the engine has no
            # default, is a helper (a draft server, strata-restore).
            if row["port"] == SERVE_PORT:
                (skipped if "problem" in row else models).append(row)
    return {"status": "ok", "hosts": hosts, "models": models, "skipped": skipped}


# -- activation --------------------------------------------------------------


def gpu_used() -> Tuple[int, int]:
    """``(vram, gtt)`` bytes held, over every card."""
    totals = []
    for kind in ("vram", "gtt"):
        total = 0
        for path in glob.glob(f"{SYSFS_GLOB}/mem_info_{kind}_used"):
            with contextlib.suppress(OSError, ValueError):
                with open(path, encoding="ascii") as fh:
                    total += int(fh.read())
        totals.append(total)
    return totals[0], totals[1]


def wait_for(check: Callable[[], bool], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not check():
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_S)
    return True


def is_ready(engine: Dict[str, Any], address: str) -> bool:
    """The engine answers, and says its model is loaded where it can say so."""
    ready = engine["ready"]
    try:
        with urllib.request.urlopen(
                f"http://{address}:{SERVE_PORT}{ready['path']}", timeout=5) as res:
            body = res.read(1 << 20)
        return not ready.get("json_true") or json.loads(body).get(ready["json_true"]) is True
    except (OSError, ValueError, AttributeError):
        return False


@contextlib.contextmanager
def activation_lock() -> Iterator[bool]:
    """Held for a whole activation. Yields False, at once, when one is running."""
    # By name: the module exists only where this runs, and the type checker also
    # runs on Windows.
    fcntl = importlib.import_module("fcntl")
    os.makedirs(STATE_DIR, exist_ok=True)
    with open(os.path.join(STATE_DIR, ".activate.lock"), "w", encoding="ascii") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True


class Activation:
    """One ``activate`` job: move :5001 to ``unit`` on ``vmid``, or put it back."""

    def __init__(self, vmid: str, unit: str, job: str) -> None:
        self.vmid = vmid
        self.unit = unit
        self.job = job
        self.engines = load_engines()
        self.row: Dict[str, Any] = {}
        self.started = now()
        self.job_file = os.path.join(JOBS_DIR, f"{job}.json")

    # -- job record: the installer's schema, read by the same `status` verb

    def status(self, state: str, step: str, reason: str = "", **extra: Any) -> Dict[str, Any]:
        finished = state in ("done", "failed")
        doc = {
            "job_id": self.job, "kind": "activate", "state": state, "step": step,
            "reason": reason, "name": self.row.get("name", ""), "unit": self.unit,
            "engine": self.row.get("engine", ""), "host_vmid": self.vmid,
            "file": self.row.get("file", ""), "size_bytes": self.row.get("size_bytes", 0),
            "started": self.started, "finished": now() if finished else "", **extra,
        }
        write_json(self.job_file, doc)
        if finished:
            self.ping()
        return doc

    def ping(self) -> None:
        """DP-343's doorbell: the job id and nothing else. Best effort."""
        if not CALLBACK_URL:
            return
        request = urllib.request.Request(
            CALLBACK_URL, data=json.dumps({"job_id": self.job}).encode(),
            headers={"Content-Type": "application/json"})
        for attempt in range(3):
            if attempt:
                time.sleep(3)
            with contextlib.suppress(OSError, ValueError):
                with urllib.request.urlopen(request, timeout=10):
                    return
        log(f"callback FAILED for job={self.job}")

    # -- the request

    def check(self) -> Dict[str, Any]:
        """Find and vet the target. Raises Refused; changes nothing."""
        inv = inventory(self.engines)
        for row in inv["models"] + inv["skipped"]:
            if (row["host_vmid"], row["unit"]) == (self.vmid, self.unit):
                if "problem" in row:
                    raise Refused(f"{self.unit} on CT {self.vmid}: {row['problem']}")
                self.row = row
                return inv
        raise Refused(f"no model unit {self.unit} on CT {self.vmid}")

    # -- the moves

    def claim_ct(self, vmid: str) -> None:
        """Make ``vmid`` the one running inference CT."""
        states = ct_states()
        for other in hosts_of(self.engines):
            if other == vmid or states.get(other) != "running":
                continue
            ct_units(self.engines, other, True)  # last look before it goes dark
            run(["pct", "shutdown", other, "--timeout", "150", "--forceStop", "1"], timeout=240)
            if ct_states().get(other) == "running":
                raise StepFailed("stop", "ct_would_not_stop")
        if states.get(vmid) != "running":
            if run(["pct", "start", vmid], timeout=120)[0] != 0:
                raise StepFailed("start", "ct_would_not_start")
        if not wait_for(lambda: read_units(self.engines, vmid) is not None, CT_BOOT_WAIT_S):
            raise StepFailed("start", "ct_not_ready")
        record_last_ct(vmid)

    def stop_units(self, vmid: str, keep: str) -> None:
        """Stop and disable every other unit on ``vmid`` that could take :5001.

        Decided by port, not by name: a helper on another port is left alone.
        """
        mounts = ct_mounts(ct_config(vmid))
        for unit in read_units(self.engines, vmid) or []:
            idle = unit.get("ActiveState") == "inactive" and unit.get("UnitFileState") != "enabled"
            if unit["Id"] == keep or idle:
                continue
            if describe(self.engines, vmid, unit, mounts)["port"] != SERVE_PORT:
                continue
            if in_ct(vmid, "systemctl", "disable", "--now", unit["Id"], timeout=180)[0] != 0:
                raise StepFailed("stop", "unit_would_not_stop")

    def serve(self, row: Dict[str, Any], report: bool) -> None:
        """Make ``row`` the model on :5001 and wait until it answers."""
        vmid, unit = row["host_vmid"], row["unit"]
        engine = next(e for e in self.engines if e["id"] == row["engine"])
        if report:
            self.status("running", "stop")
        self.claim_ct(vmid)
        self.stop_units(vmid, keep=unit)
        if in_ct(vmid, "systemctl", "is-active", "--quiet", unit)[0] != 0:
            # The unit's ExecCondition waits only 10 s and then *skips* the
            # start with exit 0, so the release is waited out here.
            if not wait_for(lambda: sum(gpu_used()) < GPU_IDLE_BYTES, GPU_RELEASE_WAIT_S):
                raise StepFailed("start", "gpu_still_busy")
        if in_ct(vmid, "systemctl", "enable", "--now", unit, timeout=180)[0] != 0:
            raise StepFailed("start", "unit_would_not_start")
        if report:
            self.status("running", "load")
        address = re.search(r"^net0:.*\bip=([0-9.]+)/", ct_config(vmid), re.M)
        if address is None:
            raise StepFailed("load", "ct_has_no_address")
        host = address.group(1)
        restarts = self._live(vmid, unit).get("NRestarts")

        def settled() -> bool:
            live = self._live(vmid, unit)
            if live and (live.get("ActiveState") in ("failed", "inactive")
                         or live.get("NRestarts") != restarts):
                raise StepFailed("load", "engine_exited")
            return is_ready(engine, host)

        if not wait_for(settled, engine["ready_timeout_s"]):
            raise StepFailed("load", "not_ready_in_time")

    @staticmethod
    def _live(vmid: str, unit: str) -> Dict[str, str]:
        code, out = in_ct(vmid, "systemctl", "show", unit, "--property=ActiveState,NRestarts")
        if code != 0:
            return {}
        return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)

    def execute(self) -> int:
        with activation_lock() as held:
            if not held:
                self.status("failed", "check", "another_activation_running")
                return 1
            try:
                inv = self.check()
            except Refused as e:
                log(f"FAIL job={self.job} {e}")
                self.status("failed", "check", "target_gone")
                return 1
            running = {h["vmid"] for h in inv["hosts"] if h["running"]}
            live = [r for r in inv["models"] if r["host_vmid"] in running]
            previous = next((r for r in live if r["state"] == "active"), None)
            try:
                self.serve(self.row, report=True)
            except (StepFailed, Refused) as e:
                failed = e if isinstance(e, StepFailed) else StepFailed("stop", "node_unreadable")
                log(f"FAIL job={self.job} {self.unit}: {failed}")
                self.status("failed", failed.step, failed.reason, previous=self.restore(previous))
                return 1
            ct_units(self.engines, self.vmid, True)
            vram, gtt = gpu_used()
            self.status("done", "serving", "spilled_to_gtt" if gtt > GTT_SPILL_BYTES else "",
                        vram_used_mib=vram >> 20, gtt_used_mib=gtt >> 20)
            log(f"DONE job={self.job} {self.unit} on CT {self.vmid} serves :{SERVE_PORT}")
            return 0

    def restore(self, previous: Optional[Dict[str, Any]]) -> str:
        """Put the old model back after a failure: restored | not_restored | none."""
        if previous is None or \
                (previous["host_vmid"], previous["unit"]) == (self.vmid, self.unit):
            return "none"
        self.status("running", "rollback")
        # On another CT the failed target would stay enabled there, and be
        # tried again the next time that CT boots.
        in_ct(self.vmid, "systemctl", "disable", "--now", self.unit, timeout=180)
        try:
            self.serve(previous, report=False)
        except (StepFailed, Refused) as e:
            log(f"ROLLBACK FAILED job={self.job} {previous['unit']}: {e}")
            return "not_restored"
        log(f"ROLLBACK job={self.job} {previous['unit']} serves again")
        return "restored"


# -- verbs -------------------------------------------------------------------


def _activation(args: List[str]) -> Activation:
    if len(args) != 3:
        raise Refused("expected <vmid> <unit> <job>")
    vmid, unit, job = args
    if not (_VMID_RE.fullmatch(vmid) and _UNIT_NAME_RE.fullmatch(unit) and _JOB_RE.fullmatch(job)):
        raise Refused("invalid argument")
    return Activation(vmid, unit, job)


def cmd_activate(args: List[str]) -> int:
    act = _activation(args)
    with activation_lock() as held:
        if not held:
            raise Refused("another activation is running; wait for it to finish")
    act.check()
    if os.path.exists(act.job_file):
        raise Refused(f"job {act.job} already exists")
    doc = act.status("queued", "starting")
    code, _ = run(["systemd-run", "--collect", f"--unit=modelactivate-{act.job}",
                   os.path.abspath(__file__), "run-activate", *args])
    if code != 0:
        os.unlink(act.job_file)
        raise Refused("could not start the background job")
    log(f"ALLOW activate {act.unit} on CT {act.vmid} job={act.job}")
    print(json.dumps(doc))
    return 0


def cmd_run(args: List[str]) -> int:
    act = _activation(args)
    try:
        return act.execute()
    except Exception as e:  # a crash must not leave the job "running" for good
        log(f"CRASH job={act.job}: {e!r}")
        act.status("failed", "internal", "crashed")
        raise


def main(argv: List[str]) -> int:
    verb, args = (argv[0] if argv else ""), argv[1:]
    try:
        if verb == "list" and not args:
            print(json.dumps(inventory(load_engines())))
            return 0
        if verb == "activate":
            return cmd_activate(args)
        if verb == "run-activate":
            return cmd_run(args)
    except Refused as e:
        log(f"REFUSE: {e}")
        print(f"derpr-models: {e}", file=sys.stderr)
        return 1
    print("usage: derpr-models list | activate <vmid> <unit> <job>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
