"""Tool handlers for the Proxmox management service (DP-262).

Eight tools behind the ``proxmox`` service binding:

- ``pve_status``      (read):  node uptime + `pct list` + `qm list`, both raw and
  parsed into a structured guest inventory (DP-327).
- ``list_models``     (read):  every model unit of every engine on every model CT,
  running or stopped, + which one is active (DP-332, DP-538).
- ``gpu_status``      (read):  live VRAM total/used/free per card, straight from
  the GPU CT's sysfs (DP-332).
- ``reboot_node``     (WRITE, irreversible → parked): reboot the metal.
- ``reboot_guest``    (WRITE → parked): reboot one VM/CT.
- ``start_guest``     (WRITE → parked): start one VM/CT.
- ``stop_guest``      (WRITE → parked): stop one VM/CT.
- ``set_active_model``(WRITE → parked): move :5001 to one of those units, on
  whichever CT it lives, as a node job (DP-538).

Every handler returns a JSON-able dict. Transport failures and disabled state are
returned as ``{"status": "error", ...}`` rather than raised, so the model gets a
clean message instead of a tool crash.

DP-327 — guests are addressable by ``name`` as well as ``vmid``. The lookup is
deliberately **local**: the inventory comes from parsing `pct list` / `qm list`
output, the name is matched here, and only the resolved digits are ever handed to
``SSHRunner``. A model-supplied hostname therefore never crosses the SSH boundary,
which keeps ``ssh.py``'s metacharacter guard seeing nothing but integers and
unit names the node itself listed — the property the whole transport's safety
argument rests on.

DP-332 — model units are **discovered**, not configured: the box is the authority
on what it contains. DP-538 moved the discovery, and the swap itself, into one
node-side verb (``services/pve/derpr_models.py``, driven by ``engines.json``):
it can see a stopped CT's units, and a swap that stops one CT and starts another
outlives both an SSH call and this process. What stays here is the part that is
derpr's: matching the caller's name against the listing, the cold tier, and the
deferral that brings the outcome back to the conversation that asked.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from config import global_config
from src.proxmox.ssh import SSHRunner, run_node_command

if TYPE_CHECKING:
    from src.tools.tool_manager import ToolManager

from src.deferral_kinds import DEFERRAL_KIND_NODE_JOB, declare_deferral
logger = logging.getLogger(__name__)

#: Accepted guest kinds → the Proxmox CLI that manages them.
_GUEST_CLI = {"ct": "pct", "vm": "qm"}

#: A DRM card directory under /sys/class/drm — ``card1``, not the connector
#: nodes (``card1-DP-1``) or ``renderD128`` that sit beside it.
_CARD_RE = re.compile(r"card\d+")

_MIB = 1024 * 1024

#: The node-side tiering verb (DP-340). Hot ggufs live on the SSD where
#: koboldcpp can serve them; cold ones live on the archive HDD. This is the only
#: thing that knows which is which.
_TIER_SCRIPT = "/usr/local/sbin/derpr-model-tier"

#: The node-side model list and activate verb, for every engine (DP-538).
_MODELS_SCRIPT = "/usr/local/sbin/derpr-models"

#: The engine whose weights ``derpr-model-tier`` manages.
_TIERED_ENGINE = "koboldcpp"


def _err(message: str) -> Dict[str, Any]:
    return {"status": "error", "message": message}


def _detail(res: Dict[str, Any]) -> str:
    """The most useful failure text a ``_run`` result carries."""
    return " — ".join(
        p for p in (res.get("message"), res.get("stderr")) if p
    ) or "unknown error"


def _model_hosts() -> List[str]:
    """The model CTs, from ``PVE_MODEL_HOST_VMID`` (comma-separated since DP-534)."""
    return [_validate_vmid(v) for v in str(global_config.PVE_MODEL_HOST_VMID).split(",") if v.strip()]


def _job_id(name: str) -> str:
    """A fresh node job id. The node accepts lowercase, digits and dashes only,
    while a discovered unit name may hold dots and capitals."""
    stem = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "model"
    return f"{stem}-{uuid.uuid4().hex[:12]}"


def _validate_vmid(vmid: str) -> str:
    """Proxmox vmids are positive integers. Reject anything else early."""
    s = str(vmid).strip()
    if not s.isdigit():
        raise ValueError(f"vmid must be a positive integer, got {vmid!r}")
    return s


def _parse_table(text: str) -> List[Dict[str, str]]:
    """Parse one of Proxmox's fixed-width CLI tables into row dicts.

    `pct list` and `qm list` disagree on both column order and column set, and
    `pct list`'s ``Lock`` column is usually blank — so whitespace-splitting a data
    row silently shifts ``Name`` into ``Lock``'s slot. Instead we read the real
    header line and slice each row at the header tokens' own column offsets, which
    is correct by construction for fixed-width output and tolerates a PVE version
    that adds or reorders a column.

    Keys are the lowercased header tokens (``vmid``, ``name``, ``status``, ``lock``
    …). Rows whose ``vmid`` is not numeric are dropped as unparseable rather than
    guessed at.
    """
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return []
    header = lines[0]
    # (start column, lowercased key) for every header token, in order.
    spans: List[Tuple[int, str]] = []
    pos = 0
    for token in header.split():
        start = header.index(token, pos)
        pos = start + len(token)
        spans.append((start, token.lower()))
    if not spans:
        return []
    # `qm list` right-aligns VMID under a header that is indented, so a vmid with
    # more digits than the header token is wide starts to the LEFT of the header's
    # column. Nothing precedes the first field, so anchor it at 0 and the overflow
    # is captured instead of truncated.
    spans[0] = (0, spans[0][1])

    rows: List[Dict[str, str]] = []
    for line in lines[1:]:
        row: Dict[str, str] = {}
        for i, (start, key) in enumerate(spans):
            end = spans[i + 1][0] if i + 1 < len(spans) else len(line)
            row[key] = line[start:end].strip()
        if row.get("vmid", "").isdigit():
            rows.append(row)
    return rows


def describe_swap(row: Dict[str, Any], inventory: Dict[str, Any]) -> str:
    """One line: what moving :5001 to ``row`` stops and starts."""
    running = [h["vmid"] for h in inventory["hosts"] if h["running"]]
    parts = [f"{row['unit']} ({row['engine']}) on CT {row['host_vmid']}"]
    live = [m["unit"] for m in inventory["models"]
            if m["state"] == "active" and m["unit"] != row["unit"]]
    if live:
        parts.append(f"stops {', '.join(live)}")
    others = [v for v in running if v != row["host_vmid"]]
    if others:
        parts.append(f"shuts down CT {', '.join(others)}")
    if row["host_vmid"] not in running:
        parts.append(f"starts CT {row['host_vmid']}")
    if row.get("tier") == "cold":
        parts.append("cold tier: this call only copies it to the SSD")
    return " · ".join(parts)


class ProxmoxToolHandler:
    def __init__(self, runner: SSHRunner | None = None) -> None:
        self._ssh = runner or SSHRunner()

    def register(self, manager: "ToolManager") -> None:
        manager.register("pve_status", self._pve_status)
        manager.register("list_models", self._list_models)
        manager.register("gpu_status", self._gpu_status)
        manager.register("reboot_node", self._reboot_node)
        manager.register("reboot_guest", self._reboot_guest)
        manager.register("start_guest", self._start_guest)
        manager.register("stop_guest", self._stop_guest)
        manager.register(
            "set_active_model", self._set_active_model,
            enricher=self._enrich_set_active_model)

    # -- guards --------------------------------------------------------------

    def _enabled(self) -> bool:
        return bool(global_config.PVE_TOOLS_ENABLED)

    async def _run(self, argv: List[str]) -> Dict[str, Any]:
        """Run one remote argv through the shared node gate (DP-348).

        The ``PVE_TOOLS_ENABLED`` check and the in-flight cap used to live here.
        They are properties of the key and of the node's sshd rather than of this
        handler, so they now live in ``ssh.run_node_command`` where every caller
        that reaches the box gets them — the HuggingFace tools had their own copy
        of this method and inherited neither.
        """
        return await run_node_command(self._ssh, argv, exit_label="remote command")

    # -- guest inventory / name resolution (DP-327) ---------------------------

    async def _guest_inventory(self) -> Dict[str, Any]:
        """Every guest on the node as ``{vmid, name, kind, status, lock}`` dicts.

        One `pct list` and one `qm list`, gathered concurrently and parsed. A
        listing that fails is reported in ``errors`` rather than aborting the
        whole inventory — a dead `qm list` should not hide the containers.
        """
        cts, vms = await asyncio.gather(
            self._run(["pct", "list"]),
            self._run(["qm", "list"]),
        )
        guests: List[Dict[str, str]] = []
        errors: List[str] = []
        for res, kind in ((cts, "ct"), (vms, "vm")):
            if res.get("status") != "ok":
                # `_detail` keeps both halves: `message` says how it failed
                # ("exited 1"), `stderr` says why. Reporting only the first is
                # what makes an inventory failure a mystery in the logs.
                errors.append(f"{kind}: {_detail(res)}")
                continue
            for row in _parse_table(res.get("stdout") or ""):
                guests.append({
                    "vmid": row.get("vmid", ""),
                    "name": row.get("name", ""),
                    "kind": kind,
                    "status": row.get("status", ""),
                    "lock": row.get("lock", ""),
                })
        return {"guests": guests, "errors": errors, "raw": {"ct": cts, "vm": vms}}

    async def _resolve_guest(
        self,
        vmid: Optional[str],
        name: Optional[str],
        kind: Optional[str],
    ) -> Dict[str, Any]:
        """Turn (vmid | name) [+ kind] into a concrete ``{vmid, kind, name}``.

        Errors are returned, never raised, so a bad target reads as a tool result.
        A bare ``vmid`` still requires ``kind``: Proxmox ids are unique per guest,
        but *we* cannot tell which CLI owns one without asking, and guessing wrong
        on a power-off is not a mistake worth risking. Addressing by name needs no
        ``kind`` — the lookup supplies it.
        """
        if not self._enabled():
            # Short-circuit before the inventory. Without this the two listings
            # each fail with the disabled error and resolution reports "no guest
            # named X" — a false statement about the node, on the path that is
            # about to power something off.
            return _err(
                "Proxmox tools are disabled (set PVE_TOOLS_ENABLED=true and mount "
                "the pve SSH key to enable)."
            )
        kind_in = (str(kind).strip().lower() or None) if kind else None
        if kind_in is not None and kind_in not in _GUEST_CLI:
            return _err(f"kind must be one of {sorted(_GUEST_CLI)}, got {kind!r}")

        vmid_in = str(vmid).strip() if vmid is not None else ""
        name_in = str(name).strip() if name is not None else ""

        if vmid_in:
            return await self._resolve_by_vmid(vmid_in, name_in, kind_in)

        if not name_in:
            return _err("pass either a guest name or a numeric vmid.")
        return await self._resolve_by_name(name_in, kind_in)

    async def _resolve_by_vmid(
        self, vmid: str, name: str, kind: Optional[str]
    ) -> Dict[str, Any]:
        """Address by numeric id, cross-checking a ``name`` if one came too."""
        try:
            resolved_vmid = _validate_vmid(vmid)
        except ValueError as e:
            return _err(str(e))
        if kind is None:
            return _err(
                "kind is required when addressing a guest by vmid "
                f"(got vmid={resolved_vmid!r}); pass kind=\"ct\" or \"vm\", or "
                "address the guest by name instead."
            )
        if not name:
            return {"status": "ok", "vmid": resolved_vmid, "kind": kind, "name": None}
        # Both address forms given. The vmid decides what runs, so an unchecked
        # `name` would be echoed into `target` — and into the approval prompt —
        # describing a guest we are not touching. That is the audit record lying,
        # which is worse than either address form being wrong on its own. Resolve
        # the name too and refuse unless the two agree.
        by_name = await self._resolve_by_name(name, kind)
        if by_name.get("status") != "ok":
            return by_name
        if by_name["vmid"] != resolved_vmid:
            return _err(
                f"name and vmid disagree: {name!r} is {by_name['kind']} "
                f"{by_name['vmid']}, not {kind} {resolved_vmid}. Re-issue with "
                "just one of them."
            )
        return by_name

    async def _resolve_by_name(self, name: str, kind: Optional[str]) -> Dict[str, Any]:
        """Match a hostname against the live inventory. Exact, case-insensitive.

        Deliberately **not** fuzzy: a near-miss is refused with the list of names
        that do exist, because the caller of this is about to power something off
        and the friendly behaviour — picking the closest match — is how you stop
        the wrong guest.
        """
        inventory = await self._guest_inventory()
        candidates = [
            g for g in inventory["guests"]
            if g["name"].lower() == name.lower()
            and (kind is None or g["kind"] == kind)
        ]
        if len(candidates) == 1:
            hit = candidates[0]
            return {"status": "ok", "vmid": hit["vmid"], "kind": hit["kind"], "name": hit["name"]}
        if candidates:
            where = ", ".join(f"{c['kind']} {c['vmid']}" for c in candidates)
            return _err(
                f"{name!r} is ambiguous — it matches {where}. Re-issue with "
                'kind="ct" or kind="vm".'
            )
        known = sorted(g["name"] for g in inventory["guests"] if g["name"])
        if inventory["errors"]:
            # A listing failed, so "not found" is not something we know — the
            # guest may be sitting in the half we could not read. On a power
            # path, unknown and absent are different answers and must not be
            # collapsed: reporting "no such guest" invites the model to go
            # looking for a near neighbour to act on instead.
            return _err(
                f"could not confirm whether a guest named {name!r} exists — the "
                f"node listing failed: {inventory['errors']}. Guests read "
                f"successfully: {known}. Fix the listing before acting."
            )
        msg = f"no guest named {name!r}"
        if kind is not None:
            msg += f" of kind {kind!r}"
        msg += f"; known guests: {known}" if known else "; the node reported no guests"
        return _err(msg)

    # -- model inventory (DP-332, DP-538) -------------------------------------

    async def _model_inventory(self) -> Dict[str, Any]:
        """``derpr-models list``, with each row's storage tier filled in.

        ``{"status": "ok", "hosts", "models", "skipped"}`` or an error dict.
        ``models`` is exactly what ``set_active_model`` can switch to; a unit it
        could not start is in ``skipped`` with the reason in ``problem``.
        """
        res, tiers = await asyncio.gather(
            self._run([_MODELS_SCRIPT, "list"]), self._tier_inventory())
        if res.get("status") != "ok":
            return _err(
                f"could not read the node's model list: {_detail(res)}. If it was "
                "refused or not found, the node's copy of services/pve/ is older "
                "than this derpr.")
        try:
            payload = json.loads(res.get("stdout") or "")
            hosts, rows = payload["hosts"], payload["models"]
            refused = payload["skipped"]
        except (ValueError, TypeError, KeyError):
            return _err("the node's model list could not be parsed")
        models = [self._tiered(row, tiers) for row in rows]
        skipped: List[Dict[str, Any]] = []
        for row in refused:
            # A cold gguf is not on the hot path, which the node reports as a
            # missing file. It is a legitimate target that costs a promotion
            # first, and hiding it would make an installed model look lost.
            tiered = self._tiered(row, tiers)
            if tiered["tier"] == "cold":
                tiered.pop("problem", None)
                models.append(tiered)
            else:
                skipped.append(row)
        return {"status": "ok", "hosts": hosts, "models": models, "skipped": skipped}

    @staticmethod
    def _tiered(row: Dict[str, Any], tiers: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """``row`` with ``tier`` (and ``pinned``). Only koboldcpp's ggufs are
        tiered; another engine's file is wherever its unit says, so hot."""
        entry = tiers.get(str(row.get("file"))) if row.get("engine") == _TIERED_ENGINE else None
        out = {**row, "tier": (entry or {}).get("tier") or "hot"}
        if entry and entry.get("pinned"):
            out["pinned"] = True
        if entry and not out.get("size_bytes"):
            out["size_bytes"] = entry.get("size_bytes")
        return out

    @staticmethod
    def _find_model(inventory: Dict[str, Any], name: str) -> Dict[str, Any]:
        """The one row ``name`` means, or an error dict.

        A friendly name or a unit name: two engines may each hold a ``qwen4``,
        and only the unit tells them apart. ``name`` is a lookup key and nothing
        else. What reaches SSH is the row's own unit, which is what keeps
        ``set_active_model``'s ``exfil_capable: False`` claim true.
        """
        wanted = str(name).strip()
        rows = inventory["models"] + inventory["skipped"]
        hits = [r for r in rows if wanted in (r["unit"], r["unit"].removesuffix(".service"))] \
            or [r for r in rows if r["name"] == wanted]
        if len(hits) > 1:
            units = ", ".join(sorted(r["unit"] for r in hits))
            return _err(f"{name!r} names more than one model; pass one of these units: {units}")
        if not hits:
            unread = [f"CT {h['vmid']} is {h['error']}" for h in inventory["hosts"] if h.get("error")]
            return _err(
                f"unknown model {name!r}; known: {sorted(r['name'] for r in inventory['models'])}"
                + (f". Not read: {'; '.join(unread)}" if unread else ""))
        if hits[0].get("problem"):
            return _err(
                f"{hits[0]['unit']} on CT {hits[0]['host_vmid']} cannot be activated: "
                f"{hits[0]['problem']}. The current model was left running.")
        return {"status": "ok", "model": hits[0]}

    async def _tier_inventory(self) -> Dict[str, Dict[str, Any]]:
        """What the node holds, keyed by gguf basename, or ``{}`` when unknown.

        Returning an empty dict on *any* failure is deliberate and is the whole
        rollout story. The node artifacts in ``services/pve/`` and the container
        image are two independent deploys (DP-332 shipped a handler against a
        wrapper that was six weeks old), so a container running this code will
        meet nodes that have never heard of ``derpr-model-tier``. Callers treat
        ``{}`` as "no tiering here" and fall back to the pre-DP-340 behaviour of
        probing the hot path directly, which is exactly right on such a node.

        The failure is therefore silent by design — but only this one. A tier
        script that *answers* and answers badly still raises.
        """
        res = await self._run([_TIER_SCRIPT, "list"])
        if res.get("status") != "ok":
            return {}
        try:
            payload = json.loads(res.get("stdout") or "")
        except (ValueError, TypeError):
            logger.warning("derpr-model-tier list returned unparseable output")
            return {}
        if payload.get("status") != "ok":
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        for entry in payload.get("models") or []:
            f = entry.get("file")
            if isinstance(f, str) and f:
                out[f] = entry
        return out

    # -- read tools ----------------------------------------------------------

    async def _pve_status(self) -> Dict[str, Any]:
        logger.info("Tool pve_status")
        if not self._enabled():
            return _err("Proxmox tools are disabled (set PVE_TOOLS_ENABLED=true).")
        # Metacharacter-free argv reads — no remote shell string is ever built
        # (the SSH runner rejects shell metacharacters), so these run as separate
        # round trips gathered concurrently.
        uptime, inventory = await asyncio.gather(
            self._run(["uptime"]),
            self._guest_inventory(),
        )
        cts = inventory["raw"]["ct"]
        vms = inventory["raw"]["vm"]
        result: Dict[str, Any] = {
            "status": "ok",
            "uptime": uptime.get("stdout") or uptime.get("message"),
            # Structured inventory (DP-327) — this is what makes pve_status a
            # topology audit rather than two blobs of text to re-read every turn.
            "guests": inventory["guests"],
            # Raw listings kept alongside: they carry columns the parse drops
            # (memory, bootdisk, pid) and are the ground truth if a PVE version
            # ever formats a table the parser cannot read.
            "containers": cts.get("stdout") or cts.get("message"),
            "vms": vms.get("stdout") or vms.get("message"),
        }
        if inventory["errors"]:
            result["inventory_errors"] = inventory["errors"]
        return result

    async def _list_models(self) -> Dict[str, Any]:
        logger.info("Tool list_models")
        if not self._enabled():
            return _err("Proxmox tools are disabled (set PVE_TOOLS_ENABLED=true).")
        # Discovered, not configured (DP-332): a unit installed on the box since
        # the last deploy is listed, and one that has been removed is not.
        inv = await self._model_inventory()
        if inv.get("status") != "ok":
            return inv
        models = inv["models"]
        result: Dict[str, Any] = {
            "status": "ok",
            "host_vmid": ",".join(h["vmid"] for h in inv["hosts"] if h["running"]),
            "hosts": inv["hosts"],
            "models": models,
        }
        if inv["skipped"]:
            result["skipped"] = inv["skipped"]
        # Say it in the result, not in a persona prompt: the cost of picking a
        # cold model is only knowable from values this call just read, and a
        # model that does not know a swap can take minutes will read the delay
        # as a hung tool and retry it.
        cold = sorted(m["name"] for m in models if m["tier"] == "cold")
        if cold:
            result["note"] = (
                f"{len(cold)} model(s) are on the cold archive tier ({', '.join(cold)}). "
                "set_active_model works on them, but promotes first: it returns "
                "state='promoting' and a job_id to poll with install_status, the copy "
                "takes minutes, and set_active_model has to be called again after it. "
                "Models marked tier='hot' switch straight away."
            )
        return result

    async def _gpu_status(self) -> Dict[str, Any]:
        """VRAM total/used/free per card on the GPU CT, read live from sysfs.

        A read, not an assertion. A card's usable VRAM is site-specific and must
        not be baked into a persona prompt or into config (DP-328) — the budget
        *formula* is portable, the numbers are not. Reading them per call is also
        the only answer that stays true when another process is already holding
        VRAM, which is the case this exists to inform.

        The card index is discovered for the same reason the units are: this box
        exposes ``card1``, not ``card0``, so a hardcoded index reads a path that
        does not exist.

        Never raises: a dead CT, a missing sysfs path, or a non-amdgpu card all
        come back as an error dict or an entry in ``errors``.
        """
        logger.info("Tool gpu_status")
        if not self._enabled():
            return _err("Proxmox tools are disabled (set PVE_TOOLS_ENABLED=true).")
        # DP-534: the card's sysfs is the host's, so any running model CT reads
        # the same numbers. The first one that answers is used.
        failures: List[str] = []
        for vmid in _model_hosts():
            res = await self._gpu_status_on(vmid)
            if res.get("status") == "ok":
                return res
            failures.append(str(res.get("message")))
        return _err("; ".join(failures))

    async def _gpu_status_on(self, vmid: str) -> Dict[str, Any]:
        """``gpu_status`` read through one CT."""
        listing = await self._run(["pct", "exec", vmid, "--", "ls", "/sys/class/drm"])
        if listing.get("status") != "ok":
            return _err(
                f"could not read /sys/class/drm on CT {vmid}: {_detail(listing)}"
            )
        # /sys/class/drm also holds connector nodes (card1-DP-1) and renderD128;
        # only the bare cardN directories carry the amdgpu mem_info files.
        cards = sorted(
            n for n in (listing.get("stdout") or "").split() if _CARD_RE.fullmatch(n)
        )
        if not cards:
            return _err(
                f"no DRM card found on CT {vmid}: /sys/class/drm lists no cardN "
                "entry (is the GPU passed through to this container?)"
            )
        gpus: List[Dict[str, Any]] = []
        errors: List[str] = []
        for card in cards:
            base = f"/sys/class/drm/{card}/device"
            res = await self._run([
                "pct", "exec", vmid, "--", "cat",
                f"{base}/mem_info_vram_total", f"{base}/mem_info_vram_used",
            ])
            values = [ln.strip() for ln in (res.get("stdout") or "").splitlines()]
            if (
                res.get("status") != "ok"
                or len(values) != 2
                or not all(v.isdigit() for v in values)
            ):
                # Only amdgpu exposes mem_info_vram_*. Report the odd card rather
                # than failing the whole call — one unreadable device must not
                # hide the card we actually care about.
                detail = res.get("stderr") or res.get("message") or "unparseable output"
                errors.append(f"{card}: no readable mem_info_vram_* ({detail})")
                continue
            total, used = int(values[0]), int(values[1])
            # free is floored from the byte difference, not from
            # total_mib - used_mib, so the three can disagree by 1 MiB. That is
            # deliberate: overstating free VRAM is the direction that gets a
            # context size picked too large.
            gpus.append({
                "card": card,
                "vram_total_mib": total // _MIB,
                "vram_used_mib": used // _MIB,
                "vram_free_mib": (total - used) // _MIB,
            })
        if not gpus:
            return _err(f"no VRAM readable on CT {vmid}: {errors}")
        result: Dict[str, Any] = {"status": "ok", "host_vmid": vmid, "gpus": gpus}
        if errors:
            result["errors"] = errors
        return result

    # -- write tools (parked for confirmation) -------------------------------

    async def _reboot_node(self) -> Dict[str, Any]:
        logger.info("Tool reboot_node")
        return await self._run(["reboot"])

    async def _guest_action(
        self,
        action: str,
        vmid: Optional[str] = None,
        kind: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Resolve the target, then run ``<pct|qm> <action> <vmid>`` on it.

        Resolution happens here, at execution — i.e. *after* a human approved the
        park — so the guest acted on is the one that exists now, and the returned
        target is echoed back into the audit record rather than only the argument
        the model typed.
        """
        target = await self._resolve_guest(vmid, name, kind)
        if target.get("status") != "ok":
            return target
        cli = _GUEST_CLI[target["kind"]]
        res = await self._run([cli, action, target["vmid"]])
        res["target"] = {
            "vmid": target["vmid"],
            "kind": target["kind"],
            "name": target.get("name"),
        }
        return res

    async def _reboot_guest(
        self, vmid: Optional[str] = None, kind: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        logger.info("Tool reboot_guest: kind=%s vmid=%s name=%s", kind, vmid, name)
        return await self._guest_action("reboot", vmid, kind, name)

    async def _start_guest(
        self, vmid: Optional[str] = None, kind: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        logger.info("Tool start_guest: kind=%s vmid=%s name=%s", kind, vmid, name)
        return await self._guest_action("start", vmid, kind, name)

    async def _stop_guest(
        self, vmid: Optional[str] = None, kind: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        logger.info("Tool stop_guest: kind=%s vmid=%s name=%s", kind, vmid, name)
        return await self._guest_action("stop", vmid, kind, name)

    async def _promote_model(
        self, name: str, unit: str, entry: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Start a cold→hot promotion and return a handle, never the result.

        This deliberately does **not** wait for the copy. A 24 GB gguf off the
        archive HDD is minutes, and a tool call held open that long is
        indistinguishable from a hung one — which is a failure mode this project
        has already paid for: DP-338 was an agent retrying a call it could not
        tell had progressed, sixteen times. Two promotions racing for the same
        hot-tier space is a worse outcome than a poll.

        :5001 is untouched here. Whatever is serving keeps serving until the
        promotion finishes and a *second* `set_active_model` swaps to it, so a
        failed promotion costs time and nothing else.
        """
        job_id = _job_id(name)
        # `entry["file"]` is the node's own basename from `derpr-model-tier
        # list`, not anything the model typed — the same rule as the unit names
        # in `_set_active_model`, and what keeps this tool's
        # `exfil_capable: False` claim true.
        res = await self._run([_TIER_SCRIPT, "promote", entry["file"], job_id])
        if res.get("status") != "ok":
            return res
        size = entry.get("size_bytes")
        # DP-345: same as an install — the copy outlives this call, the node
        # pings when it lands, and the ping resolves this park in the
        # conversation that asked for it.
        return declare_deferral({
            "status": "ok",
            "state": "promoting",
            "job_id": job_id,
            "model": name,
            "unit": unit,
            "file": entry["file"],
            "size_bytes": size,
            "note": (
                f"{name!r} is on the cold archive tier, so it is being copied "
                "to the SSD before it can serve. This call did NOT change what "
                f":5001 is serving. Poll install_status(job_id='{job_id}') — "
                "the copy takes minutes, and a poll that still says 'running' "
                "means it is working, not stuck. When it reports state='done', "
                f"call set_active_model({name!r}) again to actually switch. If "
                "it reports 'hot_tier_full_all_pinned', every other model is "
                "pinned or in use: unpin one and retry."
            ),
        }, DEFERRAL_KIND_NODE_JOB, job_id)

    async def _enrich_set_active_model(self, **kwargs: Any) -> Optional[str]:
        """What approving this swap does to the node, for the approval card.

        Failures are returned as text: an enricher that raises renders a card
        that looks ordinary while having checked nothing.
        """
        inv = await self._model_inventory()
        found = inv if inv.get("status") != "ok" else self._find_model(inv, str(kwargs.get("name")))
        if found.get("status") != "ok":
            return f"⚠️ {found.get('message')}"
        return describe_swap(found["model"], inv)

    async def _set_active_model(self, name: str) -> Dict[str, Any]:
        logger.info("Tool set_active_model: %s", name)
        if not self._enabled():
            return _err("Proxmox tools are disabled (set PVE_TOOLS_ENABLED=true).")
        inv = await self._model_inventory()
        if inv.get("status") != "ok":
            return inv
        found = self._find_model(inv, name)
        if found.get("status") != "ok":
            return found
        row = found["model"]
        if row["tier"] == "cold":
            return await self._promote_model(row["name"], row["unit"], row)
        job_id = _job_id(row["name"])
        res = await self._run([_MODELS_SCRIPT, "activate", row["host_vmid"], row["unit"], job_id])
        if res.get("status") != "ok":
            return res
        # DP-345, as for an install: the node owns the swap from here and pings
        # when it ends. It matters more here than for a download, because the
        # model being replaced may be the one running this very conversation.
        return declare_deferral({
            "status": "ok",
            "state": "activating",
            "job_id": job_id,
            "active_model": row["name"],
            "unit": row["unit"],
            "engine": row["engine"],
            "host_vmid": row["host_vmid"],
            "size_bytes": row.get("size_bytes"),
            "plan": describe_swap(row, inv),
            "note": (
                "The swap has STARTED, not finished. The node stops the current "
                "model, switches containers if the target lives in another one, and "
                "loads the weights; :5001 answers nothing meanwhile, usually for one "
                f"to five minutes. Poll install_status(job_id='{job_id}'): state='done' "
                "means :5001 answered with the model loaded, so do not say it is live "
                "before that. If it fails, the node puts the previous model back, and "
                "the job's `previous` field says whether that worked. Do NOT re-run "
                "set_active_model while the job is running."
            ),
        }, DEFERRAL_KIND_NODE_JOB, job_id)
