"""Proxmox management tools (service_binding: proxmox, DP-262).

Node/guest power ops + model swap on :5001, executed over SSH to the
pve node. Destructive tools are ``is_write: True`` so the ConfirmationManager
parks them for human approval regardless of persona execution mode;
``reboot_node`` is additionally ``irreversible``. Read tools (`pve_status`,
`list_models`, `gpu_status`) are ungated.

Results originate from infra we control (not attacker text) →
``produces_untrusted: False``, except ``container_logs`` (DP-540): a log holds
whatever the container printed, customer mail and web requests included. That tool
and ``list_containers`` serve the portal's LOGS panel; no persona ships with them.
``locality: "network"`` (SSH to the node);
``sensitivity: "internal"``, except ``container_logs``, which is ``"pii"`` for the
same reason: it keeps ToolPolicy Rule 3 armed if a persona is ever given it.

⚠️ **Every WRITE tool here is ``exfil_capable: False`` (DP-265).** Read the
reasoning before adding one that is not. The claim these tools make is narrow and
true: their arguments are vmids, guest names and model keys **discovered from the
node itself**, and in every case the value that crosses SSH is the *resolved* one —
``_resolve_guest`` matches a name locally and sends digits, ``set_active_model``
sends the discovered unit rather than the caller's string. So no model-authored
payload rides out over the SSH, and these are not data-exfil vectors. Destructive
risk is unaffected: it is covered by ``is_write`` (parked for confirmation).

The flag became load-bearing when DP-265 put untrusted HuggingFace reads on the
same persona. Without it, ``ToolPolicy`` Rule 2 sees untrusted reads in the
``huggingface`` domain beside network writes in the ``proxmox`` domain, calls
that a foreign-domain write, and quarantines ``hypr``. The alternative fix — an
``explicit_overrides`` entry — would disarm Rule 2 for that persona's whole
toolset permanently, including for tools nobody has written yet. A future proxmox
tool that genuinely does carry a model-authored string out to the node must NOT
copy this flag; it must leave the default ``True`` and the composition must be
re-reasoned.

``pve_status`` and ``list_models`` keep the default ``True`` on purpose even
though they take no arguments either: that is what sets ``has_network_read``, and
Rule 1 (network read + local write) is the protection that should fire if a local
write tool is ever added to this persona.
"""

from typing import Any, Dict, List


def _caps(*, irreversible: bool = False, exfil_capable: bool = True,
          untrusted: bool = False, sensitivity: str = "internal") -> Dict[str, Any]:
    caps: Dict[str, Any] = {
        "produces_untrusted": untrusted,
        "irreversible": irreversible,
        "locality": "network",
        "sensitivity": sensitivity,
    }
    if not exfil_capable:
        caps["exfil_capable"] = False
    return caps


_GUEST_PARAMS = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": (
                "Guest hostname exactly as pve_status reports it, "
                "case-insensitive. Preferred over vmid — it needs no kind and reads "
                "back clearly in the approval prompt."
            ),
        },
        "vmid": {
            "type": "string",
            "description": (
                "Numeric Proxmox guest id (e.g. \"100\", \"101\"). Alternative to "
                "name; requires kind. Pass one address form or the other — if you "
                "pass both they must refer to the same guest or the call is refused."
            ),
        },
        "kind": {
            "type": "string",
            "enum": ["ct", "vm"],
            "description": (
                "\"ct\" for an LXC container (pct) or \"vm\" for a QEMU VM (qm). "
                "Required with vmid. Optional with name — omit it unless the same "
                "name exists as both a container and a VM."
            ),
        },
    },
    # Neither is individually required, but one of them is: enforced in the
    # handler rather than the schema, because providers vary in how (and whether)
    # they honour anyOf/oneOf in a function schema, and a constraint the provider
    # silently drops is worse than no constraint at all — it reads as enforced.
    "required": [],
}


PROXMOX_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "is_write": False,
        "service_binding": "proxmox",
        "capabilities": _caps(),
        "function": {
            "name": "pve_status",
            "description": (
                "Audit the Proxmox node: uptime plus every guest as structured "
                "data (vmid, name, kind ct/vm, status, lock), with the raw "
                "pct list / qm list text alongside. Use this to answer what is "
                "running and to find a guest's name or id before acting."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "is_write": False,
        "service_binding": "proxmox",
        "capabilities": _caps(),
        "function": {
            "name": "list_models",
            "description": (
                "List every installed model that can serve :5001, across all "
                "inference engines (koboldcpp, Strata, Radiance) and the "
                "containers they live in, and which one is active. Read live off "
                "the box, so a model installed since the last deploy appears here. "
                "Only one runs at a time. A stopped container's models are listed "
                "too (its `hosts` row has as_of, when they were last read) and can "
                "be activated directly. `skipped` holds units that cannot start, "
                "with the problem. Use before set_active_model to see the "
                "choices. A row also carries the contextsize its unit is "
                "configured with, which is the box's own evidence about what "
                "this card can hold: a unit that has been serving :5001 has "
                "demonstrated its context fits, so a comparable model can be "
                "sized against it directly. Read this before proposing a "
                "context size, and say which installed unit you are anchoring "
                "to. A row's quantkv is the KV precision its unit runs with, "
                "read from the same unit file — an anchor is only comparable "
                "at the same quantkv, since a lower-precision cache fits "
                "more context in the same VRAM."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "is_write": False,
        "service_binding": "proxmox",
        # exfil_capable=False: no arguments at all, so there is no channel for a
        # model-controlled payload to ride out over the SSH (see DP-263).
        "capabilities": _caps(exfil_capable=False),
        "function": {
            "name": "gpu_status",
            "description": (
                "Read the GPU container's VRAM live from the card's sysfs: total, "
                "used and free MiB per card. Free MiB is the headroom beside the "
                "model that is already loaded — size a bigger context for the "
                "running model against it. A model swap gets back whatever the "
                "unit it replaces is holding, so size a set_active_model "
                "candidate against total minus what stays resident, not against "
                "free. Never reason from the card's advertised capacity or from "
                "a number you remember. Overcommitting VRAM does not raise an "
                "error: it spills to GTT and decode throughput drops by roughly "
                "half, so a unit that \"started fine\" can be the reason the box "
                "went slow. That is why a context size is worked out against "
                "these numbers and discussed, not simply picked. "
                "These numbers are complete: used already includes the driver "
                "and everything else resident on the card, so there is no "
                "separate allowance for system or driver overhead to add. Do "
                "not introduce one. With nothing loaded, used on this card is "
                "tens of MiB, not gigabytes — a large used figure means a model "
                "is resident, and subtracting it a second time as \"overhead\" "
                "will make contexts that fit comfortably look impossible. "
                "This read IS the budget, not one input to a calculated one: "
                "the way to learn what a context costs is to read this before "
                "the unit is first enabled and again after, and trust the "
                "difference. Do not build a total out of a model's byte size "
                "plus a KV figure plus buffer and margin constants — such a "
                "total has matched a real measurement on this box only by two "
                "errors cancelling, so it is guesswork wearing the shape of "
                "arithmetic."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "proxmox",
        "capabilities": _caps(irreversible=True, exfil_capable=False),
        "function": {
            "name": "reboot_node",
            "description": (
                "Reboot the Proxmox HOST (the metal). This takes down every VM "
                "and container on it. Requires human approval. Use only when the "
                "node itself is wedged — reboot a single guest instead when you can."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "proxmox",
        "capabilities": _caps(exfil_capable=False),
        "function": {
            "name": "reboot_guest",
            "description": (
                "Reboot one VM or container. Address it by name (preferred) or by "
                "vmid + kind. Requires human approval. Get names/ids from pve_status."
            ),
            "parameters": _GUEST_PARAMS,
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "proxmox",
        "capabilities": _caps(exfil_capable=False),
        "function": {
            "name": "start_guest",
            "description": (
                "Start a stopped VM or container. Address it by name (preferred) "
                "or by vmid + kind. Requires human approval."
            ),
            "parameters": _GUEST_PARAMS,
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "proxmox",
        "capabilities": _caps(exfil_capable=False),
        "function": {
            "name": "stop_guest",
            "description": (
                "Stop a running VM or container. Address it by name (preferred) or "
                "by vmid + kind. Requires human approval. This is a hard stop (like "
                "power-off), not a graceful shutdown."
            ),
            "parameters": _GUEST_PARAMS,
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "proxmox",
        # exfil_capable=False: the arg is only a lookup key against the units
        # discovered on the box (DP-332) — the handler sends the *discovered* unit
        # name, never the caller's string, so no payload can ride out over the
        # SSH. Not a data-exfil vector, so it must never trip the
        # exfil-composition rules. Destruction risk is nil (reversible model swap)
        # and any write still parks for confirmation.
        "capabilities": _caps(exfil_capable=False),
        "function": {
            "name": "set_active_model",
            "description": (
                "Swap which model serves :5001, on any engine. Stops the current "
                "model and starts the target; when the target lives in another "
                "container, the current container is shut down and the other one "
                "started, so no separate stop_guest or start_guest is needed. "
                "Requires human approval. Pass a name from list_models, or the "
                "row's unit when two engines share a name. STARTS the swap and "
                "returns immediately with state='activating' and a job_id; :5001 "
                "serves nothing until it finishes, usually one to five minutes. "
                "install_status reports state='done' only once :5001 answers with "
                "the model loaded. If the model will not start, the previous one "
                "is put back. A cold-tier target returns state='promoting' instead "
                "and does not swap at all."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Model name exactly as list_models reports it (e.g. \"fable\"), or its unit (e.g. \"strata-qwen4\") when the name is shared.",
                    },
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "is_write": False,
        "service_binding": "proxmox",
        "capabilities": _caps(),
        "function": {
            "name": "list_containers",
            "description": (
                "Every docker container on the production docker host, running or "
                "not: name, state, status and image."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "is_write": False,
        "service_binding": "proxmox",
        "capabilities": _caps(untrusted=True, sensitivity="pii"),
        "function": {
            "name": "container_logs",
            "description": (
                "The newest log lines of one docker container, oldest first, each "
                "with its UTC timestamp. Known secrets are redacted."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "container": {
                        "type": "string",
                        "description": "Container name exactly as list_containers reports it.",
                    },
                    "lines": {"type": "integer", "description": "How many lines, 1 to 5000. Default 500."},
                },
                "required": ["container"],
            },
        },
    },
]
