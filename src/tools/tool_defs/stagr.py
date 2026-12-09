"""stagr setup-VM tools (service_binding: stagr, DP-456).

The setup VM's LAN and WAN are switches, off by default, and its WAN goes only
through a host allowlist (DP-465), so ``stagr_shell`` is a read (ungated): the
network is gated, not each command. ``codr_shell`` is ungated for the same
reason (DP-462): codr's sandbox is offline and restorable, and the handler runs
it only between codr's turns. Everything that crosses a boundary is
``is_write`` and parked for approval: turning a switch on, approving a host,
copying files out of codr's sandbox, and queueing a codr task
(``queue_codr_task``: the approval is the operator's approval of stagr's plan,
and where they see the hidden check; DERPR allocates the ticket's ``CD-NNN``, DP-489).
Like every tool (DP-497), each runs without the prompt when stagr's tool policy lists it
under ``allow`` and parks under ``ask``; stagr ships all four under ask. ``sandbox_net_status`` and
``set_sandbox_net`` are the portal panel's (the operator's click is the
approval there), as is ``copy_codr_to_dt21`` (DP-532); no persona ships with them. ``copy_to_codr`` is not: ``codr_shell`` can already write
any file there, so a gate on the copy would only be a convention.

``stagr_shell`` returns whatever the VM fetched from the web, and
``codr_shell`` whatever was copied in from there, so both are
``produces_untrusted``. Every tool here is in the one ``stagr`` domain, which
keeps ToolPolicy Rule 2 (untrusted read + foreign network write) closed: the
writes go to the same boxes the reads come from. Adding a tool from another
domain to the setup persona re-arms it, as it should.
"""

from typing import Any, Dict, List


def _caps(*, untrusted: bool = False) -> Dict[str, Any]:
    return {
        "produces_untrusted": untrusted,
        "irreversible": False,
        "locality": "network",
        "sensitivity": "internal",
    }


def _file_tools(box: str, where: str, workdir: str, gate: str) -> List[Dict[str, Any]]:
    """`<box>_read_file` and `<box>_edit_file` (DP-516): the same two tools on
    each box. Neither is is_write, for the reason that box's shell is not;
    both return file content, so both are produces_untrusted like the shells."""
    path = {"type": "string", "description": f"The file, relative to {workdir}."}
    return [
        {
            "type": "function",
            "is_write": False,
            "service_binding": "stagr",
            "capabilities": _caps(untrusted=True),
            "function": {
                "name": f"{box}_read_file",
                "description": (
                    f"Read a UTF-8 text file in {where} as numbered lines. Read before you edit, and "
                    f"copy old_text from here exactly.{gate}"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": path,
                        "offset": {"type": "integer", "description": "First line to show (1-based). Default 1."},
                        "limit": {"type": "integer", "description": "How many lines. Default 400."},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "is_write": False,
            "service_binding": "stagr",
            "capabilities": _caps(untrusted=True),
            "function": {
                "name": f"{box}_edit_file",
                "description": (
                    f"Change a text file in {where}: replace old_text, which must occur exactly once, "
                    "with new_text. Returns the diff. With an empty old_text it creates a file that "
                    "does not exist yet. Keeps the file's permissions; refuses symlinks and files that "
                    f"are not UTF-8. Prefer this to sed or a heredoc for changing a file.{gate}"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": path,
                        "old_text": {"type": "string",
                                     "description": "The exact text to replace, with enough lines around it "
                                                    "to be unique. Empty to create a new file."},
                        "new_text": {"type": "string", "description": "What replaces it."},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
    ]


STAGR_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "is_write": False,
        "service_binding": "stagr",
        "capabilities": _caps(untrusted=True),
        "function": {
            "name": "stagr_shell",
            "description": (
                "Run a bash command on stagr, your setup VM (Debian 13, user agent with "
                "passwordless sudo, git, python3, pip, curl). It starts in /home/agent/work. "
                "Its LAN and WAN are switches, normally off (see list_web_access). With WAN on, "
                "the internet is web only (HTTP, HTTPS on 443) through a proxy that admits "
                "allowlisted hosts (GitHub, PyPI, Debian mirrors by default): clone over https, "
                "never git@. A refused host fails with HTTP 403 from the proxy: ask for it with "
                "request_web_access instead of working around it. Returns the "
                "exit code and the output (stdout and stderr together; the middle of very "
                "long output is cut)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash to run. May be several lines."},
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "Kill it after this long. Default 600, at most 3600.",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "is_write": False,
        "service_binding": "stagr",
        "capabilities": _caps(),
        "function": {
            "name": "list_web_access",
            "description": (
                "Show stagr's two network switches (LAN, WAN: on or off) and the hosts its WAN "
                "lets through: the defaults (each admits its subdomains; '=' means that host "
                "only), then the hosts approved since WAN went on."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "stagr",
        "capabilities": _caps(),
        "function": {
            "name": "request_web_access",
            "description": (
                "Ask Adam to let stagr reach one more host through the proxy. Needs his "
                "approval (unless he set it to allow), and stagr's WAN must be on. It admits exactly that host "
                "(not its subdomains) until stagr's WAN goes off."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "host": {"type": "string", "description": "A bare host name: no scheme, port or path, no IP address."},
                    "reason": {"type": "string", "description": "What you need it for, in one sentence."},
                },
                "required": ["host", "reason"],
            },
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "stagr",
        "capabilities": _caps(),
        "function": {
            "name": "request_network",
            "description": (
                "Ask Adam to turn one of stagr's network switches on. Needs his approval (unless he set it to allow). "
                "wan: the internet through the proxy allowlist (web only). lan: the shared folder "
                "on dt21 (~/work/dt21) and nothing else at home, not even DNS. Ask only for "
                "what the job needs; Adam turns it off again."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "zone": {"type": "string", "enum": ["lan", "wan"], "description": "Which switch."},
                    "reason": {"type": "string", "description": "What you need it for, in one sentence."},
                },
                "required": ["zone", "reason"],
            },
        },
    },
    {
        "type": "function",
        "is_write": False,
        "service_binding": "stagr",
        "capabilities": _caps(),
        "function": {
            "name": "sandbox_net_status",
            "description": (
                "Both sandbox boxes (codr, stagr): LAN and WAN switch state, the WAN allowlist, "
                "open LAN and WAN connections, and the proxy's recent connections and refusals."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "stagr",
        "capabilities": _caps(),
        "function": {
            "name": "set_sandbox_net",
            "description": (
                "Turn a sandbox box's LAN or WAN switch on or off. Without confirm, turning off "
                "with connections open (or on with the other switch already on) changes nothing "
                "and answers status 'confirm' with what would happen."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "box": {"type": "string", "enum": ["codr", "stagr"]},
                    "zone": {"type": "string", "enum": ["lan", "wan"]},
                    "state": {"type": "string", "enum": ["on", "off"]},
                    "confirm": {"type": "boolean", "description": "Go ahead despite the warning. Default false."},
                },
                "required": ["box", "zone", "state"],
            },
        },
    },
    {
        "type": "function",
        "is_write": False,
        "service_binding": "stagr",
        "capabilities": _caps(untrusted=True),
        "function": {
            "name": "codr_shell",
            "description": (
                "Run a bash command in codr's workspace on codr's offline sandbox (Debian 13, "
                "user agent with passwordless sudo, Python 3.13, git; no internet, no LAN). Use "
                "it between tasks: install what a task needs from files you copied in (e.g. pip "
                "install --no-index --find-links wheels ...), check the environment, debug a test "
                "that fails offline. Never run opencode here: start codr's work with queue_codr_task. "
                "Refused while codr is working, and codr starts nothing "
                "while it runs. Returns the exit code and the output (stdout and stderr "
                "together; the middle of very long output is cut)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash to run. May be several lines."},
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "Kill it after this long. Default 600, at most 3600.",
                    },
                },
                "required": ["command"],
            },
        },
    },
    *(_file_tools("stagr", "stagr, your setup VM", "/home/agent/work", "")
      + _file_tools("codr", "codr's workspace on its offline sandbox", "codr's workspace",
                    " Refused while codr is working, like codr_shell.")),
    {
        "type": "function",
        "is_write": False,
        "service_binding": "stagr",
        "capabilities": _caps(),
        "function": {
            "name": "copy_to_codr",
            "description": (
                "Copy a file or folder from stagr into codr's workspace. "
                "Any .git is left behind unless keep_git is true, so no upstream history reaches "
                "codr. Remove anything else that would give the answer away (a changelog entry, "
                "a test from the fix) before copying. Never overwrites: refused if dest exists, "
                "and while codr is working."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "File or folder on stagr, relative to /home/agent/work."},
                    "dest": {
                        "type": "string",
                        "description": "New path in codr's workspace, e.g. projects/click-cli or packages/click-cli.",
                    },
                    "keep_git": {"type": "boolean", "description": "Copy .git folders too. Default false."},
                },
                "required": ["source", "dest"],
            },
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "stagr",
        "capabilities": _caps(),
        "function": {
            "name": "copy_from_codr",
            "description": (
                "Copy a file or folder from codr's workspace to stagr, e.g. to review or test "
                "codr's work. Needs Adam's approval (unless he set it to allow). Any .git is left behind unless keep_git is "
                "true. Never overwrites: refused if dest exists on stagr."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "File or folder in codr's workspace, e.g. worktrees/CD-004 or a copy of codr's dpkg status."},
                    "dest": {"type": "string", "description": "New path on stagr, relative to /home/agent/work."},
                    "keep_git": {"type": "boolean", "description": "Copy .git folders too, e.g. to diff codr's commits. Default false."},
                },
                "required": ["source", "dest"],
            },
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "stagr",
        "capabilities": _caps(),
        "function": {
            "name": "copy_codr_to_dt21",
            "description": (
                "Copy the project of the ticket codr finished most recently into the dt21 folder "
                "as <project>-<ticket>, turning stagr's LAN on for it and off again if it was off. "
                "Refused while stagr's WAN is on, or if that folder exists."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "stagr",
        "capabilities": _caps(),
        "function": {
            "name": "queue_codr_task",
            "description": (
                "Queue a planned ticket for codr. Needs Adam's approval (unless he set it to allow): "
                "the prompt shows every field, so it is his approval of your plan. Prepare first: the project's repo in "
                "projects/<project>/ if it comes from outside, and every package installed and "
                "verified on codr's box. DERPR gives the ticket the next free ID (CD-NNN, named in "
                "the result) and starts it when codr is idle and its dependencies have passed, in "
                "a git worktree of projects/<project>/. spec, plan and packages are what codr "
                "reads; check_sh is the hidden pass/fail check, run in that worktree after codr "
                "says it is done. codr never sees it. When the ticket passes, or fails or is blocked "
                "for good, you are re-invoked in this conversation with its result: queue the next "
                "ticket then, not before."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "One line naming the work."},
                    "project": {
                        "type": "string",
                        "description": "codr's project: lowercase letters, digits and '-', e.g. click-cli. "
                                       "New or existing.",
                    },
                    "depends_on": {
                        "type": "array", "items": {"type": "string"},
                        "description": "IDs of queued tickets this one builds on, e.g. [\"CD-004\"]. It waits "
                                       "until they have passed.",
                    },
                    "spec": {"type": "string", "description": "What to build, in markdown."},
                    "plan": {"type": "string", "description": "The approach, the files likely touched, the risks."},
                    "packages": {
                        "type": "string",
                        "description": "Every package the work needs and that it is installed on codr's box; "
                                       "or none.",
                    },
                    "check_sh": {"type": "string", "description": "The bash check. Exit code 0 means pass."},
                    "max_attempts": {"type": "integer", "description": "Attempts before it counts as failed. Default 3."},
                    "max_seconds": {
                        "type": "integer",
                        "description": "Seconds an attempt may run before it is stopped as timed_out (ending the ticket). Usually leave it out: the default limit is generous and the stall and loop guards stop a hung attempt. Values below the agent's floor (4 h by default) are raised to it.",
                    },
                },
                "required": ["title", "project", "spec", "plan", "packages", "check_sh"],
            },
        },
    },
    {
        "type": "function",
        "is_write": True,
        "service_binding": "stagr",
        "capabilities": _caps(),
        "function": {
            "name": "retry_codr_ticket",
            "description": (
                "Reopen a codr ticket that failed for good, for one more attempt in the same ticket: "
                "same session, same worktree and branch, so codr carries on from its own commits "
                "instead of starting over as a new ticket would. Use it when the ticket timed out or "
                "was stuck with the work nearly done (look at its worktree first), or used up its "
                "attempts on a fault codr can fix; queue a new ticket instead when the spec or check "
                "itself must change. Needs Adam's approval (unless he set it to allow). To tell codr "
                "something for the retry, write it into memory/tickets/<ticket>.md on its box first. "
                "You are re-invoked here with the ticket's result when it ends again."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket": {"type": "string", "description": "The ticket ID, e.g. CD-070."},
                    "max_seconds": {
                        "type": "integer",
                        "description": "A new time limit for its attempts, in seconds, when the last one "
                                       "ran out of time. Leave out to keep the current limit.",
                    },
                },
                "required": ["ticket"],
            },
        },
    },
]
