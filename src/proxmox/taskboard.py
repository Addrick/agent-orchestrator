"""Start the pre-created Taskboard container on the portal host (DP-550)."""

from src.proxmox.ssh import SSHRunner, derpr_host_runner, run_node_command


async def start_taskboard(runner: SSHRunner | None = None) -> bool:
    # The second node key permits this exact argv. Docker start is idempotent
    # for a running container, including concurrent clicks from another tab.
    result = await run_node_command(
        runner or derpr_host_runner(),
        ["pct", "exec", "100", "--", "docker", "start", "derpr_taskboard"],
        exit_label="start Taskboard",
    )
    return str(result["status"]) == "ok"
