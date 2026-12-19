# `services/paiton` — CT103's Paiton vLLM, the parts kept in the repo (DP-549)

[Paiton](https://github.com/Eliovp-BV/paiton-vllm-plugin) is vLLM with Eliovp's RDNA4 kernels and
drafter, shipped as a Docker image per model. It serves Qwen4-35B-A3B (4-bit W4A8) on the R9700 from
CT103 (`CT103_IP:5001`), beside Radiance in the same CT: one of the two runs at a time. The image
and the weight cache live outside the repo; this directory holds what derpr defines.

| File | On CT103 at | What it is |
|---|---|---|
| `paiton-model.service.in` | `/etc/systemd/system/paiton-<name>.service` | One unit per weight set / flag set. DP-421's single-engine `ExecCondition` (Radiance's line), then the image in the foreground with `--rm`, always `--offline`. Fill `@@NAME@@`, `@@IMAGE@@` (by digest), `@@CACHE@@` (a directory under `/srv/paiton`) and `@@ARGS@@`. |

**Storage.** The image is about 48 GB and the 4-bit weights about 42 GB, more than CT103's 30 GB
rootfs. Both live on the node's `/srv/models` disk through two CT103 bind mounts set by hand
(DP-548): `mp1: /srv/models/ct103-containerd → /var/lib/containerd` (Docker's image store) and
`mp2: /srv/models/paiton → /srv/paiton` (weight caches, owned 100000:100000). hypr's model list
reads the cache directory from the unit's `--mount …,dst=/models/cache` (`model_mount_dst` in
`services/pve/engines.json`).

**What the image allows.** The image refuses every vLLM option it has not measured, including
`--served-model-name`, so the model id is always `qwen4` and the API port inside is 8000 (published
as `:5001`). derpr and codr send `local`. The inference router renames a request to the id the box
serves (DP-549), so no alias is needed. Options the unit may pass: `--weights 3bit|4bit`,
`--prefix-cache`, `--exact-prefill`, `--max-model-len N`, `--max-num-seqs N`, `--thinking on|off`
(the image's README lists them all).

**Thinking is on by default (DP-551).** The image defaults to `--thinking off`, but derpr leaves
thinking to the server unless a persona sets `thinking_level` or a `chat_template` preset
(`thinking_controls` in `src/engine/providers/local.py`). The Qwen backends before Paiton thought by
default, so the unit passes `--thinking on` to keep that. A request can still turn it off with
`chat_template_kwargs.enable_thinking: false` (or `thinking_level: none` on a persona).

**Takes Hindsight jobs.** The router sends background jobs only to engines measured to cancel a
generation when the caller hangs up (`BACKGROUND_OWNERS`). Paiton (`owned_by: "vllm"`) frees its slot
within 0.5 s of a disconnect, direct and through the router (measured 2026-12-16), so it is in the set.

**Closed kernels.** The plugin's Python is readable but its kernels are 455 prebuilt `.so` files.
A static scan of the pinned image (DP-548) found no telemetry: vLLM's usage stats are off
(`VLLM_NO_USAGE_STATS=1`), the launcher forces Hugging Face offline, and no `.so` imports a
networking call. A runtime capture on CT103's veth during tool and reasoning requests (2026-12-16)
saw it send nothing but replies to its callers. Outbound traffic is blocked anyway, below.

## Firewall (DP-549)

CT103's `net0` has `firewall=1`. The rules cover all of CT103, so Radiance too. Both run offline.
`/etc/pve/firewall/103.fw`:

```
[OPTIONS]
enable: 1
policy_in: DROP
policy_out: DROP

[RULES]
IN ACCEPT -source CT100_IP -p tcp -dport 5001 -log nolog # CT100 inference router
IN ACCEPT -source GPU_NODE_IP -p tcp -dport 5001 -log nolog # node: derpr-models readiness poll
IN ACCEPT -source LAN_ROUTER_IP -p icmp -icmp-type echo-request -log nolog # router DHCP ping-check
|GROUP r9700-wan # TOGGLE wan
```

The group, in `cluster.fw`, is `110.fw`'s outbound set: DNS to the LAN router, RFC1918, link-local and
all IPv6 dropped, then 443 and 80 accepted. A leading `|` disables a line, the `agent-net` convention.
For a `docker pull` or `--download-only`, remove the `|`, wait for `pve-firewall` to apply it (about
10 s), and put it back afterwards. Nothing else in CT103 reaches the network: a direct request from
any other LAN host to `:5001` is dropped, so benchmarks go through the router.

## Install

```sh
# on the node. First fetch and checksum the weights once (needs the network):
pct exec 103 -- docker run --rm -v /srv/paiton/qwen4-35b:/models/cache $IMAGE --download-only --weights 4bit
# then the unit:
sed -e "s|@@NAME@@|qwen4-35b-4bit|g" -e "s|@@IMAGE@@|$IMAGE|g" -e "s|@@CACHE@@|qwen4-35b|g" \
    -e "s|@@ARGS@@|--weights 4bit --prefix-cache --thinking on|g" paiton-model.service.in \
  | pct exec 103 -- tee /etc/systemd/system/paiton-qwen4-35b-4bit.service >/dev/null
pct exec 103 -- systemctl daemon-reload
```

Then activate it from hypr (or the portal's Models panel), which stops Radiance and whatever runs
in the other CTs. `docker run --rm $IMAGE --dry-run <args>` prints the settings and the vLLM command
without a GPU. The server prints `Paiton Qwen4-35B-A3B: ready on port 8000` when it is ready
(`journalctl -u paiton-<name>`), about 3 minutes after start.
