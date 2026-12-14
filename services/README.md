# services/

Programs and configuration that run beside derpr on other hosts. Each folder has its own README
with install steps.

The READMEs use names such as `CT100_IP` and `DERPR_NODE_IP` in place of real LAN addresses. Put
your own in before running a command. Some files are installed as they are and still contain the
original deployment's private addresses: `egress/*.conf`, `sandbox-net/`,
`inference-router/r9700-lb.conf` and `archive/derpr-archive.exports`. Change those too before
using them elsewhere. `inference-router/inference_router.py` reads its addresses from
`ROUTER_BACKENDS` and `ROUTER_PUBLIC_HOST`.
