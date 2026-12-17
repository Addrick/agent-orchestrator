# Taskboard on CT100 (DP-550)

The portal embeds the standalone [Taskboard](https://github.com/Addrick/taskboard)
under `/tickets/`. Its Docker image, configuration and ticket repositories live
outside the chatbot. Only Caddy publishes a port. The Start button can start one
existing container. It cannot build an image or create containers.

## One-time installation

Roll back if the portal stops responding, Taskboard fails its health check after
a minute, or the health response reports unauthenticated writes.

1. Copy `compose.yaml` into `/opt/configs/taskboard/` on CT100. Run the following
   commands there. Use a clean checkout for the build context. The app's
   `config.ct100.example.toml` selects DP and its three code repositories.

   ```sh
   git clone https://github.com/Addrick/taskboard.git source
   docker network inspect derpr_default --format '{{.Name}}'
   ```

2. In that directory's private `.env`, set `TASKBOARD_OPERATOR_TOKEN` for Taskboard
   edits and `GH_TOKEN` with read access to the code repositories and push access
   to the notes repository. Keep both out of the build context. Do not reuse the
   chatbot's environment file. The service uses GitHub CLI as Git's credential helper.

3. Prepare dedicated checkouts in the persistent `repos/` directory. The notes
   checkout advances on start and Taskboard checks it again before edits. The
   first deployment uses `create` so the board waits for an operator.

   ```sh
   docker compose build
   docker compose run --rm --no-deps --entrypoint /bin/sh taskboard -ec '
     cd /repos
     for repo in derpr-private-notes agent-orchestrator koboldcpp kcpp-ops; do
       test -d "$repo/.git" || git clone "https://github.com/Addrick/$repo.git"
     done
     git -C derpr-private-notes config core.hooksPath infrastructure/githooks
   '
   docker compose create
   ```

4. Back up and replace only `/usr/local/bin/derpr-net-wrapper` on Proxmox host
   `derpr` with the [updated wrapper](../sandbox-net/derpr-net-wrapper) (mode 0755).
   This uses the same `PVE_TOOLS_ENABLED`, `PVE_NET_SSH_HOST` and `PVE_NET_SSH_KEY`
   as LOGS. The new permission covers `pct exec 100 -- docker start derpr_taskboard`
   alone. Keep the existing log reader and LAN switch in place.
5. Back up CT100's `/opt/configs/derpr/Caddyfile.live`. Inside the existing
   portal site keep its addresses and TLS settings, replacing the single
   `reverse_proxy` with the two handlers from the [Caddyfile](../../Caddyfile).

   ```caddy
   handle_path /tickets/* {
       reverse_proxy taskboard:8780
   }
   handle {
       reverse_proxy host.docker.internal:5004
   }
   ```

   Update the bind-mounted file in place. Validate and reload the mounted config.

   ```sh
   docker exec derpr_caddy caddy validate --config /etc/caddy/Caddyfile
   docker exec derpr_caddy caddy reload --config /etc/caddy/Caddyfile
   ```

## Verify and roll back

On the HTTPS portal open **TASKS**. With the container stopped, Caddy returns
502 on `/tickets/api/health`. Click **Start Taskboard**, confirm the board shows
DP tickets and check that health now returns `status: ok` and
`auth_required_for_writes: true`. Confirm **CHAT** still opens normally.
`docker compose ps -a` in the Taskboard directory shows the container state.

To roll back, restore the previous Caddy handlers and reload, restore the old
wrapper and run `docker compose stop taskboard` from the Taskboard directory.
Keep `repos/` and `.env`. The normal chatbot deployment only updates the chatbot.
