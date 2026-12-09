# `services/radiance` — CT103's Radiance, the parts kept in the repo (DP-533)

Radiance (`stilldeadcode/radiance`, a C++/HIP inference server shipped as a Docker image) serves
Qwen3.8-27B on the R9700 from CT103 (`10.0.0.78:5001`). It has been the R9700 default since
2026-12-04. The image, the `.rad` models (`/srv/models/rad` on the node, mounted read-only into
CT103) and the YAML configs live outside the repo; this directory holds what derpr defines.

| File | On CT103 at | What it is |
|---|---|---|
| `radiance-model.service.in` | `/etc/systemd/system/radiance-<name>.service` | One unit per model. It carries DP-421's single-engine `ExecCondition` (the same line as `services/pve/koboldcpp-model.service.in` and CT102's `strata.service`), then runs the image in the foreground with `--rm`. Fill `@@NAME@@`, `@@IMAGE@@` and `@@RAD@@` (the `.rad` file name). |
| `qwen38-27b-iq5r.yaml` | `/etc/radiance/qwen38-27b-iq5r.yaml` | The live config. Radiance 2.x takes only `--config FILE`. |

**Why a unit and not `docker run --restart unless-stopped`.** The container started with a restart
policy, and nothing stopped it from starting beside another engine: the DP-421 guard lives in units.
As a unit it gets the guard, `systemctl is-active` tells the truth, and hypr's model tools find it
by name (`radiance-<name>.service`, DP-534). The unit mounts only its own `.rad` file with
`--mount type=bind,src=…`. A missing file makes docker refuse to start instead of creating a
directory, and the tools read the model path from that argument. The YAML's `model:` must be the
mount's `dst`.

**Model ids.** Radiance routes on the request's `model` and returns 404 for an id it does not serve.
derpr's local provider and codr's opencode config both send `local`, so every config lists `local`
as an alias.

## Install a model

```sh
# on the node; NAME, IMAGE and RAD as in the table above
sed -e "s|@@NAME@@|$NAME|g" -e "s|@@IMAGE@@|$IMAGE|g" -e "s|@@RAD@@|$RAD|g" radiance-model.service.in \
  | pct exec 103 -- tee /etc/systemd/system/radiance-$NAME.service >/dev/null
pct push 103 $NAME.yaml /etc/radiance/$NAME.yaml
pct exec 103 -- systemctl daemon-reload
pct exec 103 -- systemctl enable --now radiance-$NAME.service   # only one radiance-* unit enabled
```

Check the YAML with `docker run --rm -v /etc/radiance:/etc/radiance:ro $IMAGE --config /etc/radiance/$NAME.yaml --check`.
It parses the file and does not load the model. Radiance prints a startup report (memory split, KV
pool, drafter, card power and link notes) in `docker logs radiance` / `journalctl -u radiance-$NAME`.

**Swap back to Strata:** `pct stop 103; pct start 102`. The last-used hook records whichever CT
started last, and `r9700-lastused.service` boots that one.
