---
status: proposed
date: 2026-11-23
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [health, contract, iris]
---

# 0006. `/health` answers 200 in every state; a model that isn't ready is a failed check

## Context and problem

argus-cortex 0.16 brought a shared `/health` body, `ServiceHealth`, served by `argus_cortex.service.install_health`
(#34; argus-cortex#209, #212). `install_health` can take `readiness=`, which answers `503` until the service is ready.
Retina's images load their models in the background, so with `readiness=` every image would answer `503` while it loads
(#34).

## Decision drivers

- argus-iris's resident adapter calls `raise_for_status` on `/health`, and `NudeNetClient.info()` reads the body even
  while the model loads. A `503` would break both (#34).
- The body has to stay `ResidentHealth` with every field it already had, and add `ServiceHealth`'s fields (#34).

## Considered options

1. **Always 200. A model that is loading or failed to load is the failed `model` check, so `status` is `degraded`.**
   Chosen (#34).
2. **Pass `readiness=` and answer `503` until the model loads.** Rejected for the two readers above (#34).

## Decision

`sidecar.create_app` calls `install_health(app, service="argus-retina", ...)` on all eight images without `readiness=`.
The `model` check only reads state and is not cached, and passes exactly when the resident is `ready` (#13, #34):

| `model_state` | `model` check | `status` |
|---|---|---|
| `loading` (the background load, or a reload) | failed | `degraded` |
| `cpu` / `gpu` (loaded) | ok | `ok` |
| `unloaded`, on a GPU image (the next request reloads it) | ok | `ok` |
| `error` (the load failed) | failed | `degraded` |

The body is 200 in every row. The Docker `HEALTHCHECK` (`python -m argus_retina.healthcheck`)
reads the body, not the status code (`CLAUDE.md` "Layout").

## Consequences

- Good: iris and `NudeNetClient.info()` can read a loading image's model, state and commit (#34).
- Bad: a load balancer or probe that only looks at the status code sees a loading image as up. Readiness lives in the
  body (`status`, `model_state`).
- `INVARIANTS.md` checks it with a test that `/health` answers 200 and says `degraded` while loading.

## When to revisit

If argus-iris and `NudeNetClient.info()` stop failing on a non-2xx `/health`, `readiness=` could come back. Not
otherwise recorded.

## Sources

- #34 (2026-11-23), "Adopt argus-cortex 0.16: suite settings, peer URLs, service health".
- #13, unloaded GPU models count as healthy.
- argus-cortex#209, #212; `INVARIANTS.md`, the `/health` rows.
