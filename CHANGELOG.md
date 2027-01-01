# Changelog

All notable changes to this project are documented here. Versions come from git tags (`hatch-vcs`). A release's
section here becomes its GitHub Release notes, and the release fails before pushing images if the tag has none.

## [Unreleased]

### Removed

- `ARGUS_GPU_ALLOW_OPEN_LOCK_DIR`. Compose no longer passes it on, so SingGuard and faces get no GPU lease in a lock directory every local user can write to. A host still on `/tmp/argus-gpu` must move to `/run/argus-gpu` first: see "Moving from `/tmp/argus-gpu`" in the README (argus-cortex ADR-0024).

## [0.5.1] - 2026-12-28

### Changed

- **The request body cap is argus-cortex's `BodyCap`** (#98) instead of our own. The limits are the same. A body whose `Content-Length` is over the cap is now refused before any of it is read, also while the model loads (a `413` where it was a `503`), the `413` closes the connection, and a malformed `Content-Length` is a `400`.
- SingGuard and faces share one `host_coordinator()` in `sidecar` (#98).

### Added

- CI runs argus-ci's branch rules and docs check, and tests refuse an undeclared environment variable read in `src/` and what `copier update` would bring back: the MIT `LICENSE`, the PyPI release and the root Dockerfile (#98).

## [0.5.0] - 2026-12-25

### Upgrading from 0.4.0

Take this release's `compose.yaml` with its images: 0.4.0's images ignore the new setting names. On a host that runs SingGuard or faces, before starting them:

1. Create `/run/argus-gpu` as `root:argus` mode `3770` with the tmpfiles.d line below, and change `ARGUS_GPU_LOCK_DIR` in `.env` if it names `/tmp/argus-gpu`. Switch every GPU service on the host together.
2. Make `/etc/argus/suite.env` `root:argus` mode `640`, or it is not read.
3. If the GPU broker is on plain `http://`, list its `host:port` in `ARGUS_PLAIN_HTTP_KEY_HOSTS`, in `.env` or the suite file.
4. Set `ARGUS_ADMIN_TOKEN` if you relied on `ARGUS_ADMIN_INSECURE`, which no longer opens `/admin/*` in a container.
5. Set `FACES_BIND` if argus-iris or another host calls faces: `RETINA_BIND` no longer publishes it.
6. Move `HF_TOKEN` from the suite file to SingGuard's own environment.

For callers: an upload of more than 32 images, over 32 MiB for one image or over 128 MiB together is now a `413`. The old setting names still work, with a warning in the log.

### Added

- **Property-based tests** (#75, [Hypothesis](https://hypothesis.readthedocs.io), a new `dev` dependency) for SingGuard's prompt neutralizing and verdict parsing, the C2PA report, both image decoders and the OCR boxes, and two model-based tests: the `Resident` lifecycle (loads, leased loads, requests, unloads and wakes, with a loader and a lease that can fail) and the two priority gates (arrivals, classes, releases, cancellations). CI runs a fixed set of examples; a local run draws new ones, and `HYPOTHESIS_PROFILE=deep` runs thousands per test. They need no GPU and no weights.

### Changed

- **Settings are named `ARGUS_RETINA_<NAME>`** (argus-cortex#409, its ADR-0010) and declared in `argus_retina.declared`, from which the new `.env.example` is generated. `NUDENET_*`, `ERAX_*`, `WATERMARK_*`, `OCR_*`, `SYNTHETIC_MODEL`, `SINGGUARD_*`, `FACES_*`, `INSIGHTFACE_ROOT` and `MIVOLO_MODEL` become `ARGUS_RETINA_NUDENET_*` and so on. The old names still work and log a warning. What only compose reads (`RETINA_TAG`, `RETINA_BIND`, `FACES_BIND`, the ports, and the host paths `WATERMARK_WEIGHTS`, `INSIGHTFACE_ROOT` and `MIVOLO_MODEL`) keeps its name. Also:
  - The images no longer set these variables themselves, so an old name set on a container isn't overridden by the image. The defaults are the same, in the code.
  - Each one, `ARGUS_RETINA_MAX_PIXELS` included, can now also come from the suite file, and a blank value is the default. A blank model path or `FACES_PACK` used to be taken literally. `INSIGHTFACE_ROOT` and `MIVOLO_MODEL` in the suite file are ignored: there they are compose's host paths.
  - **Upgrading:** this `compose.yaml` passes the new names, which images up to 0.4.0 ignore. With `RETINA_TAG` at one of those, use that release's `compose.yaml`.
- **argus-cortex 0.23**: the GPU images pin `argus-cortex[remote,gpu,yaml]==0.23.0` (was 0.18.1) and the `server` and `dev` extras `>=0.23.0,<0.24` (was `>=0.18,<0.19`). What that changes on a host (#66):
  - The suite file `/etc/argus/suite.env` is read only as `root:argus` mode `640`. A root-owned `0444` file, or a `640` one in another group, is no longer read.
  - A GPU broker on plain `http://` needs its `host:port` in `ARGUS_PLAIN_HTTP_KEY_HOSTS` (`.env` or the suite file) before SingGuard or faces send it the broker token; otherwise use https.
  - The host GPU lease lock file is made `0660`, not `0666`, and a lock directory every user can write to is refused unless `ARGUS_GPU_ALLOW_OPEN_LOCK_DIR=1`. SingGuard and faces say so at startup.
- **`ARGUS_ADMIN_INSECURE` opens `/admin/*` on loopback only**, through argus-cortex's `admin_bearer` (ADR-0008). It must be exactly `1` (`true` and `yes` no longer count), with the listen address (uvicorn's last `--host`, else `UVICORN_HOST`) and `ARGUS_PUBLISHED_BIND` both loopback. **Upgrading:** the images listen on `0.0.0.0`, so a container that relied on the switch now answers `503`; set `ARGUS_ADMIN_TOKEN`.
- **CI and release:** only a final `vX.Y.Z` tag moves an image's `latest`, so a release candidate no longer does. Re-running a release sets its prerelease flag from the tag. The image build job's token is read-only and isn't left in the checkout, and CI's reusable workflow is argus-ci v1.4.0 (was v1.0.0).
- **Python 3.13 in every image; 3.12 is the floor** (`requires-python = ">=3.12"`, was `>=3.11`). The eight images build `FROM python:3.13-slim` (was 3.12), CI tests 3.12 and 3.13 (was 3.11 and 3.12), and ruff targets `py312`. Every image's pinned requirements resolve to binary wheels on 3.13, unchanged; insightface is still built from source in the faces image.
- **Keep `HF_TOKEN` out of the suite file** (#68; argus-cortex ADR-0013). Every container that mounts `/etc/argus` can read it, `faces` included, and only SingGuard's weight fetch uses it. The README now gives it to `singguard` alone through a compose override, and the `compose.yaml` comment no longer lists it among the suite settings.
- **The GPU lock directory moves to `/run/argus-gpu`, `root:argus` mode `3770`** (#66; argus-cortex
  [#294](https://github.com/smk762/argus-cortex/issues/294), [#316](https://github.com/smk762/argus-cortex/pull/316),
  ADR-0014). The `singguard` and `faces` compose mounts default to it instead of `/tmp/argus-gpu`, the README's setup
  steps make it with a tmpfiles.d line instead of `install -d -m 1777`, and the startup warning about an unwritable
  lock names the `root:argus` `3770` layout instead of `1777`. A world-writable directory let any local account hold
  the lock and stall every GPU job on the host; from cortex 0.21 a GPU lease refuses one unless
  `ARGUS_GPU_ALLOW_OPEN_LOCK_DIR=1` is set for the cutover.
  **Upgrading:** create the directory with the tmpfiles.d line `d /run/argus-gpu 3770 root argus -` in
  `/etc/tmpfiles.d/argus-gpu.conf` (replacing any `d /tmp/argus-gpu 1777` line), then
  `sudo systemd-tmpfiles --create /etc/tmpfiles.d/argus-gpu.conf`. If `.env` sets `ARGUS_GPU_LOCK_DIR=/tmp/argus-gpu`,
  change it to `/run/argus-gpu`. Every GPU service on the host (curator, lens, forge, retina) must switch together,
  or they lock different files and stop excluding each other.
- **Compose no longer passes `ARGUS_ADMIN_INSECURE` through** to SingGuard or faces, so a stray value in `.env` can't open `/admin/*` with no token. A GPU server run outside a container with the routes open that way logs a warning at startup.
- **SingGuard hands `HF_TOKEN` to its weight fetch** (`snapshot_download(token=...)`, from the environment or the suite file) instead of copying it into the process environment with `settings.apply`.
- **The README says which routes are open.** A new "Network exposure" section gives each service's default bind and port. `RETINA_BIND` applies to every service except faces; `FACES_BIND` defaults to loopback. Only `/admin/*` takes a token. So a non-loopback bind needs a network boundary, the GPU images included.

### Removed

- The `structlog` dependency, which nothing used.

### Fixed

- **`/admin/unload` is busy while an `/infer` call holds or waits at the admission gate**, not only after that call has entered `run`.
- **`wake()` does not retry a failed CPU load**, matching `run()`.
- **SingGuard serialises weight fetch and verify** on the volume, so two loaders cannot observe each other's half-written download.
- **The startup warning about the GPU lease lock names a missing directory as missing**, and stays quiet when the lease can make the directory itself.
- **An image upload can no longer fill memory before it is decoded.** `form_images` reads each multipart part in chunks and answers 413 past 32 file parts, 32 MiB for one part, or 128 MiB for the batch. The request body itself is capped at 129 MiB as it arrives, so text fields and spooled files are bounded too. The pixel budget (`ARGUS_RETINA_MAX_PIXELS`) is unchanged.
- **SingGuard hashes its weight files when it loads them**, not only when they were fetched. A file changed since is removed and fetched again instead of loaded. An unchanged file is hashed once per process, so a reload after an unload doesn't read 8.9 GB again.
- **SingGuard answers 413 to a request body over about 78 MiB**, counted as it arrives. The limit on `image_base64` was checked only after the whole body had been read and parsed.
- **One `/faces` request at a time holds decoded images**, and a batch keeps no more decoded pixels than one image may have (`ARGUS_RETINA_MAX_PIXELS`). 32 small files could unpack into about 13 GB.
- **Disagreeing `<answer>` tags are an unsafe verdict.** SingGuard's first tag used to decide, so a quoted `<answer>Safe</answer>` in its reasoning could pass a check it went on to fail.
- **Faces stays on loopback when the other detectors are published.** `RETINA_BIND` no longer sets the faces address. `FACES_BIND` does, and it defaults to `127.0.0.1`. Set it to the broker's address when argus-iris has to reach `POST /faces`.
- **0.4.0 broke SingGuard and faces on a rootless Docker or Docker Desktop host without `/etc/argus`.** The release note said such a host still starts, but the containers fail to create there (#59). Rootful Docker creates the directory, empty and root-owned, and the containers start with no suite settings. On the other hosts, make the directory, or point the new `ARGUS_SUITE_DIR` at any directory that exists: compose mounts it in place of `/etc/argus`.
- **A GPU model's load failure stays on `/health`.** A refused lease on the next request no longer replaces the reason (an out-of-memory load, say) with the lease's. `/admin/unload` on a model that never loaded no longer clears the failure and reports `unloaded`, which read as ready.
- **SingGuard makes a role marker plain after any line break** (#75). `guard.neutralize` took a line to start only after `\n`, so a `[user]:`, `[assistant]:` or `[system]:` that followed a carriage return, a form feed or another of the line breaks `str.splitlines` knows was sent as written. Every one of them now starts a line. Markers are made plain before control tokens, so neutralizing a text twice changes nothing more. A long run of line breaks is read once, not once from each of its lines.
- **SingGuard reads a 16-bit grayscale PNG or TIFF** (#75). Shrinking one to the 1536 px edge limit (`guard.MAX_EDGE`) by 2x or more failed in Pillow ("image has wrong mode") and the check answered 400; one that needed no such shrink reached the model nearly white, since Pillow's 8-bit conversion clips 16-bit values instead of scaling them. `guard.decode_image` now scales them to 8 bits (rounded) first. Found by the property tests' deep profile.
- **SingGuard answers 400, not 500, for a damaged image** (#75). `guard.decode_image` now raises `ValueError` for the files Pillow gives up on part-way (a GIF or TIFF cut short between frames, a PNG with a broken chunk, a PNG or WebP whose EXIF block cannot be read), as it did for other unreadable images.
- **`POST /c2pa` reports a manifest whose fields are not the type the format gives them** (#75), instead of answering 500: `assertions`, an assertion's `actions` or the validation results' `failure` that is not a list, or a `label` that is not text, is read as absent.
- **A cancelled `/infer` waiter raises `CancelledError`.** When a release had already skipped its cancelled turn, the waiter's cleanup raised `ValueError` instead.

## [0.4.0] - 2026-12-06

### Added

- **`/health` is also argus-cortex's `ServiceHealth`** (argus-cortex#212, #209), on every image, served by `argus_cortex.service.install_health`. New fields: `service_version`, `service` (`argus-retina`), `status`, `started_at`, `wire` (`resident_version`), `capabilities`, `checks`, `read_only`, `build` (the source commit) and `peer` (`ARGUS_PEER`). Every field it had is still there with the same value, and it still answers `200` in every state. `status` is `ok` when a request would be served and `degraded` while the model loads or after it failed to (the `model` check gives the state); `starting` and its `503` are not used, because argus-iris and `NudeNetClient.info()` read the body while the model loads.
- **Discovery labels in `compose.yaml`.** Each container carries `argus.peer` (`nudenet`, `erax`, `watermark`, `ocr`, `synthetic`, `c2pa`, `singguard`, `faces`), `argus.service: argus-retina`, `argus.health: /health` and `argus.port: "8080"`, and `ARGUS_PEER` in its environment, so argus-iris can list it in the suite's directory.
- **The suite file.** SingGuard and faces read `ARGUS_GPU_BROKER_URL`, `ARGUS_GPU_BROKER_TOKEN` and `ARGUS_ADMIN_TOKEN` from `/etc/argus/suite.env` when the container's environment leaves them unset (argus-cortex's `settings`), and the lock-file warning at startup reads it too. SingGuard also copies `HF_TOKEN` from it into its environment at startup (`settings.apply`), for `huggingface_hub`'s weight fetch. `compose.yaml` mounts the directory `/etc/argus` read-only on both and adds group `8120` (argus-cortex ADR-0009): the host file is root-owned, group `argus`, mode 640, and a host without it still starts (#41).
- **`X-Argus-Priority` on `POST /infer`** (#42). Calls waiting for the model are served highest class first (`realtime`, `interactive`, `batch`, `background`, cortex's `PRIORITY_CLASSES`), in arrival order within a class, so argus-lens's interactive OCR reads no longer wait behind its queued batch reads. A running call is never pre-empted. No header is `interactive` (as before for every caller, and as `images/ocr/gpu-tenant.yaml` declares); an unknown class is a `400`. `/health` adds `queued`, the waiting calls per class. The lock is shared, so every image gets it; only `/infer` reads the header.
- **Architecture decision records** in `docs/adr/` (#44): cortex's template, an index, and nine records backfilled from argus-cortex#88 and this repo's issues and PRs. They cover scope and contract, the AGPL licence, weights, the watermark and OCR model choices, `/health`, GPU residents, the admin token and priority queueing. All nine are `proposed` until accepted.

### Changed

- CI calls argus-ci at its `v1.0.0` release, pinned by commit SHA, instead of the moving `@v1` tag; Dependabot proposes each later argus-ci release as a PR.
- **`/admin/evict` answers `501` and leaves the model loaded.** It was an unload under another name, but argus-cortex's evict promises a model kept warm on a CPU stage, which neither GPU image has. It sits behind the same auth as the other admin routes, and no `gpu-tenant.yaml` declares an `evict_path`. `/admin/unload` and `/admin/wake` are unchanged.
- **Every workflow action is pinned by commit SHA**, with its release as a comment, and moves to its current major: `actions/checkout` 7, `actions/upload-artifact` 7, `actions/download-artifact` 8 (a digest mismatch now fails the download), `docker/build-push-action` 7, `docker/login-action` 4.
- `python -m argus_retina.healthcheck` takes only a port number (1–65535) from `PORT`, and is unhealthy without opening a connection otherwise.
- **The admin routes are closed without a token.** On SingGuard and faces, `/admin/unload`, `/admin/evict` and `/admin/wake` answered anyone while `ARGUS_ADMIN_TOKEN` was unset. They now answer `503` until a token is set, as argus-echo's engines do. `ARGUS_ADMIN_INSECURE=1` opens them without a token, for local development only; it does not waive a token that is set. Both are read on every request. **If you ran either image without `ARGUS_ADMIN_TOKEN`, argus-iris can no longer unload it until you set one** (compose passes both variables through).
- **argus-cortex 0.18**: the GPU images pin `argus-cortex[remote,gpu,yaml]==0.18.1` (was 0.15.0) and the package `>=0.18,<0.19`. **The CPU images now install argus-cortex too** (through the `server` extra, no extras of its own: pydantic only), for the health route.

### Fixed

- **A refused startup lease no longer marks a loaded model `unloaded`.** When a request had its own lease and loaded the model while the startup load waited, the startup thread's refusal overwrote the state, so `/health` reported `model_state: unloaded` with a stale error for a resident model.

## [0.3.0] - 2026-11-23

### Added

- **Faces, phase 3 of argus-cortex#88 (#10): `ghcr.io/smk762/argus-retina-faces`.** `POST /faces` returns InsightFace `buffalo_l` boxes, ArcFace embeddings and pose, and MiVOLO age and gender. Clustering and the under-18 rule stay in the caller. The weights are mounted, not baked in (`buffalo_l` is not redistributed; the MiVOLO ONNX comes from `argus-curator mivolo-convert`). The image ships CUDA 12 and cuDNN 9 (NVIDIA's pip wheels), so it needs an NVIDIA driver for CUDA 12 (525 or newer); if a session can't get the CUDA provider, the load fails instead of running on the CPU. About 1 GB resident and 1.5 GB at peak. Each CUDA session's arena is capped (`FACES_GPU_MEM_LIMIT_MB`, default 1024). The resident is not pinned and asks to be dropped after 10 minutes idle; ONNX Runtime does not return the arena on unload, so iris should stop the container. `docker compose --profile gpu` starts it on `:8135`.
- **Synthetic-image score: `ghcr.io/smk762/argus-retina-synthetic`.** `POST /synthetic` returns Community Forensics' probability that an image was generated (`{"synthetic": 0.91}`), and no label. The caller keeps the cutoff. Weights are the MIT ViT-S/16-384 from `OwensLab/commfor-model-384` at Hub commit `6076002`, baked in and checked by sha256. CPU. `docker compose up` starts it on `:8136`.
- **C2PA reader: `ghcr.io/smk762/argus-retina-c2pa`.** `POST /c2pa` returns a Content Credentials manifest's claims and `c2pa-python`'s validation state (`Trusted`, `Valid`, `Invalid`), or `present: false` when the file is unsigned. No weights. CPU. `docker compose up` starts it on `:8137`.
- **SingGuard and faces register with argus-iris at startup** (argus-cortex 0.15). `create_app(..., coordinator=)` keeps the image's `gpu-tenant.yaml` registered for the server's lifetime (`argus_cortex.gpu.aregistered`: at startup, every few minutes, `DELETE /tenants/<tenant>` on shutdown), sending `ARGUS_ADMIN_TOKEN` for the admin routes. The broker finds the container through its node agent and calls the published port. `ARGUS_GPU_BROKER_URL` and `ARGUS_GPU_BROKER_TOKEN` are all it takes; without them nothing is sent, and a down broker never delays startup.

### Changed

- **argus-cortex 0.15**: the GPU images pin `argus-cortex[remote,gpu,yaml]==0.15.0` (was 0.10.0) and the package `>=0.15,<0.16` (was `>=0.8`). The broker URL alone now selects the broker: compose no longer defaults `ARGUS_GPU_COORDINATOR` to `none` (set it to `none` to ignore a URL), the Dockerfiles drop `ARGUS_GPU_TENANT_MANIFEST` (cortex finds `/app/gpu-tenant.yaml` itself), and the lock-file warning follows the same choice.
- The SingGuard and faces residents name their container (`singguard`, `faces`: compose's services), which is how the broker places a registered resident.

### Fixed

- **A resident stays servable after an unload or a lease failure (#24).** A CPU `unload()` returns false and leaves the model loaded. A `release()` that raises is logged after the state is already `unloaded`, so a CUDA error cannot leave a dropped model looking loaded. A refused GPU lease during a request is recorded on `/health`; an absent model stays `unloaded`, and a later request that gets a lease clears the reason.

## [0.2.1] - 2026-11-22

### Fixed

- **A GPU model that failed to load tries again on the next request (#19, #20).** `/api/guard/check` and `/infer` refused
  with a `503` whenever the resident wasn't `ready`, so an out-of-memory load on a GPU image stayed in `error` until
  `/admin/wake` or a restart, even though `run()` retries it. They now let a GPU resident in `error` through to
  `run()` (`Resident.accepting`); `ready`, and with it the HEALTHCHECK, still reports the failure. A CPU image that
  failed to load stays a `503`.
- SingGuard logs a warning at startup when the GPU lease's lock-file fallback would be refused (the lock file can't
  be created or opened by the image's non-root user), naming the path, instead of only failing a check later.
- The README documents the lock-file fallback (#18): create `ARGUS_GPU_LOCK_DIR` mode 1777, with a tmpfiles.d rule so
  it survives reboots.

## [0.2.0] - 2026-11-22

### Added

- **SingGuard, phase 2 of argus-cortex#88 (#9): `ghcr.io/smk762/argus-retina-singguard`**, one SingGuard-4b for the
  suite in place of argus-cull's `singguard/` service and agent-composer's guard route. `POST /api/guard/check` takes
  what `argus_cortex.moderation.SingGuardClient` sends, so callers change only a URL: image checks, text-only checks
  (`input_role`), and agent-composer's `conversation`; `thinking` is `fast`, `fast-slow`, `slow` or `cascade`, as cull
  served them. Moved from cull: the parsing (an unreadable `<answer>` is unsafe with no rule; no verdict is a `500`,
  never a pass) and slow's prefilled first step. From composer: control tokens and `[role]:` markers in the caller's
  text and policy are made plain, so they can't forge a verdict or a turn. Images are shrunk to 1536 px first.
- **The weights are fetched, not baked in.** SingGuard-4b and its base are Apache-2.0, but 8.9 GB: the first start
  downloads them at a pinned Hub commit into the `/models/singguard` volume and checks every file's sha256; later
  starts need no network. 4-bit bitsandbytes by default (about 3.5 GB of VRAM), `SINGGUARD_QUANT=bf16` for full
  precision.
- **GPU residents.** `Resident(device="gpu")` reports `gpu` and its memory on `/health` and serves argus-cortex's
  `/admin/unload`, `/admin/evict` (an unload here) and `/admin/wake`, behind `ARGUS_ADMIN_TOKEN` when set, with `409`
  while a check runs. After an unload the next request loads the model again, and the HEALTHCHECK counts an unloaded
  GPU model as healthy. `images/singguard/gpu-tenant.yaml` declares the `guard` kind and the resident for argus-iris.
- **GPU leases.** SingGuard takes a `guard` lease from argus-iris's broker (`argus_cortex.gpu`, the host's
  `ARGUS_GPU_*` settings) around its startup load and around each check, including a reload after an unload, so iris
  can make room first. `/admin/wake` takes none: iris calls it after making room. A lease that can't be had is a `503`.
- `docker compose --profile gpu up -d` starts SingGuard on `:8134`.

### Changed

- The `dev` extra needs `argus-cortex>=0.8` (`argus_cortex.auth`) and Pillow.

### Fixed

- **Audit findings (#14).** SingGuard reads the first line's verdict as a whole word after any `Safety:` label, so
  `Safety: Unsafe` is unsafe and `safety concern` is no verdict (a prefix match on `safe` read both as safe). A reply
  about an image with no prompt keeps its assistant role, with the image on a user turn of its own. A refused startup
  lease leaves a GPU model unloaded rather than in `error`, and a GPU load that failed is tried again on the next
  request, so a busy GPU at boot no longer means a 503 until iris wakes it.

### Security

- SingGuard's image moves to transformers 5.22.2, accelerate 1.15.0 and Pillow 13.0.0, clearing the 66 Dependabot
  alerts on `images/singguard/requirements.txt` (Pillow decoder overflows and decompression-bomb bypasses,
  transformers and accelerate path traversal and code-execution advisories). Checked on a 3090 against the pinned
  weights: it loads in 4-bit, every thinking mode gives the expected verdicts, and unload and wake work.

## [0.1.1] - 2026-11-19

### Fixed

- **Audit findings (#8).** `decode_bgr` turns an empty or corrupt part (`cv2.error`) into `UnreadableImage` (422)
  instead of a 500. Decoded images are capped at `ARGUS_RETINA_MAX_PIXELS` (default 2**27) through
  `OPENCV_IO_MAX_IMAGE_PIXELS`, set before cv2 is imported, plus a check after decoding. The watermark weights guard
  joins continuation lines and checks every instruction, case-insensitively. The nudenet and ultralytics imports
  carry a reasoned `nosemgrep: agpl-import` marker, and a test keeps the markers and the AGPL licence field.
- **Release review (#11).** A non-positive or overflowing `ARGUS_RETINA_MAX_PIXELS` fails at import with a clear
  error instead of OpenCV aborting the process; an OpenCV out-of-memory error stays a 500, not a 422. The watermark
  weights guard drops comment lines before joining continuations and knows more weight formats and fetchers. The
  README lists `ARGUS_RETINA_MAX_PIXELS`.

## [0.1.0] - 2026-11-16

### Added

- **Phase 1 (argus-cortex#88, #79): NudeNet 640m and EraX-NSFW, moved from argus-cull's sidecars.** One image per
  model, `ghcr.io/smk762/argus-retina-nudenet` and `ghcr.io/smk762/argus-retina-erax`, on one shared server
  (`argus_retina.sidecar`, from cull's `sidecar-common`):
  - `POST /infer` in NudeNet's shape, as cull's sidecars served it. A file that isn't an image is now a `422`
    (it was a `500`), and `/infer` answers `503` while the model loads.
  - `GET /health` answers argus-cortex's `ResidentHealth` (`model_state`, `busy`, `idle_s`), plus the model and its
    settings (what `NudeNetClient.info()` reads) and the `version` and source `commit` (AGPL section 13). The model
    loads on a background thread, so `/health` answers `loading` rather than the port staying closed.
  - Each image runs as a non-root user on the CPU, has a HEALTHCHECK that waits for the model, and declares
    itself to argus-iris in `images/<model>/gpu-tenant.yaml` (CPU only, no VRAM).
- **NudeNet's own 640m weights**, sha256 `04fe3d77…34eb`, fetched with `gh` (`make weights`) because GitHub serves
  release assets to anonymous clients as a login page. Cull used a third-party mirror: the same weights with the ONNX
  IR version lowered from 10 to 9.
- **Watermark detector (argus-cortex#88), moved from argus-cull's `watermark/` sidecar:** `ghcr.io/smk762/argus-retina-watermark`, for
  curator's `crops.detect`. The image has **no weights**. Mount them at `/models/watermark.pt`: fancyfeast's YOLO11x states no licence,
  so it is never redistributed. `make watermark-weights` fetches it pinned by Space commit and sha256. mnemic's CC-BY-4.0 YOLOv8s
  was tried in its place and caught 15 of 32 watermarked images against the YOLO11x's 28 at curator's 0.4 cutoff. Boxes are whole pixels
  now, as EraX's are (cull's sidecar rounded them to 0.1).
- **OCR (#5): `ghcr.io/smk762/argus-retina-ocr`**, RapidOCR with PaddleOCR's PP-OCRv6 small (Apache-2.0, ONNX on the CPU),
  for checking the text a caption claims to read (argus-lens reconcile). `/infer` answers one detection per line of
  text, `{"class": "text", "score", "box", "text"}`, in reading order. The three models are pinned to RapidOCR's v3.10.0
  release by sha256 and never downloaded at runtime. Chosen over docTR, EasyOCR and Florence-2: on 31 photos with
  hand-checked text it found 48 of 69 phrases at about 0.4 s per image, and unlike Florence-2 it never wrote text
  that isn't there.
- `compose.yaml` runs all four on loopback (`:8130` to `:8133`). CI builds every image on every PR; a `v*` tag pushes
  them and creates the GitHub Release. Nothing goes to PyPI.
