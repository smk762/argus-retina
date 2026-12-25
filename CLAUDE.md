# CLAUDE.md — argus-retina

This file holds only what no check catches. Rules a check enforces are in [INVARIANTS.md](INVARIANTS.md): a failing
test there names its row. How a module works is in its docstring (`sidecar` holds the HTTP contract). Human-facing
usage is in [README.md](README.md).

## What this is

The suite's **shared detector servers**: small, stateless model servers that take an image (or text) and return scores or detections. Each model is its own container image; all of them speak one HTTP contract. A retina senses and does not decide: thresholds, verdicts and selection stay in the calling stages.

Designed in [argus-cortex#88](https://github.com/smk762/argus-cortex/issues/88); its first job is [argus-cortex#79](https://github.com/smk762/argus-cortex/issues/79), one shared NudeNet 640m in place of the six copies across the suite.

**Status: phase 1 released (v0.1.0) and its callers migrated (#1); phase 2, SingGuard, built (#9); phase 3, faces, started (#10).** NudeNet 640m, EraX and watermark have moved here, OCR is new (#5), and SingGuard and faces are the GPU images. A Community Forensics score (`synthetic`) and a C2PA reader (`c2pa`) are CPU images too. The watermark, SingGuard and faces images ship without weights (see the table below); C2PA has none.

## Layout

```
src/argus_retina/  sidecar      # the contract: Resident (background load, one inference at a time, /health; on a GPU, /admin/*), create_app
                   nudenet erax watermark ocr synthetic c2pa singguard faces  # one module per model (yolo: the shared Ultralytics box conversion): load() imports the detector library lazily, so tests run without it
                   guard        # SingGuard's request shaping, prompt-injection guards and generation parsing, without torch
                   declared     # every setting the servers read, with old names as aliases; .env.example is generated from it
                   healthcheck  # `python -m argus_retina.healthcheck`: the images' HEALTHCHECK (healthy once loaded)
images/<model>/    Dockerfile requirements.txt gpu-tenant.yaml   # build from the repo root; weights/ is fetched, gitignored
                   # (images/watermark/weights/ is a runtime mount, dockerignored too: never in a build)
```

- Images get `VERSION` and `COMMIT` as build args (`.git` is not in the context); `COMMIT` becomes `/health`'s `commit`.

## Argus suite
<!-- argus-suite: keep this block; argus-ci checks for it -->
This repo is part of the Argus suite. The suite map below lists every sibling and what it owns; check it before
building something a sibling may already do. **On every release, update this repo's row and capabilities in
argus-cortex's SUITE.md** (a PR to argus-cortex in the same release).

@../argus-core/SUITE.md

Not checked out? Read https://github.com/smk762/argus-cortex/blob/dev/SUITE.md

## Licence: AGPL-3.0 (whole repo)

Decided on cortex#88. The servers import AGPL code (`nudenet`, and `ultralytics` for EraX and watermark), so the repo is `AGPL-3.0-only`, one `LICENSE`, no per-image split.

- **Callers stay MIT** because they only talk HTTP. Never publish a retina module for other repos to import. The clients live in `argus_cortex.moderation` (`NudeNetClient`, `SingGuardClient`) and must never import anything from here.
- AGPL §13: build every published image from a tagged commit of this public repo, and have `/health` name its source commit.
- **`copier update` rewrites `LICENSE` and the `pyproject.toml` licence fields back to the template's MIT.** Reject those hunks every time.

## Scope

In: stateless perception models with no policy. Out:
- Thresholds, verdicts, selection: those belong to the stages (curator, darkroom, proof...).
- Image generation: darkroom fronts it, and voluptas hosts ComfyUI and diffusers.
- LLMs, speech and embeddings: agent-composer hosts them.

## Plan (from cortex#88)

Phases 1 (NudeNet 640m, EraX, watermark, moved from argus-cull) and 2 (SingGuard) are done. **Phase 3: faces**
(InsightFace `buffalo_l`, MiVOLO), served here while curator keeps the decisions: `POST /faces` is the perception
(boxes, embeddings, pose, age). FairFace and the person detector stay in curator. Callers are not migrated yet.

## The contract every image serves

`sidecar`'s docstring states it (`/infer`, `X-Argus-Priority`, `/health`, the admin routes); INVARIANTS.md holds what
the tests keep. What the code doesn't say:

- `/infer` is NudeNet's shape, already parsed by `argus_cortex.moderation`. Keep new fields additive, as OCR's `text`
  is. A whole-image reading that is not boxes gets its own route (`POST /synthetic`, `POST /c2pa`).
- `/admin/unload|evict|wake` only on images that hold VRAM, and a `gpu-tenant.yaml` per image declaring its
  footprint. Placement is by VRAM across 2–3 headless GPU workers, and argus-iris does the placing.

## Weights: what may be baked into a public image

Publishing to GHCR redistributes the weights inside each image. Pin every file by URL at a Hub commit **and** sha256, as cull's Dockerfiles already do.

| Model | Weights | Status |
|---|---|---|
| NudeNet 640m | NudeNet v3.4 release | AGPL, so OK to ship. Fetched from NudeNet's own release by `make weights`, sha256 `04fe3d77…34eb` (a third-party mirror's `5fd488c3…5c9e` is the same weights with the ONNX IR version lowered). |
| EraX-NSFW-V1.0 (s) | Apache-2.0 | OK |
| OCR | PP-OCRv6 small det/rec + PP-OCRv4 direction classifier, RapidOCR's v3.10.0 ONNX exports from ModelScope (Apache-2.0, PaddleOCR) | OK; pinned by release URL and sha256 in the Dockerfile |
| SingGuard-4b | `inclusionAI/SingGuard-4b` (was `Sing-Guard-4b`) at Hub commit `4e082d0`, on Qwen3-VL-4B-Instruct; both Apache-2.0 (checked on #9) | OK to ship, but 8.9 GB: **fetched at runtime** into the `/models/singguard` volume, every file checked against the sha256s in `singguard.FILES`. No remote code: transformers 4.57 has Qwen3-VL |
| Faces | InsightFace `buffalo_l` (non-commercial: **never bake it in**) mounted at `/models/insightface`; MiVOLO v2 ONNX (Apache-2.0, from `argus-curator mivolo-convert`) mounted at `/models/faces/mivolo_v2_d1_384.onnx` | Mounted, never fetched |
| Watermark | fancyfeast's YOLO11x (Space commit `9bb8f6a`, sha256 `80b022e9…326e`; pinned in the Makefile for `make watermark-weights`) | **No licence: never bake it in.** Mounted at `/models/watermark.pt`. mnemic's CC-BY-4.0 YOLOv8s lost the trial (15/32 vs 28/32 at 0.4, cortex#88) |
| Community Forensics | `OwensLab/commfor-model-384` at Hub commit `6076002`, sha256 `b89f3627…b387` (MIT weights; the training set is CC-BY-4.0 and is not shipped) | OK to bake in. The pin is in the Dockerfile and in `synthetic.REVISION` / `SHA256` |
| C2PA | none | A reader (`c2pa-python`, MIT OR Apache-2.0), not a model |

## Commands

```bash
make install   # uv venv + editable install with the "dev" extras
make test      # pytest --tb=short -q
make lint      # ruff check + format --check (pinned ruff 0.15.16)
make format    # ruff format + --fix
```

## Conventions & gotchas

- **Versioning is git-tag-derived** (`hatch-vcs`). Never hand-edit a version; `src/argus_retina/_version.py` is generated (gitignored). Tag `vX.Y.Z` to release.
- **Branches:** feature PRs target `dev`; `main` moves only by merging `dev`.
- A setting is declared in `declared.py` and read through it; after a change, regenerate `.env.example` (its header has
  the command). Never set one in a Dockerfile's `ENV`. What describes one container stays on `os.environ`, with a comment.
- Every image installs argus-cortex: the CPU images with no extras (pydantic only), the GPU images pinned exactly with `remote,gpu,yaml` in their `requirements.txt`. Anything behind a cortex extra (httpx, NVML, PyYAML) stays a lazy import in the GPU paths.
- Detector images run on the CPU unless they say otherwise. SingGuard and faces are the GPU images: `Resident(device="gpu")`, the admin routes, and a `gpu-tenant.yaml` resident with `unload_path`/`warm_path` (no `evict_path`: neither has a CPU stage). Both pass their `coordinator()` to `create_app`, which registers the manifest with argus-iris for the server's lifetime; the leases and the registration share that one coordinator.
- SingGuard's caller text and policy go through `guard.neutralize` before the chat template (the tokenizer turns a written `<|im_end|>` into the control token). Do the same for any new text field.

## CI / release

CI (`ci.yml`, the shared [`argus-ci`](https://github.com/smk762/argus-ci) workflow plus an image build) and the release (`release.yml`: one image per model on a `v*` tag, then the GitHub Release from its CHANGELOG section) say what they do in their comments. **Nothing goes to PyPI.** `copier update` would bring back the template's PyPI release and single root Dockerfile: reject those hunks too. Scaffolded from [`argus-pkg-template`](https://github.com/smk762/argus-pkg-template).

## Must never happen (gaps)

No check fully covers these; rely on review. Enforced rows are in [INVARIANTS.md](INVARIANTS.md).

| Never | Enforced by |
|---|---|
| A retina module is published for other repos to import, or `argus_cortex.moderation`'s clients import from here | No check here: the release has no PyPI job (`release.yml`), and nothing scans the callers |
| `copier update`'s MIT `LICENSE`, PyPI release or root Dockerfile is accepted | **Partial**: `test_images::test_agpl_imports_are_marked_as_served_over_http_from_an_agpl_repo` catches the `pyproject.toml` licence; nothing checks `LICENSE` or the workflows |
| A version is hand-edited | Structural (`hatch-vcs`; `_version.py` is generated and gitignored), not a check |
| A new `Resident` info key takes one of `ServiceHealth`'s field names | **Partial**: `test_sidecar::test_health_is_also_cortex_service_health_and_keeps_every_field_it_had` pins today's keys; nothing refuses a new clashing one |
