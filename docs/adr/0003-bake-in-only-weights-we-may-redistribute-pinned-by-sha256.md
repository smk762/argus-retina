---
status: proposed
date: 2026-11-16
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [weights, licence, images, supply-chain]
---

# 0003. Bake weights into an image only when they may be redistributed, and pin every file by URL and sha256

## Context and problem

argus-cull built its images locally. A public GHCR image redistributes whatever weights are baked into it, so each
model's licence had to be checked before publishing (argus-cortex#88, "Weights before publishing to GHCR"). cull fetched
NudeNet 640m from a third-party Hugging Face mirror, because GitHub's release URL needs a login (argus-cortex#88).

## Decision drivers

- Licence: the watermark model states none, and the InsightFace packs are believed to be non-commercial
  (argus-cortex#88; #10).
- Provenance: weights should come from the model's own release or a copy we pin, not a stranger's mirror
  (argus-cortex#88).
- Size: SingGuard-4b is 8.9 GB (#13).

## Considered options

1. **Bake in what may be redistributed, and pin it. Mount or fetch the rest at runtime.** Chosen (argus-cortex#88; #2,
   #13, #25).
2. **Bake everything in, as cull's local builds did.** Rejected for the watermark model, which may not be redistributed
   (argus-cortex#88; #2).
3. **Switch the watermark model to a CC-BY-4.0 one that could be baked in.** Tried and lost on recall
   ([ADR-0004](0004-keep-fancyfeast-yolo11x-for-watermarks-mounted-at-runtime.md)).

## Decision

| Model | How it gets into the container | Source |
|---|---|---|
| NudeNet 640m | Baked in, from NudeNet's own v3.4 release asset (fetched with `gh`), sha256-pinned in the Makefile and the Dockerfile | #1 |
| EraX-NSFW-V1.0 | Baked in (Apache-2.0), pinned to a Hub commit and sha256 | argus-cortex#88 |
| OCR (PP-OCRv6 small) | Baked in (Apache-2.0), pinned by release URL and sha256. RapidOCR gets the files by path, so it never downloads | #6 |
| Community Forensics | Baked in (MIT), pinned by Hub commit and sha256 | #26 |
| Watermark (YOLO11x) | Never baked in. The deployer mounts `/models/watermark.pt`; `make watermark-weights` fetches a pinned copy | #2 |
| SingGuard-4b | Apache-2.0, but fetched at runtime into a volume because of its size. Every file is checked against `singguard.FILES` | #9, #13 |
| Faces (`buffalo_l`, MiVOLO) | Never baked in. Both are mounted | #25 |
| C2PA | No weights: it is a reader | #26 |

Tests check that the watermark, faces, SingGuard and C2PA Dockerfiles fetch and copy nothing, and that every pin holds
(#2, #8; `INVARIANTS.md`).

## Consequences

- Good: a published image never ships weights we may not redistribute, and the bytes it runs can be checked
  (`INVARIANTS.md`).
- Bad: the watermark and faces images don't work until the deployer mounts their weights. Until then the watermark
  server reports `error` (#2).
- Bad: SingGuard's first start downloads 8.9 GB (#13).
- Note: the mirror's NudeNet file (`5fd488c3…`) is the same weights with the ONNX IR version lowered, so the pin changed
  but the model didn't (`CLAUDE.md` "Weights").

## When to revisit

When a mounted model gets a licence that allows redistribution, or a baked-in model's licence changes. Not otherwise
recorded.

## Sources

- argus-cortex#88, "Weights before publishing to GHCR".
- #1 (NudeNet's own release), #2 (watermark mount), #6 (OCR pins), #8 (the weights guard test), #9 and #13 (SingGuard
  licence and runtime fetch), #10 and #25 (faces), #26 (synthetic and C2PA).
- `CLAUDE.md` "Weights"; `INVARIANTS.md`, the weights rows.
