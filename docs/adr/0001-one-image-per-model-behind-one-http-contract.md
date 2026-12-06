---
status: proposed
date: 2026-11-16
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [scope, contract, images]
---

# 0001. Serve each shared detector as its own image behind one HTTP contract, and decide nothing

## Context and problem

Several repos ran their own copy of the same perception models. NudeNet ran in six (argus-cull at 640m, and curator,
studio, imogen, voluptas and playact-engine at 320n). SingGuard ran in two, and InsightFace and MiVOLO ran in three
(argus-cortex#88, "What's duplicated today"). argus-cortex#79 was the NudeNet case. argus-cortex#88 proposed one home
for the whole class: "small, stateless servers: an image or text goes in, scores or detections come out, and the server
decides nothing".

Without that limit, a shared detector repo picks up thresholds and selection, and "retina turns into a second curator"
(argus-cortex#88, "Scope").

## Decision drivers

- Six NudeNet copies, and seven caller migrations waiting on someone to own the shared one (argus-cortex#79,
  argus-cortex#88 phase 1).
- argus-cull's sidecars already shared one `POST /infer` shape, and `argus_cortex.moderation` already parsed it
  (argus-cortex#88).
- Each image has to report to argus-iris (`ResidentHealth`, `gpu-tenant.yaml`) so iris can place and evict it
  (argus-cortex#88; argus-cortex#84, #85).
- Callers have to stay MIT, so they reach the models over HTTP only (argus-cortex#88; [ADR-0002](0002-agpl-for-the-whole-repo-callers-stay-mit-over-http.md)).

## Considered options

1. **One repo, one image per model, all on one contract, with no policy.** Chosen (argus-cortex#88, approved
   2026-11-16).
2. **Keep a copy in each stage.** That was the status quo argus-cortex#88 set out to remove.
3. **Also host speech, embeddings and LLMs here.** Rejected: agent-composer and voluptas already host the big shared
   models, and "folding either into an Argus package would mean rewriting working middleware" (argus-cortex#88, "Not in
   scope").

## Decision

- One image per model, `ghcr.io/smk762/argus-retina-<model>`, built from `images/<model>/` on the shared server in
  `src/argus_retina/sidecar.py`, which started as argus-cull's `sidecar-common` (argus-cortex#88; #1).
- Boxes come from `POST /infer` in NudeNet's shape. New fields are additive: OCR adds `text` to each detection, "so
  existing parsers are unaffected" (#6).
- Readings that aren't boxes get their own route and schema: `POST /faces` (`argus-retina.faces/v1`, #25),
  `POST /synthetic` and `POST /c2pa` (#26). #10 had already expected faces to need "a versioned schema ... not the
  NudeNet `/infer` shape".
- Thresholds, verdicts and selection stay with the callers: curator keeps the face decisions and the under-18 rule
  (#10, #25), and the synthetic and C2PA callers "keep the cutoff and the verdict" (#26).
- SingGuard is the one model whose output is itself a safe/unsafe reading: `POST /api/guard/check` answers `{safe,
  verdict, rule, ...}`. That is the model's classification against a policy text the caller sends, parsed from its
  generation (`argus_retina.guard`); retina adds no threshold of its own and acts on nothing. The policy and what to
  do with the reading stay with the callers (#9; `singguard`'s docstring). An unreadable generation is reported as
  unsafe with no rule, so a parse failure is never a pass (`guard.parse_generation`).
- The clients live in `argus_cortex.moderation` (`NudeNetClient`, `SingGuardClient`, `OcrClient`) and speak HTTP only
  (argus-cortex#88; #5).

## Consequences

- Good: one NudeNet 640m replaced the copies, and the curator, darkroom, proof, studio, imogen and voluptas migrations
  closed (#1).
- Good: a new detector is a new directory under `images/` that keeps the same health and admin contract (#6, #25,
  #26).
- Bad: every image carries the shared server and argus-cortex, including the CPU images that only need `/health` (#34).
- Gap: phase 3 is not finished. Curator, proof and darkroom don't call `/faces` yet (#10).

## When to revisit

If a model needs a threshold or a choice made inside the server to be useful, that model belongs in a stage, not here
(argus-cortex#88, "Scope"). Not otherwise recorded.

## Sources

- argus-cortex#88 (2026-11-16), the proposal, its scope and phases; argus-cortex#79, the NudeNet case.
- #1 (phase 1 and its migrations), #5 and #6 (OCR), #10 and #25 (faces), #26 (synthetic and C2PA), #34 (cortex in
  every image).
- argus-cortex#84, #85, `ResidentHealth`.
