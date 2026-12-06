---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [gpu, iris, residents]
---

# 0007. GPU images are iris residents that unload and wake, with no evict path

## Context and problem

SingGuard was the first image to hold VRAM: 4B parameters in 4-bit bitsandbytes (#9). Cortex's resident contract has
three actions: unload, evict (move the model to a CPU stage) and wake (cortex ADR-0004; argus-cortex#84, #85). argus-iris
places and evicts by what each `gpu-tenant.yaml` declares. Faces came next on ONNX Runtime CUDA, which doesn't give its
memory arena back on unload (#25).

## Decision drivers

- A 4-bit bitsandbytes model can't move to the CPU, so there is no CPU stage to evict to (#13).
- Iris has to be able to free the card while the server stays up, and the next request has to get the model back (#13,
  #21, #24).
- One inference at a time per image, and an admin action never interrupts a running request (#13).

## Considered options

1. **Serve unload and wake, and declare only `unload_path` and `warm_path`.** Chosen (#13). `/admin/evict` was first
   served as an unload; it now refuses with 501, because cortex's evict promises a model kept warm on a CPU stage
   (`gpu_wire.ResidentSpec`), and an unload under that name would tell a caller the model is still warm.
2. **Declare `evict_path` as well.** Not chosen: iris would expect a cheaper CPU stage that doesn't exist (#13).

## Decision

- `Resident(device="gpu")` reports `gpu` and its memory on `/health`, and serves `/admin/unload` and `/admin/wake`
  (`ResidentActionReply`), answering 409 while a request runs (#13). `/admin/evict` is behind the same auth and
  answers 501 without touching the model (`test_sidecar::test_evict_refuses_and_leaves_the_model_loaded`).
- `images/<model>/gpu-tenant.yaml` declares `health_path`, `unload_path` and `warm_path`, and no `evict_path`
  (#13, #25). `test_images` checks the app serves each path with the method the contract calls it with (#46).
- After an unload or a failed load, the next request loads the model again (#13, #21, #24).
- Faces caps each ONNX CUDA arena (`FACES_GPU_MEM_LIMIT_MB`, 1024 MB). Faces is not pinned and asks to be dropped
  after 10 minutes idle (#25). #25 records that its unload doesn't return the arena; see the gap below.
- Both images register with argus-iris at startup through `argus_cortex.gpu.aregistered`, sharing one coordinator with
  their leases (#27; cortex ADR-0004).
- CPU images declare no VRAM and serve no admin routes (`INVARIANTS.md`).

## Consequences

- Good: iris has one resident shape for both GPU images, and an unloaded image stays healthy and servable (#13, #24).
- Bad: on faces, an unload frees the model but, per #25, not the arena, so the only sure eviction is stopping the
  container.
- **Gap, blocking for faces: there is no working reclaim path.** Faces' README asks iris for `evict_by: stop`, which
  iris supports only for `external` services in its config, not for a registered argus-http resident (#27). So the
  10-minute idle drop reaches iris only as an unload, and stopping the container is not available to it. Until iris
  stops argus-http residents (or faces is registered as `external`), faces' unload is the only lever, and what it frees
  is unmeasured.
- Unverified: whether repeated unload and wake cycles grow faces' VRAM. If the dropped sessions' arenas stayed
  allocated, each reload would add up to `FACES_GPU_MEM_LIMIT_MB` until the card is full. ONNX Runtime is expected to
  free a destroyed session's arena and keep only the process's CUDA context, which doesn't grow per cycle, but no one
  has measured it. The check: on a GPU host, run N unload and wake cycles and read the card's used memory after each.

## When to revisit

When a GPU model here has a CPU stage worth evicting to, or when ONNX Runtime returns its arena on unload. When iris
can stop an argus-http resident, which closes the faces gap. If the measurement above shows growth per cycle, faces
has to refuse unload and be pinned until then.

## Sources

- #9 and #13 (2026-11-21), SingGuard, the first GPU resident.
- #21 and #24, reloading after failed loads and unloads; #25, faces; #27, startup registration; #46, the route check.
- Cortex ADR-0004; argus-cortex#84, #85.
