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

1. **Serve unload and wake. `/admin/evict` is an unload, and the manifest declares only `unload_path` and `warm_path`.**
   Chosen (#13).
2. **Declare `evict_path` as well.** Not chosen: iris would expect a cheaper CPU stage that doesn't exist (#13).

## Decision

- `Resident(device="gpu")` reports `gpu` and its memory on `/health`, and serves `/admin/unload`, `/admin/evict` and
  `/admin/wake` (`ResidentActionReply`). It answers 409 while a request runs (#13).
- `images/<model>/gpu-tenant.yaml` declares `health_path`, `unload_path` and `warm_path`, and no `evict_path`
  (#13, #25). `test_images` checks those paths are routes the app serves (#46).
- After an unload or a failed load, the next request loads the model again (#13, #21, #24).
- Faces caps each ONNX CUDA arena (`FACES_GPU_MEM_LIMIT_MB`, 1024 MB). Its unload doesn't return the arena, so iris
  should stop the container instead. Faces is not pinned and asks to be dropped after 10 minutes idle (#25).
- Both images register with argus-iris at startup through `argus_cortex.gpu.aregistered`, sharing one coordinator with
  their leases (#27; cortex ADR-0004).
- CPU images declare no VRAM and serve no admin routes (`INVARIANTS.md`).

## Consequences

- Good: iris has one resident shape for both GPU images, and an unloaded image stays healthy and servable (#13, #24).
- Bad: on faces, an unload frees the model but not the arena, so the only real eviction is stopping the container (#25).
- Gap: faces' README asks iris for `evict_by: stop`, which iris supports only for `external` services in its config, not
  for a registered argus-http resident (#27).

## When to revisit

When a GPU model here has a CPU stage worth evicting to, or when ONNX Runtime returns its arena on unload. Not
otherwise recorded.

## Sources

- #9 and #13 (2026-11-21), SingGuard, the first GPU resident.
- #21 and #24, reloading after failed loads and unloads; #25, faces; #27, startup registration; #46, the route check.
- Cortex ADR-0004; argus-cortex#84, #85.
