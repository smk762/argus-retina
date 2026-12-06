---
status: proposed
date: 2026-12-01
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [scheduling, contract, priority]
---

# 0009. Rank queued `/infer` calls by `X-Argus-Priority`, never pre-empting

## Context and problem

argus-lens started sending `X-Argus-Priority` on its OCR reads: `interactive` for one image someone is waiting on,
`batch` for a multi-image job (#42; argus-lens#186, argus-cortex#262). Nothing in retina read the header. `Resident`
ran one inference at a time behind a plain `threading.Lock`, so a single interactive read waited behind every batch read
already queued. At about 0.5 s per image on the CPU, that wait grew with the batch (#42).

## Decision drivers

- An interactive read shouldn't wait for a whole batch (#42).
- Without the header, nothing should change (#42). That holds among unheaded calls, which stay FIFO with each other,
  but not against `batch` calls: see Consequences.
- Use cortex's `PRIORITY_CLASSES` rather than a list of our own (#42).

## Considered options

1. **A priority-ordered lock in the shared `Resident`: by class, FIFO within a class, never pre-empting.** Chosen (#42,
   #43).
2. **For an unknown class, answer 400 or treat it as `interactive`.** #42 left this open. #43 chose 400, which matches
   cortex's `OcrClient`, which rejects unknown classes itself.

## Decision

- `Resident._lock` is a `PriorityLock`. Waiting calls are served `realtime` > `interactive` > `batch` > `background`, in
  arrival order within a class. A running call is never pre-empted (#43).
- `/infer` reads the header. No header, or a blank one, is `interactive`, matching `images/ocr/gpu-tenant.yaml`. An
  unknown class is a 400 (#43).
- A non-blocking acquire (unload, wake) fails while anything holds the lock or waits for it (#43).
- `/health` reports `queued`, the number of waiting calls per class (#43).
- The lock is shared, so every image has it. Only `/infer` reads the header (#43).

## Consequences

- Good: an interactive OCR read runs next instead of after every queued batch read (#43).
- Changed for callers that send no header: their `/infer` calls rank as `interactive`, so they now go ahead of every
  queued `batch` or `background` call where they were FIFO before. Only callers of the same image compete, and the
  one recorded sender of `batch` is argus-lens, to the OCR image (argus-lens#186): any other OCR caller that sends no header now
  runs before lens's queued batch reads.
- Bad: a steady stream of higher-class calls can hold back lower classes indefinitely. Neither #42 nor #43 records a
  limit (no aging or maximum wait).
- Faces, SingGuard, synthetic and C2PA run every call at the default class, because their routes don't read the header
  (#43).

## When to revisit

When a caller sends the header to a route other than `/infer`, or when batch calls starve. Starving is measurable:
lens's batch OCR reads time out while `/health`'s `queued` shows `interactive` or `realtime` calls waiting. If that is
seen, add aging (a waiter moves up a class after a maximum wait) rather than a per-class cap.

## Sources

- #42 (2026-12-01), the problem and proposal; #43, the change.
- argus-lens#186, argus-cortex#262, the sender and client.
- `INVARIANTS.md`, the priority row.
