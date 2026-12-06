# Architecture decision records

argus-retina's own decisions, one per file, in the MADR format that the suite's
[ADR-0001](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0001-record-architecture-decisions.md) sets
out. Decisions that span the suite live in
[argus-cortex's `docs/adr/`](https://github.com/smk762/argus-cortex/tree/dev/docs/adr). SUITE.md's "ADRs"
section says when a change needs one. Retina's records build on these suite ones:

- [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md):
  share code through argus-cortex; talk across repos over HTTP. Retina's callers reach it only over HTTP.
- [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md):
  share the GPU through one lease contract. SingGuard and faces are iris residents.
- [cortex ADR-0005](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0005-dev-is-the-default-branch-main-only-takes-releases.md):
  `dev` is the default branch; `main` only takes releases.

Start a new record from [`0000-template.md`](0000-template.md) with the next free number, and add it to this table. An
accepted ADR is never edited: a change of mind is a new ADR that supersedes it, and only the old one's `status` and
`superseded-by` change.

The records below were backfilled by an agent from argus-cortex#88, `CLAUDE.md`, `INVARIANTS.md`, issues and merged PRs
(#44). Each is **proposed** until a person reads it against its sources and accepts it. Accepting one changes its
`status` here and in its front matter.

| ADR | Title | Status | Date |
|---|---|---|---|
| [0001](0001-one-image-per-model-behind-one-http-contract.md) | Serve each shared detector as its own image behind one HTTP contract, and decide nothing | proposed | 2026-11-16 |
| [0002](0002-agpl-for-the-whole-repo-callers-stay-mit-over-http.md) | License the whole repo AGPL-3.0; callers stay MIT by talking HTTP, and nothing is published to import | proposed | 2026-11-16 |
| [0003](0003-bake-in-only-weights-we-may-redistribute-pinned-by-sha256.md) | Bake weights into an image only when they may be redistributed, and pin every file by URL and sha256 | proposed | 2026-11-16 |
| [0004](0004-keep-fancyfeast-yolo11x-for-watermarks-mounted-at-runtime.md) | Keep fancyfeast's YOLO11x as the watermark detector, mounted at runtime | proposed | 2026-11-16 |
| [0005](0005-read-text-with-rapidocr-pp-ocrv6-small.md) | Read text with RapidOCR's PP-OCRv6 small, as a `text` field on `/infer` | proposed | 2026-11-16 |
| [0006](0006-health-answers-200-in-every-state.md) | `/health` answers 200 in every state; a model that isn't ready is a failed check | proposed | 2026-11-23 |
| [0007](0007-gpu-images-unload-and-wake-with-no-evict-path.md) | GPU images are iris residents that unload and wake, with no evict path | proposed | 2026-11-21 |
| [0008](0008-close-the-admin-routes-while-no-token-is-set.md) | Close the admin routes while `ARGUS_ADMIN_TOKEN` is unset | proposed | 2026-11-28 |
| [0009](0009-rank-queued-infer-calls-by-priority-class.md) | Rank queued `/infer` calls by `X-Argus-Priority`, never pre-empting | proposed | 2026-12-01 |

`0000-template.md` is cortex's template, not a decision; its link to ADR-0001 points at cortex's record.
