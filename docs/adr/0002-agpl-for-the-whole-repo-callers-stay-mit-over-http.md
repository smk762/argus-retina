---
status: proposed
date: 2026-11-16
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [licence, agpl, release]
---

# 0002. License the whole repo AGPL-3.0; callers stay MIT by talking HTTP, and nothing is published to import

## Context and problem

All three phase-1 images import AGPL code: `nudenet`, and `ultralytics` for EraX and watermark (argus-cortex#88,
"Licence"). The rest of the suite is MIT. argus-cull was MIT, but its sidecar files imported those AGPL libraries. That
was tolerable only while the images were built locally (argus-cortex#88). Publishing them to GHCR made the licence a
decision.

## Decision drivers

- The servers can't drop the AGPL imports: serving those detectors is what they're for (argus-cortex#88; #8).
- Callers (cortex, the stages, playact-engine) have to stay MIT (argus-cortex#88).
- AGPL §13 applies to network use: users who interact with a modified program over a network must be offered its
  Corresponding Source. The mitigation recorded in argus-cortex#88 is to build images from tagged commits of the public
  repo and have `/health` name the source commit. That covers an unmodified image only, and only while the public repo
  stays reachable; it is a stated risk, not a settled requirement. No legal review of it is recorded.

## Considered options

1. **AGPL-3.0 for the whole repo, one `LICENSE`.** Chosen 2026-11-16 (argus-cortex#88, "Decided").
2. **A licence per image.** This would have kept SingGuard and later servers MIT. It was not chosen. It needed a licence
   file per directory, SPDX headers, and a CI check that the shared base never imports an AGPL library
   (argus-cortex#88).

## Decision

- `LICENSE` and `pyproject.toml` say `AGPL-3.0-only` for the whole repo (argus-cortex#88).
- Callers reach retina over HTTP only. The clients live in `argus_cortex.moderation` and import nothing from here
  (argus-cortex#88; `CLAUDE.md` "Licence").
- Nothing goes to PyPI, so nothing outside the repo can import a retina module (`CLAUDE.md` "CI / release").
- Every published image is built from a tagged commit, and `/health` names that commit (argus-cortex#88; #34, `build`).
- Each in-process AGPL import carries a reasoned `# nosemgrep: agpl-import` marker, and
  `test_images::test_agpl_imports_are_marked_as_served_over_http_from_an_agpl_repo` keeps the markers and the
  `pyproject.toml` licence field (#8; `INVARIANTS.md`).
- `copier update` puts the template's MIT `LICENSE` and licence fields back. Those hunks are rejected every time
  (#8; `CLAUDE.md` "Licence").

## Consequences

- Good: the licence matches the code, which argus-cull's sidecars did not (argus-cortex#88).
- Bad: code copied out of retina, rather than called over HTTP, inherits AGPL. Anyone who runs a modified retina for
  their users must publish their changes (argus-cortex#88). A `/health` commit names only the public source: a
  deployment with local patches has to publish those patches itself, and nothing here checks that it does.
- Bad: SingGuard, faces, synthetic and C2PA import nothing AGPL but are AGPL anyway, because they live here
  (argus-cortex#88, option 2).
- Gap: the markers and the `pyproject.toml` licence are tested (the test above); nothing checks `LICENSE`, or that
  cortex's clients import nothing from here (`CLAUDE.md` "Must never happen (gaps)", #45).

## When to revisit

Not recorded.

## Sources

- argus-cortex#88, the 2026-11-16 comments "Decisions so far" (the options) and "Decided" (the choice).
- #8, the `agpl-import` markers and the licence test; #34, `/health`'s `build`; #45, the gaps table.
