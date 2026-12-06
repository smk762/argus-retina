---
status: proposed
date: 2026-11-28
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [auth, admin, security]
---

# 0008. Close the admin routes while `ARGUS_ADMIN_TOKEN` is unset

## Context and problem

SingGuard's and faces' `/admin/unload`, `/admin/evict` and `/admin/wake` were registered with
`bearer("ARGUS_ADMIN_TOKEN", open_when_unset=True)`. With no token set, anyone who could reach the port could unload the
model (#38).

## Decision drivers

- An unauthenticated unload is a denial of service on a shared GPU model (#38).
- argus-echo's engines already closed these routes when no token was set, and opened them only with
  `ARGUS_ADMIN_INSECURE=1`. The suite should behave one way (#38).

## Considered options

1. **Close without a token, with an explicit insecure switch for development.** Chosen, copying argus-echo (#38).
2. **Open when unset (the old behaviour).** Rejected for the reason above (#38).

No other options are recorded.

## Decision

- No `ARGUS_ADMIN_TOKEN`: the admin routes answer `503` ("this route is closed").
- `ARGUS_ADMIN_INSECURE=1` (`1`, `true` or `yes`) opens them without a token, for local development only.
- A token that is set is always required. `ARGUS_ADMIN_INSECURE` doesn't waive it.
- Both variables are read on every request (#38).

`INVARIANTS.md` lists the tests that keep all three cases.

## Consequences

- Good: a GPU image deployed without a token can't be unloaded by anyone on the network (#38).
- Bad: a container that ran without a token can no longer be unloaded by argus-iris until one is set. #38 called this
  out as a behaviour change.

## When to revisit

Not recorded.

## Sources

- #38 (2026-11-28), "Close the admin routes while ARGUS_ADMIN_TOKEN is unset".
- `INVARIANTS.md`, the admin-token row.
