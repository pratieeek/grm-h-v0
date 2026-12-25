# Design notes (v0.1)

Following the frozen definition in
`../../notes/GRM-H-frozen-definition.md`. If code and that doc
disagree, the doc wins and the code is a bug.

Decisions made while writing v0.1:

- Bipolar vectors everywhere, dim 1024 for memory. The first sanity
  test at dim 256 collapsed at 50-100 items per partition, so we
  start bigger and scale partitions with n (~10 items each).
- Partition routing by prototype cosine. A noisy key can route to
  the wrong partition; we measure that instead of hiding it.
- Context dim is smaller (256) because the relation matrix is
  dim x dim. Token vectors are sliced for context work. Hacky,
  noted in model.py, revisit later.
- Refinement is intentionally simple (nudge towards nearest
  candidate). It exists so steps=0 vs steps=3 can be ablated.

Noisy-key fix (done locally, not pushed yet):
- Diagnosis first: with 10% key bits flipped, the true partition
  ranked first in routing only 58% / 44% / 39% of the time
  (n=100/500/1000), matching the old noisy recall almost exactly.
  Routing was the failure, not unbinding.
- Fix: recall searches the top 5 partitions by prototype score
  (search_partitions=5, search=1 restores old behaviour).
- Result, same keys/seeds: noisy recall 0.588 -> 0.964 (n=100),
  0.437 -> 0.807 (n=500), 0.392 -> 0.729 (n=1000). Exact-key
  recall unchanged. Cost is about 5x the cleanup work per recall.
- Gotcha found on the way: routing scores are whole numbers and
  tie often; route_top must break ties the same way route()
  does (stable sort), otherwise exact recall silently drops.
- Still open: at n=1000 the true partition is outside the top 5
  about 27% of the time. Adaptive search (expand only when the
  best match is weak) is the obvious next step.

Next steps:
1. Adaptive partition search / error-correcting cleanup.
2. Harder Pong: bounce while hidden, then wire real GRM context in.
3. Sequence task where context should actually matter.
