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

Next steps:
1. Noisy-key fix ideas: search top-2 partitions on recall, or
   error-correcting cleanup before routing.
2. Harder Pong: bounce while hidden, then wire real GRM context in.
3. Sequence task where context should actually matter.
