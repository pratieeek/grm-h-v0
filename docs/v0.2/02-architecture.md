# GRM-H v0.2 — Architecture

Author: Prateek Rai

v0.2 keeps the frozen v0 definition. We are not redesigning
the architecture; we are fixing its two measured weak points
and testing it on tasks where it can actually fail.

**GRM-H = representation map + partitioned HDC memory +
GRM relational context + CTM iterative refinement.**
No LLM at runtime. No backpropagation in the core.
Learning is local only.

## Diagram

```mermaid
flowchart LR
    A[Token / input] --> B[Representation map<br/>deterministic bipolar vector, dim 1024]
    B --> C[Partitioned HDC memory<br/>prototype routing, bind / bundle]
    C --> C2[Adaptive search<br/>expand partitions only<br/>when best match is weak]
    B --> D[GRM context<br/>decaying state, Hebbian relations]
    C2 --> E[CTM refinement<br/>iterative cleanup, ablatable]
    D --> E
    E --> F[Recall / prediction<br/>nearest-neighbour cleanup]
```

## Components

| Component | File | v0.1 state | v0.2 change |
|---|---|---|---|
| Representation map | `src/grmh/representation.py` | Token → fixed bipolar vector | No change planned |
| Partitioned memory | `src/grmh/memory.py` | Top-5 partition search | Adaptive search (G1) |
| GRM context | `src/grmh/context.py` | Decaying state + Hebbian matrix, dim 256 slice | Wire into harder Pong + sequence task |
| CTM refinement | `src/grmh/refine.py` | Nudge to nearest candidate, steps ablatable | Ablation only |
| Model | `src/grmh/model.py` | `remember/recall`, `learn_sequence/predict_next` | Expose adaptive options |
| Vector helpers | `src/grmh/vectors.py` | Bind, cosine, nearest cleanup | No change planned |

## The one real architecture change: adaptive search

v0.1 recall searches a fixed top-5 partitions. That fixed
noisy recall a lot (0.392 → 0.729 at n=1000) but wastes work
on easy queries and still misses when the true partition
ranks below 5.

v0.2 idea, in plain words:

1. Search partitions in routing-score order, starting small
   (for example top-1, then top-3, then top-5, then more).
2. After each round, look at how clean the best candidate
   match is. If it is clearly good, stop.
3. If the best match is weak or ambiguous, expand the search.
4. Report both recall AND average partitions searched.
   Recall without cost is only half the result.

Open questions to answer while coding (write answers in the
errors/design log, not from memory later):

- What threshold counts as "clearly good"? It must be picked
  on a validation split, not tuned on the test numbers.
- Does expanding help most at n=1000, or everywhere?
- What is the worst-case cost when nothing matches well?

## Harder Pong (experiment change, not architecture change)

1D occluded Pong is too easy: linear extrapolation is almost
the right answer, so context cannot win. v0.2 task:

- Ball bounces off walls while hidden, so straight-line
  prediction lands in the wrong place.
- Players compared: stateless, linear, bounce-aware analytic
  (strong baseline, include it honestly), GRM context.
- Same hidden-step settings as v0.1 (3 / 6 / 10) so numbers
  stay comparable, plus bounce count reported.

If bounce-aware analytic wins easily, that tells us the task
is still analytic, not learned. Then sequence task (G3)
becomes the main temporal evidence.

## Sequence task

- Small synthetic sequences where the next token depends on
  earlier context (for example a cue token early in the
  sequence decides which pattern follows).
- Baselines: stateless (last token only), n-gram counts.
- GRM-H uses `learn_sequence / predict_next` with context on
  vs context off — that on/off gap is the actual claim.

## Design rules (unchanged from v0.1)

- Overflow is reported, never silently dropped.
- Every hyperparameter (search width, refine steps, dims)
  is declared and counted in compute.
- Ablation switches stay: `search_partitions=1` must still
  reproduce v0.1 top-1 behaviour for comparison.
- If code and the frozen definition disagree, the doc wins
  and the code is a bug.
