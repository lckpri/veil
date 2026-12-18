# Can pair tables recover four correct decisions?

No, not in general. In the [matched comparison](transfer_development.md), Granite on records passed all four decisions in **1 of 40** squares. If we had saved all four pair tables but discarded the links between them, **0 to 5** perfect squares would be compatible with those same tables. Keeping the tables separately by language, task and target orientation narrows that range to **1 to 2**. These are exact finite count bounds, not confidence intervals or additional model runs.

## What is missing?

Use bits for **correctness**, not for the proposed route. Index the decisions 0, 1, 2, 3 in policy-major order. The order edges are 01 and 23, the policy edges 02 and 13. We keep each edge’s entire labeled 2×2 table: both failed, just the first passed, just the second passed, both passed. An invalid decision fails the correctness test; this never assigns it a route. We discard information about which pairs came from the same square.

Consider two panels with two squares each:

- `1111` and `0110` give one perfect square.
- `0111` and `1110` give none.

Vertices 1 and 2 always pass. Vertices 0 and 3 each pass once. No edge observes whether 0 and 3 pass together, so every pair table is identical. This example concerns **unlinked tables**, not an evaluation that retained the four responses for each test.

## Replaying the earlier comparison

Each row contains 40 squares, not 40 independent sources. The last three columns ask what the indicated hypothetical release would reveal about the perfect count. “By group” keeps eight groups of five squares (language × task × target for the first governed role). “Triples” pools all groups but retains the complete table for each set of three vertices. These are different releases, not successive filtering steps.

| Checker | Input | Observed | Pooled edges | Edges by group | Pooled triples |
|---|---|---:|---:|---:|---:|
| Qwen | prose | 2 | 0–5 | 1–2 | 2 |
| Qwen | record | 0 | 0–1 | 0 | 0 |
| Granite | prose | 0 | 0–1 | 0 | 0 |
| Granite | record | 1 | 0–5 | 1–2 | 1 |

The pooled edge tables alone would not even determine which rendering had more perfect squares in either configuration, if no cross-rendering linkage were retained. Preserving the groups fixes the direction in these particular panels. The triple tables happen to identify every count here. The [earlier three-corner analysis](../../eval/analyze_corners.py) asks a different question: whether a particular square that passed three decisions also passed the omitted one.

## Why the extrema are attainable

Let the two paths from 0 to 3 be 0–1–3 and 0–2–3. On one path, condition on the middle vertex passing or failing. The edges give the sizes `a` and `b` of the sets passing each endpoint among the `m` squares in that stratum. The intersection has every integer size between `max(0, a+b−m)` and `min(a,b)`: allocate the intersection first, then the two exclusive parts, then the remainder.

Write those intervals as `[l1,u1]` and `[l0,u0]` for middle pass and fail. Enumerate the total `x` passing both endpoints, common to the two paths. Each path requires `l1+l0 ≤ x ≤ u1+u0`. Among the `x` endpoint successes, the number also passing that path’s middle vertex ranges from `max(l1,x−u0)` to `min(u1,x−l0)`. Call the resulting intervals `[L,U]` and `[V,W]` for the two paths. For fixed `x`, the perfect count has minimum `max(0,L+V−x)` and maximum `min(U,W)` by the same intersection argument.

The endpoint margins and `x` fix all four diagonal stratum sizes. Match the paths inside the joint-pass stratum to attain either extremum; in each other stratum any matching works. Thus minimizing and maximizing over feasible `x` gives attainable integer bounds. For separate groups add the minima and maxima, since the observations cannot move between groups. The [tests](../../tests/test_alignment_bounds.py) check the extrema by independently grouping small panels by their actual edge tables.

## What if all four triple tables survive?

Two compatible four-bit histograms can differ only by a single alternating adjustment. For any pair of codes differing at one bit, their differences must sum to zero because the corresponding triple count is fixed. So adding `t` to every even-parity cell forces subtracting `t` from every odd-parity cell; conversely that adjustment preserves every triple. The all-pass code `1111` has even parity. Its minimum equals its observed count minus the smallest even-cell count; its maximum adds the smallest odd-cell count, including zero cells in both minima.

For `n` squares the interval width is at most `floor(n/8)`, because each parity has eight cells. One copy of each even code versus one of each odd code attains the bound for `n=8`: all four triple tables agree, but only the first panel contains `1111`. Even when a count is uniquely determined, the identities of the successes and the paired gains or losses under an intervention need not be. Save the linked responses when the question is about joint success.

## CPU replay

```sh
python -I -B eval/alignment_bounds.py --transfer docs/results/transfer_counts.json
```

The [implementation](../../eval/alignment_bounds.py) starts from the observed linked archive, then discards information in the calculation above. No estimated model outputs are added to the archive. This is a retrospective reporting diagnostic, not the primary outcome of either experiment.
