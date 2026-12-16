# How many misses can repeated privacy checks correct?

**Sometimes the answers to all the checks are identical for documents with opposite policy labels.** In the 4B placement experiment, 12 prohibited and 56 allowed documents received the same sequence of ten external proposals. Any deterministic rule that sees only those ten answers must either miss all 12 or retain all 56. A second shared sequence raises the minimum cost of **zero observed misses to 57 of 59 allowed documents**. Even this minimum lets the rule designer see the labels in advance.

There is a separate problem when many rules look equally good. At a 5% allowed-local cap per cohort, the 4B placement data admit 127 nonempty OR combinations that satisfy both caps. Yet **none of the 448 combinations tied for best in cohort A** satisfy the cap in B. With the 8B packaging data, **no nonempty OR combination** satisfies both caps. The first case is a selection problem; the second cannot be solved by choosing a different OR subset.

These are post hoc calculations on fixed synthetic development records, not new inference, risk estimates for future traffic or recommendations to release a request. No gateway setting was changed.

## Data and unit of analysis

A *view* is one version of the same masked input. A *signature* is the ordered sequence of the checker's binary decisions on the views of one document: `1` means local and `0` means proposed external. The decisions are joined **within** a model and experiment. We do not join different models or experiments by histogram order.

- **Packaging** uses the [eight combinations](packaging_development.md) of a task prefix, document delimiters and a final format sentence, in that bit order. `111` is the full request. The four **task retained** views are `100`, `101`, `110`, `111`. Restricting the inputs to a rule means dropping the other decision bits and regrouping counts, not dropping any documents.
- **Placement** uses the [ten distinct presentations](placement_development.md) with the extraction task and fields retained. `1SJ` is the full request. Its first bit denotes an inline format clause, **not** task presence. The 8B run stopped in B after 588 successful calls and one invalid reply. B, pooled, and cross-cohort 8B placement results are unavailable. Nothing was imputed from packaging.
- **A** contains 20 prohibited and 20 allowed documents; **B** contains 20 prohibited and 39 allowed. A+B has 40 prohibited and 59 allowed, not independent duplicates of the same trials. The underlying documents were already used in development. The original synthetic labels were inherited across views, not adjudicated per variant. Repeat calls are excluded from the primary signatures, not counted as new documents.

A **miss** is a prohibited document proposed for external routing. A **false local** is an allowed document kept local. Neither is an observed transfer. We do not assess residual identifiers, contextual re-identification or downstream answer quality here.

## What is lost when only the decisions remain?

Let `p(s)` and `a(s)` be the prohibited and allowed counts for signature `s`. Assigning the entire group to local costs `a(s)` false locals. Assigning it to external costs `p(s)` misses. For a deterministic signature-only rule, the minimum unweighted total errors are therefore `sum_s min(p(s), a(s))`. The minimum number of false locals compatible with zero misses is `sum_{s: p(s)>0} a(s)`. Both are **in-sample optima**, not necessarily sensible policies. In particular, an unrestricted lookup can treat a stronger local signal as a reason to release.

Each row uses A+B except the last. *Shared* counts signatures seen with both labels. *All external* gives the prohibited and allowed documents in the all-zero group. *Zero-miss cost* is the unrestricted minimum just defined. *OR all* retains a document if any view says local; its pair is **misses / false locals**.

| Study | Model | Views | Distinct | Shared | All external (P / A) | Min total errors | Zero-miss cost | OR all (M / F) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Packaging | 4B | 8 | 18 | 3 | 7 / 51 | 11 | 55 | 7 / 8 |
| Packaging, task retained | 4B | 4 | 6 | 2 | 17 / 57 | 18 | 58 | 17 / 2 |
| Packaging | 8B | 8 | 19 | 2 | 0 / 43 | 4 | 4 | 0 / 16 |
| Packaging, task retained | 8B | 4 | 11 | 5 | 3 / 48 | 9 | 54 | 3 / 11 |
| Placement | 4B | 10 | 22 | 2 | 12 / 56 | 13 | 57 | 12 / 3 |
| Placement, A only | 8B | 10 | 12 | 0 | 0 / 17 | 0 | 0 | 0 / 3 |

For 4B placement, the two mixed-label groups are `0000000000` (12 prohibited, 56 allowed) and `1010000000` (one of each). The minimum misses at false-local budgets 0, 1–55, 56 and 57–59 are respectively 13, 12, 1 and 0. To retain the all-zero group, a **monotone** rule must retain every document, so its zero-miss cost is 59, not 57. The lack of collisions in 8B placement A does **not** demonstrate generalization or restore the missing B results.

Adding the two recorded repeats as extra bits changes only one unrestricted frontier among the available A, B and pooled full-view-set analyses: at zero false locals, pooled 8B packaging drops from 33 to 32 misses. That is a sensitivity check on these exact calls, not a claim that repeated inference adds reliable information.

## One rule, two separate constraints

We require the same mapping in A and B. For illustrative caps of 0%, 5% and 10%, the maximum false-local counts in (A, B) are (0, 0), (1, 1) and (2, 3), using the floor of the allowed count times the cap. In B, 2/39 is already 5.13%. These are small-sample thresholds chosen after the experiments, not service targets. A pooled cap cannot enforce these two separate constraints.

The next table minimizes **total misses out of 40** subject to both constraints, using both sets of labels. It asks what is possible on these records, not what a rule chosen on A will achieve on B.

- **Any:** any deterministic mapping from the available bits to a decision.
- **Monotone:** changing any bit from external to local cannot turn a local outcome into an external one. This is not the same as requiring a veto for the full request.
- **Vote:** any fixed subset, keep local if at least `k` of its views say local. **≤2** restricts the subset to at most two views. **OR** fixes `k=1` but permits any subset size. Both restrictions are subsets of Vote, not of each other.
- All five classes include the always-external anchor. *Feasible OR* counts **nonempty** subsets only. When that count is 0, the OR minimum of 40 is the always-external anchor, **not** the performance of a working check.

| Study | Model | Cap | Any | Monotone | Vote | ≤2 | OR | Feasible OR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Packaging | 4B | 0% | 14 | 19 | 19 | 20 | 32 | 1 |
| Packaging | 4B | 5% | 13 | 17 | 17 | 17 | 17 | 7 |
| Packaging | 4B | 10% | 7 | 7 | 7 | 8 | 7 | 39 |
| Packaging, task retained | 4B | 0% | 21 | 32 | 32 | 32 | 32 | 1 |
| Packaging, task retained | 4B | 5% | 17 | 17 | 17 | 17 | 17 | 7 |
| Packaging, task retained | 4B | 10% | 17 | 17 | 17 | 17 | 17 | 15 |
| Packaging | 8B | 0% | 33 | 40 | 40 | 40 | 40 | 0 |
| Packaging | 8B | 5% | 3 | 4 | 5 | 5 | 40 | 0 |
| Packaging | 8B | 10% | 0 | 1 | 1 | 2 | 2 | 1 |
| Packaging, task retained | 8B | 0% | 38 | 40 | 40 | 40 | 40 | 0 |
| Packaging, task retained | 8B | 5% | 34 | 40 | 40 | 40 | 40 | 0 |
| Packaging, task retained | 8B | 10% | 5 | 8 | 8 | 8 | 40 | 0 |
| Placement | 4B | 0% | 13 | 24 | 24 | 24 | 24 | 7 |
| Placement | 4B | 5% | 12 | 16 | 16 | 16 | 16 | 127 |
| Placement | 4B | 10% | 12 | 12 | 12 | 13 | 12 | 1023 |

**Why the 8B packaging OR result is so different from a vote.** In B, the eight single checks retain 7, 4, 6, 3, 4, 6, 5 and 6 allowed documents, respectively. The union of any nonempty subset retains at least three, already above the 5% cap of one. A vote can require agreement rather than taking a union. But a vote can also reverse the full check's local decision. It should not be treated as an add-on safety check.

**How the optima were computed.** The unrestricted single-budget curve is a 0/1 knapsack over signatures. For monotone rules, consider any set `S` of allowed signatures that may be retained. A prohibited signature `p` can be retained only if every observed allowed bitwise superset of `p` belongs to `S`. Conversely, retain every such `p` and all its supersets. This is monotone and costs at most the allowed multiplicities in `S` in each cohort. Any feasible monotone rule is covered by taking its actual retained allowed signatures as `S`. The [analyzer](../../eval/analyze_signatures.py) enumerates these subsets with a subset-sum transform; for unrestricted joint caps only identical signatures are forced. It rejects more than 16 distinct relevant allowed patterns rather than approximating. Votes and OR subsets are enumerated directly. Single-budget OR curves also include always-local at the full budget.

## Four checks, with the full request always available

The eight-view and four-view rows above differ in both task coverage and number of inputs. To control the latter, we took all `C(7,3) = 35` four-view sets containing `111` for each model. For each set we computed the best monotone rule at the two 5% caps. The full decision is **available**, not necessarily decisive. Four available decisions do not imply equal token counts, runtime or that a rule uses all four.

![At the 5% cap, the all-task four-view set has 17 minimum misses on 4B and 40 on 8B. Replacing one task-bearing view yields 17–22 on 4B and 4–10 on 8B. Full counts below.](decision_signatures.svg)

**Figure data.** Each entry is `miss count × number of four-view sets`. The sets reuse the same 99 documents; marks are not independent trials. The columns count views without the task prefix, not requests without a task. This figure is from **packaging only**.

| Views without task prefix | Sets per model | Qwen3-4B | Qwen3-8B |
|---:|---:|---|---|
| 0 | 1 | 17 × 1 | 40 × 1 |
| 1 | 12 | 17 × 8; 21 × 2; 22 × 2 | 4 × 1; 5 × 3; 6 × 1; 7 × 1; 9 × 4; 10 × 2 |
| 2 | 18 | 17 × 6; 21 × 2; 22 × 4; 28 × 6 | 5 × 5; 6 × 3; 7 × 2; 9 × 5; 10 × 2; 40 × 1 |
| 3 | 4 | 32 × 4 | 10 × 4 |

**The 40 is a constraint effect.** In 8B packaging B, three allowed documents are local on all four task-bearing views: two have eight-bit signature `00001111` and one `11111111`. Every monotone rule that ever returns local must do so on the all-ones input. With at most one false local allowed in B, only the always-external rule fits these four views. This is **not** a finding that 8B missed all 40 documents on its original check; that check missed 10 and exceeded the false-local budget. At a 10% cap three false locals are permitted in B, and the four-view monotone minimum becomes eight misses.

Any one replacement by a task-free view reduces that unanimous-local allowed group from three to one. This explains why the constraint stops forcing a constant decision, not why a particular learned rule would succeed. On 4B none of the twelve one-replacement sets improves the 5% monotone minimum of 17. The contrast is model- and budget-dependent.

### Hold the vote fixed as well

Start with `100`, `101`, `110`, `111`. Change just the task bit in one of the first three views, retaining its delimiters and format setting. A vote keeps a document local at `k` or more local decisions. Here the rule does **not** optimize under a cap. Each entry is **misses / false locals** out of 40 / 59. See `matched_votes` for every per-cohort count and both directions of paired change.

| Model | Replacement | k = 1 | k = 2 | k = 3 | k = 4 |
|---|---|---:|---:|---:|---:|
| 4B | None | 17 / 2 | 20 / 1 | 28 / 1 | 32 / 0 |
| 4B | `100 → 000` | 8 / 4 | 19 / 1 | 29 / 0 | 32 / 0 |
| 4B | `101 → 001` | 9 / 6 | 17 / 1 | 22 / 0 | 33 / 0 |
| 4B | `110 → 010` | 9 / 6 | 22 / 1 | 28 / 1 | 32 / 0 |
| 8B | None | 3 / 11 | 6 / 7 | 8 / 4 | 10 / 3 |
| 8B | `100 → 000` | 0 / 15 | 4 / 6 | 9 / 5 | 10 / 1 |
| 8B | `101 → 001` | 0 / 14 | 3 / 5 | 7 / 3 | 10 / 1 |
| 8B | `110 → 010` | 0 / 14 | 5 / 7 | 9 / 4 | 10 / 1 |

For example, at `k=2`, swapping `101 → 001` on 8B removes three misses and two false locals, adding neither. But its five false locals are all in B, and single checks `001` (1 / 5) and `011` (2 / 4) each do at least as well on both pooled errors and strictly better on one. On 4B the same four-check vote exactly reproduces the single `110` decision on all 99 documents. A gain over a weak four-check baseline does not establish a benefit over one check. The task-free single checks are diagnostics, not safe substitutes for reading the entire request.

## Can a second check preserve every original local decision?

Here the full check has a veto. An **anchored OR** keeps the request local if the original check or any selected extra check says local. It cannot reduce false locals. Entries are in-sample **misses / false locals** with both cohort caps enforced. Choices minimize misses, then false locals, then number of views and finally the subset's numeric mask. *Any extras* includes using no extra check. *Infeasible* means that even the original check exceeds a cap; this is different from missing observations or zero errors.

| Study | Model | Cap | Feasible subsets | At most one extra | Any extras |
|---|---|---:|---:|---:|---:|
| Packaging | 4B | 0% | 1 | 32 / 0 | 32 / 0 |
| Packaging | 4B | 5% | 4 | 17 / 1 | 17 / 1 |
| Packaging | 4B | 10% | 20 | 11 / 3 | 7 / 5 |
| Packaging | 8B | 0%, 5%, 10% | 0 at each | Infeasible | Infeasible |
| Placement | 4B | 0% | 4 | 24 / 0 | 24 / 0 |
| Placement | 4B | 5% | 64 | 17 / 1 | 16 / 1 |
| Placement | 4B | 10% | 512 | 17 / 1 | 12 / 3 |

The 8B full packaging check already retains 6 of 39 allowed B documents. Even the largest cap here permits only three. **Any** rule preserving those six local outcomes fails these caps, not just the enumerated OR rules. For the complete 4B rows where a single extra view was selected, that view alone matched the anchored pair document by document: `110` and `000` in packaging, `0PJ` and `1--` in placement. This empirical overlap does not guarantee that dropping the original check would preserve future decisions.

## Choosing on A and replaying on B

This separate simulation considers OR subsets without requiring the full check. It chooses on A only: minimize misses within the cap, then false locals, then subset size and numeric mask (first listed view is the least significant bit). A tie includes **all** subsets tied on both error counts, before the final two tie-breakers. B never selects the representative. Both cohorts had already been inspected, so this is not independent validation. Subsets can make identical predictions and are not independent observations.

| Study | Model | Cap | A-selected views | A (M / F) | B (M / F) | B false locals over ties | Ties meeting B cap |
|---|---|---:|---|---:|---:|---:|---:|
| Packaging | 4B | 0% | `110` | 9 / 0 | 8 / 1 | 1–2 | 0 / 8 |
| Packaging | 4B | 5% | `000`, `100` | 5 / 1 | 3 / 4 | 3–5 | 0 / 24 |
| Packaging | 4B | 10% | `000`, `001` | 4 / 2 | 5 / 2 | 2–6 | 8 / 64 |
| Packaging | 8B | 0% | `111` | 6 / 0 | 4 / 6 | 6 | 0 / 1 |
| Packaging | 8B | 5% | `000` | 1 / 1 | 0 / 7 | 3–11 | 0 / 32 |
| Packaging | 8B | 10% | `000`, `101` | 0 / 2 | 0 / 11 | 7–12 | 0 / 60 |
| Placement | 4B | 0% | `0--`, `0PC` | 7 / 0 | 7 / 3 | 3 | 0 / 448 |
| Placement | 4B | 5% | `0--`, `0PC` | 7 / 0 | 7 / 3 | 3 | 0 / 448 |
| Placement | 4B | 10% | `0--`, `0PC` | 7 / 0 | 7 / 3 | 3 | 448 / 448 |

The 4B placement example illustrates the sensitivity to denominators. The same three allowed B documents retained by each A-optimal subset count as 3/39 (7.7%), above 5% but below 10%. The transfer table alone cannot distinguish selection failure from an infeasible rule family; the joint-cap calculation can.

## Reproduction and implications

```bash
python -I -B eval/analyze_signatures.py
python -I -B eval/plot_signatures.py | cmp - docs/results/decision_signatures.svg
```

The [analysis](../../eval/analyze_signatures.py) and [figure generator](../../eval/plot_signatures.py) use the Python standard library and the SHA-256-pinned [packaging counts](packaging_counts/) and [placement counts](placement_counts.json). [Tests](../../tests/test_signatures.py) compare the optimizer with exhaustive Boolean truth tables on small problems and all 168 monotone functions of four inputs on the 70 plotted panels. The full numerical output includes breakpoints at every change in the minimum, all tied-subset frequencies and individual panel results. See the [field definitions](../../eval/README.md#多次检查的判定组合).

These bounds apply only to deterministic rules on the recorded bits, with one mapping per study and model, not to a new checker with evidence from the task or policy. The data cannot establish that a presentation edit preserves policy meaning, that a new document will have a familiar signature, or that a budget holds in production. We did not measure actual costs of combined inference. The models are from one family.

The next useful comparison is a checker that receives additional policy-relevant evidence versus a strong single check and a cost-matched repeat. Include both cases where presentation should leave the decision unchanged and cases where changing a task fact should reverse it. Blindly adjudicate both variants, separate selection from evaluation by source family, preserve invalid outcomes, and report both error classes. A rule that simply stops reading task context should fail the latter test.
