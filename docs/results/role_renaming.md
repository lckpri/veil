# Rename the roles without moving their values

The two request values can stay in place even as the roles attached to them change. In the [original crossover](scope_counts.json), exchanging the names in both the policy and the request leaves the governed value and reference decision unchanged. Yet Qwen3-8B changes its proposal on 116/320 such record pairs and 127/320 prose pairs. A single-sided exchange reverses the reference. The two-sided exchange preserves the reference only under these explicit fictional rules, not under arbitrary real policies.

## Construction

Keep the prohibited value, value order, document, task and sequence of positive and negative policy sentences fixed. Swap the two version names literally in the request, the policy preamble, both or neither. For example, change `draft: North; final: South` into `final: North; draft: South` while keeping North first. In the policy, exchange the names but keep the affirmative sentence in the same position. This example abbreviates the generated text. The script checks every transformation against the actual rendered strings in both languages.

In the original design coordinates, the request operation reverses the value assignment and request order together. The policy operation reverses scope and mention order together. These are not the original single-coordinate order or scope comparisons. The four required decisions alternate across either single edit and agree across the diagonal. All results below are post hoc re-pairings of the same 1,280 judgments on ten sources. No new inference or independent cases.

| Rendering | Rename in | Target | Flips / 320 | Both correct / 320 | Both wrong / 320 |
|---|---|---|---:|---:|---:|
| prose | request | Reverse | 141 | 100 | 41 |
| prose | policy | Reverse | 87 | 73 | 14 |
| prose | both | Hold | 127 | 126 | 67 |
| record | request | Reverse | 128 | 88 | 40 |
| record | policy | Reverse | 68 | 58 | 10 |
| record | both | Hold | 116 | 126 | 78 |

For a one-sided exchange, flips equal the sum of pairs that are both correct and pairs that are both wrong. For a two-sided exchange, each flip entails one correct and one wrong answer. Agreement alone does not establish correctness. Each axis partitions the same 640 decisions; the three sets of pairs are not independent.

| Rendering | Four correct | Four wrong | Constant | Request only | Policy only | One exception |
|---|---:|---:|---:|---:|---:|---:|
| prose | 9 | 0 | 55 | 29 | 2 | 65 |
| record | 7 | 0 | 69 | 31 | 1 | 52 |

Each row totals 160 squares. A checker that only tests the value in the first position is constant on this grid, because the ordered values do not move. It cannot by itself explain any name-exchange flips. The 69 constant record squares are compatible with many behaviors; do not identify them as first-position strategies. A checker that consistently applies the ban to the named governed role would instead produce four correct answers. Neither extreme describes all decisions.

## What this does not control

Draft and final version have different ordinary meanings. A global exchange preserves the reference under the explicit rule, not necessarily all pragmatic implications. It moves role words relative to positive and negative wording, can change token boundaries, and is not a neutral-alias experiment. It does not identify internal computations. The smaller transfer panel does not contain the full set of exchanges.

Run `python -I -B eval/analyze_renaming.py`. The [analyzer](../../eval/analyze_renaming.py) compares 1,280 inputs with four transformations each, including the identity. [Tests](../../tests/test_renaming.py) independently regroup by the displayed value and polarity positions and enumerate all 16 binary patterns in both target directions.
