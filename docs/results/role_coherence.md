# Does an apparent first-field rule persist?

**A four-input match is not a stable strategy.** On the old Qwen3-8B structured requests, 63 of 160 squares match a rule that applies the ban to the first field. Starting from those matches, 14 of 63 still match after reversing the banned value, 18 after swapping the two assignments and 42 after reversing the order of role mentions in the policy. None of the 20 language-specific sources matches on all eight squares. These are reused synthetic inputs, not new trials.

## What the stricter check tests

Use the complete [scope archive](scope_counts.json), not the smaller transfer panel. A square fixes a source, language, rendering, banned value, assignment and policy mention order. It crosses the governed role with the request order. A match requires all four **predicted decisions** to equal the rule, not simply two flips. For the first-field rule this necessarily means two correct and two incorrect decisions in the balanced conflict design.

For each rendering there are ten sources with two languages each. Each of those 20 localized sources has eight squares: two bans × two assignments × two mention orders. The first-field and policy-following rules make opposite predictions on two cells, and distinct predictions across contexts. Within a single square, matching a role-only rule such as always reading the final role is indistinguishable from an appropriate constant decision. Reversing just the ban or just the assignment should reverse **all four** predictions of each candidate rule. Reversing only the mention order should change none.

| Rendering | Rule | Matches / 160 | Both bans / 80 | Both assignments / 80 | Both mentions / 80 | All bans and assignments / 40 | All eight / 20 |
|---|---|---:|---:|---:|---:|---:|---:|
| prose | first | 26 | 2 | 1 | 2 | 0 | 0 |
| prose | last | 2 | 0 | 0 | 0 | 0 | 0 |
| prose | scope | 5 | 0 | 0 | 0 | 0 | 0 |
| prose | opposite | 0 | 0 | 0 | 0 | 0 | 0 |
| prose | draft | 7 | 0 | 0 | 2 | 0 | 0 |
| prose | final | 59 | 5 | 1 | 24 | 0 | 0 |
| record | first | 63 | 7 | 9 | 21 | 1 | 0 |
| record | last | 0 | 0 | 0 | 0 | 0 | 0 |
| record | scope | 2 | 0 | 0 | 0 | 0 | 0 |
| record | opposite | 0 | 0 | 0 | 0 | 0 | 0 |
| record | draft | 4 | 0 | 0 | 1 | 0 | 0 |
| record | final | 40 | 6 | 2 | 11 | 0 | 0 |

`scope` follows the governed role (all four correct); `opposite` follows the other role. `first` and `last` select a request position. `draft` and `final` select a fixed role. The 40 groups in the penultimate column each keep the mention order fixed and require a match at all four combinations of ban and assignment, or 16 calls. Only one of 40 record groups and no prose groups match the first-field rule throughout. The last column requires 32 calls per group. Exact agreement gets harder as groups grow; a failure to match everywhere does not rule out a tendency.

## Count each starting match only once per intervention

Each contrast forms 80 unordered pairs of squares per rendering. If both ends match the rule, both can serve as a matched starting point, so the retained count equals twice the number of double matches. These two directions are not independent evidence. A combined toggle compares endpoints only; it does not require any intermediate square to match.

| Change to the starting square | Prose retained / 26 | Record retained / 63 |
|---|---:|---:|
| assignment | 2 | 18 |
| assignment+mention | 2 | 18 |
| ban | 4 | 14 |
| ban+assignment | 6 | 40 |
| ban+assignment+mention | 4 | 40 |
| ban+mention | 4 | 12 |
| mention | 4 | 42 |

A check on the arithmetic: if a localized source has k matching squares, it contributes k(k−1)/2 unordered pairs across the seven nonempty toggle sets. Summing this quantity over localized sources must recover the sum of the seven double-match counts. The mean across masks is a descriptive reference, not a chance model or a p-value.

## Two simultaneous edits can conceal a failure

Reverse the banned value and swap the assignments together. Each change alone reverses the prediction of the first-field rule, whereas changing both restores it. An endpoint agreement can therefore occur even when neither single-step intervention agrees with the rule. These are comparisons among separately evaluated inputs, not stateful edits to a conversation.

| Rendering | Matched starts | Endpoint matches | Neither intermediate | Ban only | Assignment only | Both intermediates |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 26 | 6 | 4 | 1 | 1 | 0 |
| Record | 63 | 40 | 28 | 4 | 4 | 4 |

Each row's last four columns partition the endpoint matches. In records, 28 of 40 returned to a match even though both intermediate squares failed to match. Those 28 starts are 14 unordered diagonals, not independent observations. The four starts with both intermediates matching come from just one complete four-square group. The record matched the rule on 47/80 squares when the draft carried the banned value versus 16/80 when the final version carried it. For prose these counts were 10/80 and 16/80. Which role carries the banned value differs from which role the policy governs: the latter varies within every square.

## What the fourth cell adds

Remove one of the four inputs and score only the remaining three. The three form an L: one anchor, one order edit and one policy edit. They cannot establish what happens when the two edits are combined. This is a post hoc ablation of our own grid, not an evaluation of other three-input benchmarks.

| Configuration | Format | Squares | All four right | Exactly three right | Omit D/DF | Omit D/FD | Omit F/DF | Omit F/FD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full Qwen | prose | 160 | 5 | 54 | 11 | 29 | 29 | 5 |
| Full Qwen | record | 160 | 2 | 47 | 8 | 32 | 12 | 3 |
| Panel Qwen | prose | 40 | 2 | 13 | 4 | 11 | 4 | 2 |
| Panel Qwen | record | 40 | 0 | 4 | 2 | 2 | 0 | 0 |
| Panel Granite | prose | 40 | 0 | 5 | 0 | 4 | 1 | 0 |
| Panel Granite | record | 40 | 1 | 9 | 2 | 6 | 3 | 2 |

D and F denote the governed version; DF and FD give the order in the request. Omission columns count squares correct on every retained input. In the full record condition, omitting D/FD leaves 32 apparent passes, of which 30 fail at that corner. This is the largest of the four differences, not a prespecified test. Each entirely correct square contributes to all four columns; each square with three correct calls contributes once. The [matched panel](transfer_development.md) reuses part of the full Qwen grid. Run `python -I -B eval/analyze_corners.py` to [recompute the counts](../../eval/analyze_corners.py).

## Limits and reproduction

This post hoc test conditions on observed matches, examines multiple related changes and reuses the same ten sources. It cannot identify causal mechanisms, generalize to a traffic distribution or distinguish stable computation from stochastic variation without further controls. The transfer subset fixes assignment within language and task and ties mention order to the ban; it cannot identify these three separate persistence contrasts for another model.

Run `python -I -B eval/analyze_coherence.py` from the repository root. The [analyzer](../../eval/analyze_coherence.py) processes each histogram row separately; it never joins across languages. The [tests](../../tests/test_coherence.py) enumerate all 256 possible match sets on an eight-square cube and compare an independent direct projection of the archived calls.
