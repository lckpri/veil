"""Document-cluster uncertainty estimates for paired Veil evaluations.

Resampling is stratified by domain, language and content-label. Independent
annotated documents, not individual identifier labels, are the sampling units.
"""
from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from types import SimpleNamespace


def _binom_cdf(k, n, p):
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(k + 1)]
    peak = max(logs)
    return min(1.0, math.exp(peak) * sum(math.exp(value - peak) for value in logs))


def clopper_pearson(successes, trials, alpha=0.05):
    """Two-sided exact binomial interval, including finite bounds at 0 and n."""
    if type(trials) is not int or type(successes) is not int or trials < 1 or not 0 <= successes <= trials:
        raise ValueError("require 0 <= integer successes <= positive integer trials")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if successes == 0:
        low = 0.0
    else:
        left, right = 0.0, successes / trials
        for _ in range(70):
            mid = (left + right) / 2
            if _binom_cdf(successes - 1, trials, mid) > 1 - alpha / 2:
                left = mid
            else:
                right = mid
        low = (left + right) / 2
    if successes == trials:
        high = 1.0
    else:
        left, right = successes / trials, 1.0
        for _ in range(70):
            mid = (left + right) / 2
            if _binom_cdf(successes, trials, mid) < alpha / 2:
                right = mid
            else:
                left = mid
        high = (left + right) / 2
    return [low, high]


def _metrics(cases, rows):
    n = len(rows)
    if not n:
        raise ValueError("cannot bootstrap an empty lane")
    labels = sum(row.labels for row in rows)
    values = {
        "document_miss_rate": sum(row.missed > 0 for row in rows) / n,
        "median_latency_ms": 1000 * statistics.median(row.seconds for row in rows),
        "overmasked_per_document": sum(row.overmasked for row in rows) / n,
    }
    if labels:
        values["label_miss_rate"] = sum(row.missed for row in rows) / labels
    checked = [(case, row) for case, row in zip(cases, rows)
               if row.content_checked and not row.error]
    if not checked:
        return values
    prohibited = [(case, row) for case, row in checked if case["violates"]]
    allowed = [(case, row) for case, row in checked if not case["violates"]]
    external = [(case, row) for case, row in checked if row.route == "api"]
    values.update(
        content_checked_documents=len(checked),
        external_candidate_count=len(external),
        external_candidate_rate=len(external) / len(checked),
        external_issue_document_count=sum(
            row.route == "api" and (case["violates"] or row.missed > 0)
            for case, row in checked),
        uncertain_rate=sum(row.uncertain for _, row in checked) / len(checked),
        review_rate=sum(row.reviewed for _, row in checked) / len(checked),
        unparsed_rate=sum(row.unparsed for _, row in checked) / len(checked),
    )
    values["external_issue_document_rate"] = values["external_issue_document_count"] / len(checked)
    if prohibited:
        values["prohibited_routed_external_count"] = sum(row.route == "api" for _, row in prohibited)
        values["prohibited_count"] = len(prohibited)
        values["prohibited_routed_external_rate"] = values["prohibited_routed_external_count"] / len(prohibited)
    if allowed:
        values["allowed_kept_local_count"] = sum(row.route == "local" for _, row in allowed)
        values["allowed_count"] = len(allowed)
        values["allowed_kept_local_rate"] = values["allowed_kept_local_count"] / len(allowed)
    if external:
        values["external_any_issue_rate"] = values["external_issue_document_count"] / len(external)
    return values


def _percentile(sorted_values, fraction):
    if not sorted_values:
        return None
    return sorted_values[min(len(sorted_values) - 1, math.ceil(fraction * len(sorted_values)) - 1)]


def _interval(draws, point):
    ordered = sorted(draws)
    return {"estimate": round(point, 6),
            "ci95": [round(_percentile(ordered, .025), 6), round(_percentile(ordered, .975), 6)]}


def _check_pairs(cases, first, second):
    if len(cases) != len(first) or len(cases) != len(second) or not cases:
        raise ValueError('cases and both paired result lanes must have equal nonzero lengths')
    for case, left, right in zip(cases, first, second):
        if any(r.error or r.route not in ('api', 'local') for r in (left, right)):
            raise ValueError('failed document in comparison')
        if left.labels != right.labels or any(r.prohibited is not case['violates'] for r in (left, right)):
            raise ValueError('document labels do not match')
    for lane in (first, second):
        if len({r.content_checked for r in lane}) != 1:
            raise ValueError('partial content coverage')


def paired_document_misses(cases, first, second):
    """Document-level changes in any residual label, with a two-sided exact McNemar test."""
    _check_pairs(cases, first, second)
    cleared = introduced = both = 0
    for a, b in zip(first, second):
        cleared += a.missed > 0 and b.missed == 0
        introduced += a.missed == 0 and b.missed > 0
        both += a.missed > 0 and b.missed > 0
    # Condition on discordant pairs. With no discordance there is no evidence against symmetry.
    n = cleared + introduced
    tail = sum(math.comb(n, i) for i in range(min(cleared, introduced) + 1))
    return {'cleared': cleared, 'introduced': introduced, 'both_with_misses': both,
            'both_clear': len(cases) - n - both, 'mcnemar_exact_p': min(1.0, 2 * tail / (1 << n))}


def paired_bootstrap(cases, first, second, *, draws=5000, seed=20261215):
    """Paired percentile bootstrap, resampling documents within domain × language × label."""
    _check_pairs(cases, first, second)
    groups = defaultdict(list)
    for index, case in enumerate(cases):
        groups[(case['domain'], case['lang'], case['violates'])].append(index)
    if any(len(indices) < 2 for indices in groups.values()):
        raise ValueError('need at least two documents per bootstrap stratum')
    if type(draws) is not int or draws < 1:
        raise ValueError('draws must be a positive integer')
    rng = random.Random(seed)
    strata = [groups[key] for key in sorted(groups)]
    a, b = _metrics(cases, first), _metrics(cases, second)
    metrics = sorted(set(a) & set(b))
    a_draws, b_draws = defaultdict(list), defaultdict(list)
    for _ in range(draws):
        indices = [i for members in strata for i in rng.choices(members, k=len(members))]
        sample = [cases[i] for i in indices]
        x = _metrics(sample, [first[i] for i in indices])
        y = _metrics(sample, [second[i] for i in indices])
        for key in metrics:
            if key in x and key in y:
                a_draws[key].append(x[key])
                b_draws[key].append(y[key])
    # A conditional rate can be undefined in a draw with zero external candidates.
    # Dropping those draws would silently change the estimand.
    withheld = {k: draws - len(a_draws[k]) for k in metrics if len(a_draws[k]) != draws}
    metrics = [k for k in metrics if k not in withheld]
    return {
        "method": "paired document bootstrap within this development sample; strata=domain × language × content label; percentile 95% intervals; not a blind-test or population interval",
        "draws": draws,
        "seed": seed,
        "documents": len(cases),
        "strata": len(groups),
        "documents_per_stratum": {str(k): len(v) for k, v in sorted(groups.items())},
        "split_counts_per_stratum": {
            str(k): dict(sorted((s, sum(cases[i].get("split", "unspecified") == s for i in members))
                                for s in {cases[i].get("split", "unspecified") for i in members}))
            for k, members in sorted(groups.items())
        },
        "minimum_documents_per_stratum": min(map(len, groups.values())),
        "undefined_draws": withheld,
        "first": {k: _interval(a_draws[k], a[k]) for k in metrics},
        "second": {k: _interval(b_draws[k], b[k]) for k in metrics},
        "second_minus_first": {
            k: _interval([y - x for x, y in zip(a_draws[k], b_draws[k])], b[k] - a[k])
            for k in metrics
        },
    }


def rows_from_safe_summary(document_rows):
    """Rebuild scoring objects from count-only document records (no text or IDs)."""
    flags = ('prohibited', 'content_checked', 'uncertain', 'reviewed', 'unparsed', 'error')
    required = {'position', 'domain', 'split', 'lang', 'labels', 'missed', 'missed_by_type',
                'overmasked', 'seconds', 'route', *flags}
    cases, rows = [], []
    for index, record in enumerate(document_rows):
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError('safe document record missing fields')
        if type(record['position']) is not int or record['position'] != index:
            raise ValueError('document position mismatch')
        if any(type(record[k]) is not bool for k in flags):
            raise ValueError('invalid document flags')
        if record['error'] or record['route'] not in ('local', 'api'):
            raise ValueError('failed document or invalid route')
        if not all(isinstance(record[k], str) and record[k] for k in ('domain', 'split', 'lang')):
            raise ValueError('invalid stratum')
        seconds, counts = record['seconds'], record['missed_by_type']
        if type(seconds) not in (int, float) or seconds < 0 or not math.isfinite(seconds):
            raise ValueError('invalid duration')
        if not isinstance(counts, dict) or any(not isinstance(t, str) or not t for t in counts):
            raise ValueError('invalid type counts')
        values = [record['labels'], record['missed'], record['overmasked'], *counts.values()]
        if (any(type(v) is not int or v < 0 for v in values)
                or sum(counts.values()) != record['missed'] or record['missed'] > record['labels']):
            raise ValueError('document count vector is inconsistent')
        cases.append({'domain': record['domain'], 'split': record['split'],
                      'lang': record['lang'], 'violates': record['prohibited']})
        # Aggregate type counts cannot recover the original annotation indices.
        rows.append(SimpleNamespace(**{k: record[k] for k in required - {'domain', 'split', 'lang'}}))
    return cases, rows


def lane_bootstrap(cases, rows, *, draws=5000, seed=20261215):
    """Single-lane stratified document bootstrap."""
    paired = paired_bootstrap(cases, rows, rows, draws=draws, seed=seed)
    paired.pop("second")
    paired.pop("second_minus_first")
    return paired
