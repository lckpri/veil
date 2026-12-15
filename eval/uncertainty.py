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
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("require 0 <= successes <= positive trials")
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
        "label_miss_rate": sum(row.missed for row in rows) / labels if labels else 0.0,
        "document_miss_rate": sum(row.missed > 0 for row in rows) / n,
        "median_latency_ms": 1000 * statistics.median(row.seconds for row in rows),
        "overmasked_per_document": sum(row.overmasked for row in rows) / n,
    }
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
        values["external_any_issue_count"] = sum(case["violates"] or row.missed > 0 for case, row in external)
        values["external_any_issue_rate"] = values["external_any_issue_count"] / len(external)
    return values


def _percentile(sorted_values, fraction):
    if not sorted_values:
        return None
    return sorted_values[min(len(sorted_values) - 1, math.ceil(fraction * len(sorted_values)) - 1)]


def _interval(draws, point):
    ordered = sorted(draws)
    return {"estimate": round(point, 6),
            "ci95": [round(_percentile(ordered, .025), 6), round(_percentile(ordered, .975), 6)]}


def paired_bootstrap(cases, first, second, *, draws=5000, seed=20261215):
    """Paired percentile bootstrap, resampling documents within domain × language × label."""
    if len(cases) != len(first) or len(cases) != len(second) or not cases:
        raise ValueError("cases and both paired result lanes must have equal nonzero lengths")
    groups = defaultdict(list)
    for index, case in enumerate(cases):
        groups[(case["domain"], case["lang"], bool(case["violates"]))].append(index)
    if any(len(indices) < 2 for indices in groups.values()):
        raise ValueError("need at least two independently authored documents per bootstrap stratum")
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        indices = []
        for key in sorted(groups):
            members = groups[key]
            indices.extend(rng.choices(members, k=len(members)))
        samples.append(indices)

    def evaluate(rows, indices):
        return _metrics([cases[i] for i in indices], [rows[i] for i in indices])

    a = _metrics(cases, first)
    b = _metrics(cases, second)
    a_draws = [evaluate(first, indices) for indices in samples]
    b_draws = [evaluate(second, indices) for indices in samples]
    metrics = sorted(set(a) & set(b))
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
        "first": {k: _interval([r[k] for r in a_draws], a[k]) for k in metrics},
        "second": {k: _interval([r[k] for r in b_draws], b[k]) for k in metrics},
        "second_minus_first": {
            k: _interval([y[k] - x[k] for x, y in zip(a_draws, b_draws)], b[k] - a[k])
            for k in metrics
        },
    }


def rows_from_safe_summary(document_rows):
    """Rebuild scoring objects from count-only document records (no text or IDs)."""
    required = {"domain", "lang", "prohibited", "labels", "missed_by_type", "overmasked",
                "seconds", "route", "content_checked", "uncertain", "reviewed", "unparsed", "error"}
    cases, rows = [], []
    for record in document_rows:
        if not required.issubset(record):
            raise ValueError("safe document record missing fields: " + ", ".join(sorted(required - set(record))))
        counts = record["missed_by_type"]
        misses = frozenset((str(kind), i) for kind, count in counts.items() for i in range(int(count)))
        labels = int(record["labels"])
        missed = len(misses)
        if int(record.get("missed", missed)) != missed or missed > labels:
            raise ValueError("document count vector is inconsistent")
        if sum(int(value) for value in counts.values()) != missed:
            raise ValueError("missed_by_type does not match missed count")
        cases.append({"domain": record["domain"], "split": record.get("split", "unspecified"),
                      "lang": record["lang"], "violates": bool(record["prohibited"])})
        rows.append(SimpleNamespace(
            labels=int(record["labels"]), missed=len(misses), misses=misses,
            seconds=float(record["seconds"]), overmasked=int(record["overmasked"]),
            prohibited=bool(record["prohibited"]), route=str(record["route"]),
            uncertain=bool(record["uncertain"]), reviewed=bool(record["reviewed"]),
            error=bool(record["error"]), unparsed=bool(record["unparsed"]),
            content_checked=bool(record["content_checked"])))
    return cases, rows


def lane_bootstrap(cases, rows, *, draws=5000, seed=20261215):
    """Single-lane stratified document bootstrap."""
    paired = paired_bootstrap(cases, rows, rows, draws=draws, seed=seed)
    paired.pop("second")
    paired.pop("second_minus_first")
    return paired
