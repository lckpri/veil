import json
from pathlib import Path
from types import SimpleNamespace

from eval import bench_gpu as bench
from eval.uncertainty import clopper_pearson


def build_document_report():
    report = {"sample_count": 40, "labels": 80, "sample_sha256": "synthetic-fixture"}
    names = ("rules", "rules_dict", "one_pass", "two_pass", "fast", "cascade")
    for lane in names:
        records, rows = [], []
        for domain in ("finance", "healthcare", "legal", "hr", "software"):
            for split in ("dev", "hard_dev"):
                for lang in ("cn", "en"):
                    for prohibited in (False, True):
                        i = len(records)
                        leaked = lane == "one_pass" and i % 5 == 0
                        if lane in ("two_pass", "fast", "cascade"):
                            leaked = False
                        content = lane in ("fast", "cascade")
                        route = "local" if content and prohibited else "api"
                        misses = frozenset({(0, "PERSON")} if leaked else set())
                        row = bench.Measurement(
                            .1 + .01 * (i % 3), 2, misses, 0, prohibited, route,
                            False, lane == "cascade", False, False, content)
                        rows.append(row)
                        records.append({
                            "position": i, "domain": domain, "split": split, "lang": lang,
                            "prohibited": prohibited, "labels": row.labels,
                            "missed_by_type": row.missed_by_type, "missed": row.missed,
                            "overmasked": row.overmasked, "seconds": round(row.seconds, 6),
                            "route": row.route, "content_checked": row.content_checked,
                            "uncertain": row.uncertain, "reviewed": row.reviewed,
                            "unparsed": row.unparsed, "error": row.error,
                        })
        report[lane] = bench.summarize(rows, lane in ("fast", "cascade"))
        report[lane]["document_counts"] = records
    return report


def test_bootstrap_report_cli_is_cpu_only_and_uses_paired_documents(tmp_path, monkeypatch, capsys):
    fixture = tmp_path / "result.json"
    fixture.write_text(json.dumps(build_document_report()))
    monkeypatch.setattr(bench.sys, "argv", ["bench_gpu.py", "--bootstrap-report", str(fixture),
                                              "--bootstrap-draws", "600"])
    monkeypatch.setattr(bench, "Device", lambda *a, **k: (_ for _ in ()).throw(AssertionError("GPU touched")))
    monkeypatch.setattr(bench.local_llm, "_load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("model loaded")))
    bench.main()
    output = json.loads(capsys.readouterr().out)
    result = output["rules_dict_vs_one_pass"]
    assert result["documents"] == 40
    assert result["minimum_documents_per_stratum"] == 2
    assert result["second_minus_first"]["label_miss_rate"]["estimate"] == .1
    assert output["fast_prohibited_external_exact_95"]["events"] == 0
    assert output["fast_prohibited_external_exact_95"]["trials"] == 20
    assert output["fast_prohibited_external_exact_95"]["interval"] == clopper_pearson(0, 20)


def test_report_exact_intervals_use_correct_four_cell_denominators(tmp_path):
    document = build_document_report()
    lane = document["fast"]
    records = lane["document_counts"]
    prohibited = [i for i, row in enumerate(records) if row["prohibited"]]
    for i in prohibited[:18]:
        records[i]["route"] = "api"
    for i in prohibited[18:]:
        records[i]["route"] = "local"
    allowed = [i for i, row in enumerate(records) if not row["prohibited"]]
    for i in allowed[:6]:
        records[i]["missed_by_type"] = {"PERSON": 1}
        records[i]["missed"] = 1
    _, rows = bench.rows_from_safe_summary(records)
    lane.update(bench.summarize(rows, True))
    lane["attempts"] = len(records)
    lane["document_counts"] = records
    assert lane["prohibited_routed_external"] == 18
    assert lane["prohibited_kept_local"] == 2
    assert lane["allowed_routed_external"] == 20
    assert lane["allowed_kept_local"] == 0
    assert lane["external_candidates"] == 38
    report = tmp_path / "report.json"
    report.write_text(json.dumps(document))
    output = bench.bootstrap_report(report, draws=500)
    assert output["fast_prohibited_external_exact_95"]["events"] == 18
    assert output["fast_prohibited_external_exact_95"]["trials"] == 20
    assert output["fast_allowed_local_exact_95"]["events"] == 0
    assert output["fast_allowed_local_exact_95"]["trials"] == 20
    assert output["fast_external_issue_all_checked_exact_95"]["trials"] == 40
    assert output["fast_external_issue_among_candidates_exact_95"]["trials"] == 38
    assert output["fast_external_issue_all_checked_exact_95"]["events"] == 24
    assert output["fast_external_issue_among_candidates_exact_95"]["events"] == 24


def test_bootstrap_report_rejects_truncated_vectors_before_resampling(tmp_path):
    fixture = tmp_path / "truncated.json"
    base = build_document_report()
    base["rules_dict"]["document_counts"] = base["rules_dict"]["document_counts"][:20]
    fixture.write_text(json.dumps(base))
    output = bench.bootstrap_report(fixture, draws=500)
    assert output["rules_dict_vs_one_pass"]["withheld"] == "incomplete document vector"


def test_bootstrap_report_withholds_single_document_strata(tmp_path):
    fixture = tmp_path / "singleton.json"
    base = build_document_report()
    base["sample_count"] = 39
    base["labels"] = 78
    for name in ("rules", "rules_dict", "one_pass", "two_pass", "fast", "cascade"):
        records = base[name]["document_counts"][:-1]
        for i, record in enumerate(records):
            record["position"] = i
        _, rows = bench.rows_from_safe_summary(records)
        content = name in ("fast", "cascade")
        base[name] = bench.summarize(rows, content)
        base[name]["document_counts"] = records
    fixture.write_text(json.dumps(base))
    output = bench.bootstrap_report(fixture, draws=500)
    pair = output['rules_dict_vs_one_pass']
    assert 'at least two documents' in pair['withheld']
    assert 'second_minus_first' not in pair
    assert pair['document_misses']['introduced'] == 8
    assert pair['document_misses']['cleared'] == 0
    assert pair['document_misses']['mcnemar_exact_p'] == 2 / 256


def test_report_validation_rejects_boolean_coercion_and_reordered_positions():
    record = build_document_report()["fast"]["document_counts"][0].copy()
    record["prohibited"] = "false"
    try:
        bench.rows_from_safe_summary([record])
    except ValueError as exc:
        assert "invalid document flags" in str(exc)
    else:
        raise AssertionError("string flags must not be coerced")
    record = build_document_report()["fast"]["document_counts"][0].copy()
    record["position"] = 1
    try:
        bench.rows_from_safe_summary([record])
    except ValueError as exc:
        assert "position mismatch" in str(exc)
    else:
        raise AssertionError("misordered rows must be rejected")


def test_bootstrap_report_marks_missing_comparison_lanes(tmp_path):
    fixture = tmp_path / "single.json"
    report = build_document_report()
    report = {"sample_count": report["sample_count"], "labels": report["labels"],
              "sample_sha256": report["sample_sha256"], "rules": report["rules"]}
    fixture.write_text(json.dumps(report))
    output = bench.bootstrap_report(fixture, draws=500)
    assert output["rules_vs_rules_dict"]["withheld"] == "missing lane: rules_dict"
    assert "invalid_lanes" not in output
