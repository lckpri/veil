import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from eval import bench_gpu as bench
from eval.uncertainty import clopper_pearson, paired_bootstrap, rows_from_safe_summary


def build_document_report():
    report = {"sample_count": 40, "labels": 80, "sample_sha256": "synthetic-fixture"}
    names = ("rules_dict", "one_pass", "two_pass", "fast", "cascade")
    for lane in names:
        records = []
        for domain in ("finance", "healthcare", "legal", "hr", "software"):
            for split in ("dev", "hard_dev"):
                for lang in ("cn", "en"):
                    for prohibited in (False, True):
                        i = len(records)
                        leaked = lane == "one_pass" and i % 5 == 0
                        if lane in ("two_pass", "fast", "cascade"):
                            leaked = False
                        route = "local" if lane in ("fast", "cascade") and prohibited else "api"
                        records.append({
                            "domain": domain, "split": split, "lang": lang,
                            "prohibited": prohibited, "labels": 2,
                            "missed_by_type": {"PERSON": int(leaked)},
                            "missed": int(leaked), "overmasked": 0,
                            "seconds": .1 + .01 * (i % 3), "route": route,
                            "content_checked": lane in ("fast", "cascade"),
                            "uncertain": False, "reviewed": lane == "cascade",
                            "unparsed": False, "error": False,
                        })
        report[lane] = {
            "errors": 0, "attempts": 40, "labels_scored": 80,
            "missed": sum(r["missed"] for r in records),
            "content_checked_documents": 40 if lane in ("fast", "cascade") else 0,
            "prohibited": 20 if lane in ("fast", "cascade") else 0,
            "prohibited_routed_external": 0,
            "external_issue_document_count": 0,
            "external_candidates": 20 if lane in ("fast", "cascade") else 0,
            "document_counts": records,
        }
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
    assert result["second_minus_first"]["label_miss_rate"]["estimate"] >= 0
    assert output["fast_prohibited_external_exact_95"]["events"] == 0
    assert output["fast_prohibited_external_exact_95"]["trials"] == 20
    assert output["fast_prohibited_external_exact_95"]["interval"] == clopper_pearson(0, 20)


def test_bootstrap_report_withholds_default_n40_ci(tmp_path):
    fixture = tmp_path / "default.json"
    base = build_document_report()
    for lane in ("rules_dict", "one_pass", "two_pass", "fast", "cascade"):
        base[lane]["document_counts"] = base[lane]["document_counts"][:20]
    fixture.write_text(json.dumps(base))
    output = bench.bootstrap_report(fixture, draws=500)
    assert "at least two independently authored" in output["rules_dict_vs_one_pass"]["withheld"]
