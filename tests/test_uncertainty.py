import unittest
from types import SimpleNamespace

from eval.uncertainty import clopper_pearson, paired_bootstrap, paired_document_misses, rows_from_safe_summary


def test_exact_document_mcnemar_counts_only_discordant_pairs():
    cases = [{'violates': False}] * 10

    def row(misses):
        return SimpleNamespace(labels=3, missed=misses, route='api', error=False,
                               prohibited=False, content_checked=False)

    # Seven clear, one regresses, one retains a miss, one stays clear.
    a = [row(2)] * 7 + [row(0), row(2), row(0)]
    b = [row(0)] * 7 + [row(1), row(1), row(0)]
    expected = {'cleared': 7, 'introduced': 1, 'both_with_misses': 1,
                'both_clear': 1, 'mcnemar_exact_p': 18 / 256}
    assert paired_document_misses(cases, a, b) == expected
    assert paired_document_misses(cases, b, a) == dict(expected, cleared=1, introduced=7)
    assert paired_document_misses(cases, a, a)['mcnemar_exact_p'] == 1


class BootstrapTests(unittest.TestCase):
    def test_paired_document_bootstrap_is_deterministic_and_bounded(self):
        cases = [
            {"domain": "finance", "lang": lang, "violates": label}
            for lang in ("cn", "en") for label in (False, True) for _ in range(5)
        ]
        first = [SimpleNamespace(labels=2, missed=0, seconds=0.1, overmasked=0,
                                 prohibited=case["violates"], route="api", uncertain=False,
                                 reviewed=False, error=False, unparsed=False,
                                 content_checked=True) for case in cases]
        second = [SimpleNamespace(labels=2, missed=int(i % 3 == 0), seconds=0.2,
                                  overmasked=int(i % 4 == 0), prohibited=case["violates"],
                                  route="local" if i % 4 == 0 else "api", uncertain=False,
                                  reviewed=False, error=False, unparsed=False,
                                  content_checked=True) for i, case in enumerate(cases)]
        a = paired_bootstrap(cases, first, second, draws=1200, seed=99)
        b = paired_bootstrap(cases, first, second, draws=1200, seed=99)
        self.assertEqual(a, b)
        self.assertEqual(a["documents"], 20)
        self.assertEqual(a["strata"], 4)
        for lane in ("first", "second", "second_minus_first"):
            for value in a[lane].values():
                self.assertEqual(len(value["ci95"]), 2)
                self.assertLessEqual(value["ci95"][0], value["ci95"][1])

    def test_safe_document_vectors_roundtrip_without_raw_text(self):
        records = []
        for domain in ("finance", "healthcare"):
            for lang in ("cn", "en"):
                for prohibited in (False, True):
                    for split in ("dev", "hard_dev"):
                        records.append({
                            "position": len(records),
                            "domain": domain, "split": split, "lang": lang,
                            "prohibited": prohibited, "labels": 2,
                            "missed_by_type": {"PERSON": 1}, "missed": 1,
                            "overmasked": 0, "seconds": .25, "route": "local",
                            "content_checked": True, "uncertain": False,
                            "reviewed": False, "unparsed": False, "error": False,
                        })
        cases, rows = rows_from_safe_summary(records)
        stats = paired_bootstrap(cases, rows, rows, draws=1200, seed=3)
        self.assertEqual(stats["documents"], 16)
        self.assertEqual(stats["minimum_documents_per_stratum"], 2)
        self.assertEqual(len(stats["split_counts_per_stratum"]), 8)
        self.assertEqual(stats["first"]["label_miss_rate"]["estimate"], .5)
        with self.assertRaises(ValueError):
            rows_from_safe_summary([{"prohibited": True}])

    def test_bootstrap_rejects_single_document_strata(self):
        case = [{"domain": "finance", "lang": "en", "violates": True}]
        row = SimpleNamespace(labels=1, missed=0, seconds=.1, overmasked=0,
                              prohibited=True, route="local", uncertain=False,
                              reviewed=False, error=False, unparsed=False,
                              content_checked=True)
        with self.assertRaisesRegex(ValueError, "at least two documents"):
            paired_bootstrap(case, [row], [row], draws=100)

    def test_exact_interval_keeps_nonzero_risk_at_zero_observed_events(self):
        low, high = clopper_pearson(0, 20)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)
        self.assertAlmostEqual(high, 0.16843, places=4)
        self.assertEqual(clopper_pearson(20, 20)[1], 1.0)

    def test_bootstrap_rejects_unpaired_lengths(self):
        case = [{"domain": "finance", "lang": "en", "violates": True}]
        row = SimpleNamespace(labels=1, missed=0, seconds=.1, overmasked=0,
                              prohibited=True, route="local", uncertain=False,
                              reviewed=False, error=False, unparsed=False,
                              content_checked=True)
        with self.assertRaises(ValueError):
            paired_bootstrap(case, [row], [], draws=100)

    def test_zero_candidate_draws_are_reported_as_undefined(self):
        cases, rows = [], []
        for domain in ("finance", "legal"):
            for lang in ("cn", "en"):
                for prohibited in (False, True):
                    for route in ("api", "local"):
                        cases.append({"domain": domain, "lang": lang, "violates": prohibited})
                        rows.append(SimpleNamespace(
                            labels=1, missed=0, seconds=.1, overmasked=0,
                            prohibited=prohibited,
                            route=("api" if domain == "finance" and lang == "cn" and not prohibited and route == "api" else "local"),
                            uncertain=False, reviewed=False, error=False, unparsed=False,
                            content_checked=True))
        result = paired_bootstrap(cases, rows, rows, draws=5000, seed=4)
        self.assertGreater(result["undefined_draws"]["external_any_issue_rate"], 0)
        self.assertNotIn("external_any_issue_rate", result["first"])

    def test_safe_vectors_reject_coercion_and_invalid_counts(self):
        record = {
            "position": 0, "domain": "finance", "split": "dev", "lang": "en",
            "prohibited": "false", "labels": 2, "missed": 0, "missed_by_type": {},
            "overmasked": 0, "seconds": .1, "route": "api", "content_checked": False,
            "uncertain": False, "reviewed": False, "unparsed": False, "error": False,
        }
        with self.assertRaisesRegex(ValueError, "invalid document flags"):
            rows_from_safe_summary([record])
        record["prohibited"] = False
        record["labels"] = 2.5
        with self.assertRaisesRegex(ValueError, "count vector"):
            rows_from_safe_summary([record])
        record["labels"] = 2
        record["seconds"] = float("nan")
        with self.assertRaisesRegex(ValueError, "duration"):
            rows_from_safe_summary([record])


if __name__ == "__main__":
    unittest.main()
