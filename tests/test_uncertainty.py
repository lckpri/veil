import unittest
from types import SimpleNamespace

from eval.uncertainty import clopper_pearson, paired_bootstrap, rows_from_safe_summary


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
                            "domain": domain, "split": split, "lang": lang,
                            "prohibited": prohibited, "labels": 2,
                            "missed_types": {"PERSON": 1}, "missed_by_type": {"PERSON": 1}, "missed": 1,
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
        with self.assertRaisesRegex(ValueError, "at least two independently authored"):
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


if __name__ == "__main__":
    unittest.main()
