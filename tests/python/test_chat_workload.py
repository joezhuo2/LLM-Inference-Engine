import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import chat_workload as cw  # noqa: E402
import compare  # noqa: E402


def encode(text):
    return [1] * len(text)


class ChatWorkload(unittest.TestCase):
    def test_keeps_the_first_question_and_answer(self):
        def turns(*who):
            return {"conversations": [{"from": w, "value": f"{w}{i}"} for i, w in enumerate(who)]}
        data = [turns("human", "gpt", "human"), turns("gpt", "human"), turns("human"), {"conversations": []}]
        self.assertEqual(cw.first_exchanges(data), [("human0", "gpt1")])

    def test_drops_lengths_that_do_not_fit_and_never_repeats(self):
        good = [("q" * n, "a" * 10) for n in (4, 100, 1024)]
        bad = [("q" * 3, "a" * 10), ("q" * 1025, "a" * 10), ("q" * 10, "a" * 3), ("q" * 1000, "a" * 1041)]
        requests = cw.make_workload(good + bad, encode, encode, 3, 5.0, 7)
        self.assertEqual(sorted(len(r["prompt"]) for r in requests), [4, 100, 1024])
        self.assertEqual([r["id"] for r in requests], [0, 1, 2])
        self.assertEqual(requests[0]["arrival"], 0.0)
        self.assertLess(requests[1]["arrival"], requests[2]["arrival"])
        with self.assertRaises(ValueError):
            cw.make_workload(good + bad, encode, encode, 4, 5.0, 7)

    def test_a_changed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sharegpt.json"
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "sha256"):
                cw.load(path)


class Business(unittest.TestCase):
    def test_slo_counts_both_limits(self):
        metrics = [{"ttft_s": t, "tpot_s": p} for t, p in ((0.1, 0.010), (0.1, 0.030), (0.6, 0.010), (0.1, float("nan")))]
        fields = compare.slo_fields(metrics, 2.0)
        self.assertEqual(fields, {"attainment": 0.5, "attainment_loose": 0.75, "goodput": 1.0})

    def test_cost_uses_the_fastest_rate_inside_the_target(self):
        compare.self_check()


if __name__ == "__main__":
    unittest.main()
