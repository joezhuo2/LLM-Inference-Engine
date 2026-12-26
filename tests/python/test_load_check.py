import argparse
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import load_check as lc  # noqa: E402


def result(attainment, tpot=0.010, power=60.0):
    return {"attainment": attainment, "ttft_s_p50": 0.05, "ttft_s_p99": 0.2, "tpot_s_p50": tpot, "tpot_s_p99": tpot,
            "output_throughput": 1000.0, "gpu_power_w": power}


class Targets(unittest.TestCase):
    def test_reads_an_engine_binary_or_a_server_name(self):
        with tempfile.NamedTemporaryFile() as binary:
            target = lc.parse_target(f"before={binary.name}")
        self.assertEqual((target["name"], target["system"]), ("before", "engine"))
        self.assertEqual(lc.parse_target("vllm")["system"], "vllm")

    def test_refuses_a_missing_binary_and_an_unknown_name(self):
        for text in ("before=/no/such/engine", "=", "llama"):
            with self.assertRaises(argparse.ArgumentTypeError):
                lc.parse_target(text)

    def test_the_order_turns_around_at_every_rate(self):
        self.assertEqual(lc.schedule(["a", "b"], [2, 4, 6]), [(2, "a"), (2, "b"), (4, "b"), (4, "a"), (6, "a"), (6, "b")])


class Table(unittest.TestCase):
    def test_shows_before_after_and_the_change(self):
        text = lc.table({"10": {"a": result(0.5), "b": result(0.9)}, "4": {"a": result(1.0, 0.020), "b": result(1.0, 0.015)}},
                        ["a", "b"])
        rows = text.splitlines()
        self.assertTrue(rows[2].startswith("| 4 | 100% → 100% |"))
        self.assertIn("20.0 → 15.0 (-25%)", rows[2])
        self.assertTrue(rows[3].startswith("| 10 | 50% → 90% |"))

    def test_a_missing_power_reading_is_not_a_crash(self):
        self.assertIn("n/a → 60", lc.table({"2": {"a": result(1.0, power=None), "b": result(1.0)}}, ["a", "b"]))


class Limit(unittest.TestCase):
    def test_the_limit_ends_at_the_first_rate_that_fails(self):
        results = {q: {"v": result(a)} for q, a in (("10", 0.96), ("12", 0.91), ("14", 0.60), ("16", 0.92))}
        self.assertEqual(lc.limit_of(results, "v"), "12")
        self.assertIsNone(lc.limit_of({"2": {"v": result(0.1)}}, "v"))


if __name__ == "__main__":
    unittest.main()
