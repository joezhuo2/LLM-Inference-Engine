import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import soak  # noqa: E402


def finished(arrival, ttft, burst=False):
    return {"outcome": "finished", "arrival_s": arrival, "ttft_s": ttft, "tpot_s": 0.01, "burst": burst}


def at(time_s, rss, **over):
    return {"time_s": time_s, "rss_mib": rss, "gpu_mib": 6000.0, "waiting": 0, "running": 0, "finished_total": 3,
            "cancelled_total": 1, "rejected_total": 1, "preemptions_total": 0, "output_total": 90,
            "blocks_total": 100, "blocks_free": 99, **over}


class Soak(unittest.TestCase):
    def test_plan_marks_about_one_in_nine_to_leave(self):
        kinds = [r["kind"] for r in soak.plan([{"max_new_tokens": 50} for _ in range(4000)], 3)]
        self.assertAlmostEqual(kinds.count("quit") / 4000, 0.10, delta=0.02)
        self.assertAlmostEqual(kinds.count("silent") / 4000, 0.01, delta=0.005)

    def test_windows_leave_bursts_out(self):
        rows = soak.windows([finished(1, 0.1), finished(2, 0.3), finished(2, 9.0, True), finished(61, 0.2)], 60)
        self.assertEqual([(w["from_s"], w["requests"]) for w in rows], [(0, 2), (60, 1)])
        self.assertAlmostEqual(rows[0]["ttft_s_p50"], 0.2)

    def test_a_clean_run_is_healthy_and_a_leftover_or_error_is_not(self):
        results = [finished(1, 0.1), {"outcome": "rejected", "retry_after": "1", "arrival_s": 2, "burst": True}]
        samples = [at(0, 500), at(700, 900), at(4000, 905)]
        s = soak.summarize(results, samples, 600)
        self.assertTrue(soak.healthy(s))
        self.assertEqual(s["rss_mib"], {"settled": 900, "last": 905, "max": 905})
        self.assertFalse(soak.healthy(soak.summarize(results, samples[:-1] + [at(4000, 905, blocks_free=98)], 600)))
        self.assertFalse(soak.healthy(soak.summarize(results + [{"outcome": "error", "error": "x", "arrival_s": 1,
                                                                 "burst": False}], samples, 600)))
        self.assertFalse(soak.healthy(soak.summarize([{**results[1], "retry_after": None}], samples, 600)))


if __name__ == "__main__":
    unittest.main()
