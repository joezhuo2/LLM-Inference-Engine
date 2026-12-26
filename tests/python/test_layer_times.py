import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import layer_times as lt  # noqa: E402
import profile_report as pr  # noqa: E402


def capture(steps):
    ranges, kernels, t = [], [], 0
    for kind, layers in steps:
        begin = t
        for layer, ops in enumerate(layers):
            layer_begin = t
            for op, us in ops:
                ranges.append((t, t + 9, 1, op))
                kernels.append({"start": t * 1000, "end": t * 1000 + us * 1000, "name": op, "launch": t + 5, "tid": 1})
                t += 10
            ranges.append((layer_begin, t - 1, 1, f"layer {layer}"))
        ranges.append((begin, t, 1, kind))
        t += 100
    return lt.step_times(pr.attribute(kernels, ranges))


def recorded(kind, rows):
    return {"kind": kind, "seqs": list(range(rows))}


class LayerTimes(unittest.TestCase):
    def test_medians_per_layer_and_batch_size(self):
        decode = [("forward_decode", [[("qkv", us)], [("qkv", us + 1), ("add2", 3)]]) for us in (10, 20, 60, 40)]
        steps = capture([("forward_prefill", [[("qkv", 200)], [("qkv", 210)]])] + decode)
        out = lt.layer_times(steps, [recorded("prefill", 2)] + [recorded("decode", 2)] * 3 + [recorded("decode", 1)])
        self.assertEqual(out["decode"]["2"], {"steps": 3, "us": {"qkv": [20, 21], "add2": [3]}})
        self.assertEqual(out["decode"]["1"]["us"]["qkv"], [40, 41])
        self.assertEqual(out["prefill"]["us"]["qkv"], [200, 210])

    def test_a_trace_of_another_run_is_refused(self):
        steps = capture([("forward_decode", [[("qkv", 1)]])])
        with self.assertRaisesRegex(ValueError, "not the same run"):
            lt.layer_times(steps, [recorded("decode", 1)] * 2)
        with self.assertRaisesRegex(ValueError, "step 0 is decode"):
            lt.layer_times(steps, [recorded("prefill", 1)])


if __name__ == "__main__":
    unittest.main()
