#!/usr/bin/env python3
import argparse
import json
import sqlite3
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import profile_report as pr  # noqa: E402

KINDS = {"forward_decode": "decode", "forward_prefill": "prefill"}


def step_times(kernels):
    steps = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    kinds = {}
    for k in kernels:
        if k["step"] is None or k["op"] not in pr.OPS:
            continue
        steps[k["step"]][k["op"]][k["layer"] or 0] += (k["end"] - k["start"]) / 1e3
        kinds[k["step"]] = KINDS[k["kind"]]
    return [(kinds[window], {op: dict(us) for op, us in steps[window].items()}) for window in sorted(steps)]


def median_times(steps):
    out = {}
    for op in pr.OPS:
        layers = sorted({layer for s in steps for layer in s.get(op, {})})
        if layers:
            out[op] = [round(statistics.median(s[op][layer] for s in steps if layer in s.get(op, {})), 2)
                       for layer in layers]
    return {"steps": len(steps), "us": out}


def layer_times(steps, trace_steps):
    if len(steps) != len(trace_steps):
        raise ValueError(f"the capture has {len(steps)} steps and the trace {len(trace_steps)}: not the same run")
    decode, prefill = defaultdict(list), []
    for i, ((kind, us), recorded) in enumerate(zip(steps, trace_steps)):
        if kind != recorded["kind"]:
            raise ValueError(f"step {i} is {kind} in the capture and {recorded['kind']} in the trace")
        if kind == "decode":
            decode[len(recorded["seqs"])].append(us)
        else:
            prefill.append(us)
    return {"decode": {str(rows): median_times(decode[rows]) for rows in sorted(decode)},
            "prefill": median_times(prefill)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Median GPU time of every op in every layer, by the number of rows, "
                                             "from an nsys capture and the trace of the same `engine bench` run")
    ap.add_argument("capture", type=Path, help=".nsys-rep or .sqlite file of an eager run (no --graphs)")
    ap.add_argument("trace", type=Path, help="the --trace JSON of the same run")
    ap.add_argument("--out", type=Path, default=Path("results/layer_times.json"))
    args = ap.parse_args(argv)

    path = pr.export_sqlite(args.capture) if args.capture.suffix == ".nsys-rep" else args.capture
    conn = sqlite3.connect(path)
    strings = pr.string_table(conn)
    kernels = pr.attribute(pr.load_kernels(conn, strings), pr.load_ranges(conn, strings))
    trace = json.loads(args.trace.read_text())
    if trace["meta"]["graphs"]:
        ap.error("the run used CUDA Graphs, whose kernels no layer range encloses: profile it without --graphs")
    commit = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = trace["meta"]
    out = {"format": "llmie-layer-times", "version": 1,
           "meta": {"commit": commit, "tool": "nsys", **{k: meta[k] for k in ("date", "gpu", "model", "max_batch",
                                                                             "num_requests", "request_rate", "graphs")}},
           **layer_times(step_times(kernels), trace["steps"])}
    args.out.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    rows = ", ".join(f"{r} rows: {d['steps']}" for r, d in out["decode"].items())
    print(f"{args.out}: {out['prefill']['steps']} prefill steps, decode steps by batch ({rows})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
