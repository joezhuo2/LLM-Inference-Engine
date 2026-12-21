#!/usr/bin/env python3
import time

mono, raw = time.clock_gettime(time.CLOCK_MONOTONIC), time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
time.sleep(2)
print(f"{(time.clock_gettime(time.CLOCK_MONOTONIC) - mono) / (time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - raw):.4f}")
