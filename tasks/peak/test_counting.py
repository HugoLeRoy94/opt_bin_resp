#!/usr/bin/env python3
"""peak measurement: MI_cell by sampled grouped counting, cell arms only.
Same estimator and budget as fig2/test_counting.py.

    python -m tasks.peak.test_counting
"""
import argparse

from tasks._lib.measure import measure_goal

MEASUREMENTS = ("grouped_counting",)
LABEL = "counting"
BATCH_SIZE = 2 ** 26
EVAL_CHUNK = 512

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/peak")
    p.add_argument("--prefix", nargs="+", default=["peak_heteromers", "peak_homomers"])
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    measure_goal(a.data_root, a.prefix, MEASUREMENTS, a.batch_size, LABEL,
                 eval_chunk_size=EVAL_CHUNK, device=a.device, overwrite=a.overwrite)
