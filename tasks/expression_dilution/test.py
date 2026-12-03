#!/usr/bin/env python3
"""expression_dilution measurements, same as tasks/dilution/test.py. Run alone to
(re)measure finished sweeps.

    python -m tasks.expression_dilution.test
"""
import argparse
from pathlib import Path

from tasks.dilution.test import test_sweep
from train.io import find_sweeps

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/expression_dilution")
    p.add_argument("--prefix", nargs="+", default=["expression_dilution_"])
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    root = Path(a.data_root)
    for prefix in a.prefix:
        sweeps = [s for s in find_sweeps(root) if s.name.startswith(prefix)]
        if not sweeps:
            raise FileNotFoundError(f"No sweep under {root} starting with {prefix!r}.")
        for s in sweeps:
            print(f"\n{s.name}")
            test_sweep(s, a.device, a.overwrite)
