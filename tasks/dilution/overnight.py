#!/usr/bin/env python3
"""dilution: train every run of the chosen receptor sets at one conc_std, then
measure them (tasks/dilution/test.py), in one session.

    python -m tasks.dilution.overnight --conc_std 1.7372 --sets 4 --dry_run
    ops/run_remote.sh dilution overnight 0 -- --conc_std 1.7372 --sets 4
"""
import argparse

from tasks.dilution._common import CONC_STD, SETS, build, report, train
from tasks.dilution.test import test_sweep

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/dilution")
    p.add_argument("--conc_std", type=float, required=True,
                   help=f"log10 concentration spread, sets nu. Planned: {CONC_STD}")
    p.add_argument("--sets", type=int, nargs="+", default=list(SETS),
                   help="receptor sets, by the most genes a receptor may use")
    p.add_argument("--dry_run", action="store_true",
                   help="print the runs, train nothing")
    a = p.parse_args()
    if a.dry_run:
        report(a.conc_std, *build(a.conc_std, a.sets))
    else:
        root = train(a.conc_std, a.sets, a.data_root)
        print(f"\nmeasuring {root}")
        test_sweep(root)
