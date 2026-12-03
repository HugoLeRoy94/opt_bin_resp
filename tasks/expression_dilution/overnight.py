#!/usr/bin/env python3
"""expression_dilution: train every run of the chosen g values at one conc_std,
then measure them (tasks/dilution/test.py: pool, KT, nested Monte Carlo), in one
session.

    python -m tasks.expression_dilution.overnight --conc_std 0.2171 --targets 1 1.5 --dry_run
    ops/run_remote.sh expression_dilution overnight 0 -- --conc_std 0.2171 --targets 1 1.5
"""
import argparse

from tasks.dilution.test import test_sweep
from tasks.expression_dilution._common import CONC_STD, TARGETS, build, report, train

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/expression_dilution")
    p.add_argument("--conc_std", type=float, required=True,
                   help=f"log10 concentration spread, sets nu. Planned: {CONC_STD}")
    p.add_argument("--targets", type=float, nargs="+", default=list(TARGETS),
                   help="mean genes per cell, g")
    p.add_argument("--dry_run", action="store_true", help="print the runs, train nothing")
    a = p.parse_args()
    if a.dry_run:
        report(a.conc_std, *build(a.conc_std, a.targets))
    else:
        root = train(a.conc_std, a.targets, a.data_root)
        print(f"\nmeasuring {root}")
        test_sweep(root)
