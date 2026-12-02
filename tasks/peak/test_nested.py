#!/usr/bin/env python3
"""peak measurement: nested Monte Carlo bounds on the MI (estimate/nested_mc.py,
tasks/_lib/measure.py::measure_nested_run).

N inner sniffs estimate p(y); the lower bound cannot exceed log2(N + 1).
M outer sniffs set the statistical error (sem columns). Convergence: the bounds
are also recorded for the first n inner sniffs (nested_lower_N<n>,
nested_upper_N<n>); converged when both stop moving as n grows.

    python -m tasks.peak.test_nested
"""
import argparse

from tasks._lib.measure import NESTED_INNER, NESTED_OUTER, measure_nested_goal

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/peak")
    p.add_argument("--prefix", nargs="+", default=["peak_heteromers", "peak_homomers"])
    p.add_argument("--inner", type=int, default=NESTED_INNER)
    p.add_argument("--outer", type=int, default=NESTED_OUTER)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    measure_nested_goal(a.data_root, a.prefix, a.inner, a.outer, a.device, a.overwrite)
