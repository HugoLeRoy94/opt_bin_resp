#!/usr/bin/env python3
"""analytic_asym_multichannel measurement: exact codeword entropy.

Same estimator as analytic_baseline/test_exact.py, against the continuous
cloud N(m, diag(spread^2)) and the equal-weight mixture of the pool's
concentration channels (estimate/exact.py). Hard threshold, so the entropy is
the MI.

    python -m tasks.analytic_asym_multichannel.test_exact
"""
import argparse

from tasks._lib.measure import measure_exact_goal

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/analytic_asym_multichannel")
    p.add_argument("--prefix", nargs="+", default=["multichannel_R", "asym_R"])
    p.add_argument("--n_samples", type=int, default=4096, help="codewords averaged")
    p.add_argument("--n_chains", type=int, default=512, help="samples per codeword integral")
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    measure_exact_goal(a.data_root, a.prefix, a.n_samples, a.n_chains, a.device, a.overwrite)
