#!/usr/bin/env python3
"""analytic_baseline measurement: heteromers added to trained homomers, without training.

Takes each trained homomer array (homomer_R sweep), sets both faces of every
gene to its homomer position, and adds heteromers built from the same G genes:
a cascading array of R = r G receptors, drawn without seed, as in
train_sweep_ratio.py. Nothing is re-optimised, E_base included. The pocket
between genes i and j sits at the midpoint of homomers i and j.

Measured with the exact estimator of test_exact.py, one entry per ratio r:
entropy_exact_frozen_r<r> in test_frozen.json, arrays in frozen_arrays.json.
Compare with entropy_exact of the trained ratio<r> sweeps (figure_ratio.py).

    python -m tasks.analytic_baseline.test_frozen_heteromers
"""
import argparse

from tasks._lib.measure import measure_frozen_goal

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/analytic_baseline")
    p.add_argument("--prefix", nargs="+", default=["homomer_R"])
    p.add_argument("--ratios", type=int, nargs="+", default=[2, 3, 4, 5], help="R / G")
    p.add_argument("--max_genes", type=int, default=8,
                   help="skip larger G; the trained ratio sweeps stop at 8")
    p.add_argument("--n_samples", type=int, default=4096, help="codewords averaged")
    p.add_argument("--n_chains", type=int, default=512, help="samples per codeword integral")
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    measure_frozen_goal(a.data_root, a.prefix, a.ratios, a.n_samples, a.n_chains,
                        a.max_genes, a.device, a.overwrite)
