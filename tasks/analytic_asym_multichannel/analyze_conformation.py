#!/usr/bin/env python3
"""Trained conformations against the array family of the generalized nu.

Reference: ../doc/theory/analytic/draft/generalized_nu_part1.md, sects. 4 and 7.
The draft assumes equal norms V = V*, and directions whose whitened images
n_r = Sigma^(1/2) u_r / |.| form a regular simplex (mean cosine -1/(R-1)) in the
top R-1 eigen-directions. Reads checkpoints only, prints one row per design
point, averaged over worlds:

  V/V*       mean norm over the predicted optimal norm
  cv(V)      spread of the norms, 0 for the draft's family
  cos_w      mean pairwise cosine of the whitened directions
  floor      -1/(R-1), the simplex value
  var_p      mean variance along the directions, u^T Sigma u
  sH2        harmonic mean of the R-1 largest variances, what the family probes
  cv(1/var)  spread of 1/(u^T Sigma u) over receptors, the mean-field error (sect. 4)
  d_span     participation ratio of sum_r u_r u_r^T, how many directions are used

    python -m tasks.analytic_asym_multichannel.analyze_conformation
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tasks._lib.measure import _exact_inputs
from tasks.analytic_asym_multichannel import theory_gen as G
from train.io import find_sweeps, is_finished, load_config


def conformation(run_dir):
    cfg = load_config(run_dir)
    x = _exact_inputs(run_dir)
    D, R = cfg.latent_dim, cfg.n_genes
    sd = np.broadcast_to(np.asarray(x["sigma"], float), (D,))
    var = sd ** 2
    d = x["u"] - x["m"]
    V = np.linalg.norm(d, axis=1)
    u = d / V[:, None]
    n = u * sd
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    off = ~np.eye(R, dtype=bool)
    var_p = (u ** 2) @ var
    frame = u.T @ u
    ev = np.linalg.eigvalsh(frame)
    sigma_s = G.pooled_sigma_s(np.asarray(x["mu_c"]) / G.LN10,
                               np.asarray(x["sigma_c"]) / G.LN10)
    opt = G.optimum(sd, D, R, cfg.kernel_params[0], cfg.max_energy, sigma_s)
    return {
        **{k: v for k, v in cfg.tags.items() if k in ("spectrum", "nu_target", "f_b")},
        "conc_std_pooled": cfg.tags.get("conc_std_pooled", np.nan),
        "R": R,
        "V/V*": V.mean() / opt["V_star"],
        "cv(V)": V.std() / V.mean(),
        "cos_w": (n @ n.T)[off].mean() if R > 1 else np.nan,
        "floor": -1 / (R - 1) if R > 1 else np.nan,
        "var_p": var_p.mean(),
        "sH2": G.sigma_H2(np.sort(var)[::-1], R),
        "cv(1/var)": (1 / var_p).std() / (1 / var_p).mean(),
        "d_span": ev.sum() ** 2 / (ev ** 2).sum(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/analytic_asym_multichannel")
    p.add_argument("--prefix", nargs="+", default=["asym_R", "multichannel_R"])
    a = p.parse_args()
    pd.set_option("display.width", 200, "display.max_rows", 500)
    for prefix in a.prefix:
        rows = [conformation(path.parent)
                for root in find_sweeps(Path(a.data_root)) if root.name.startswith(prefix)
                for path in sorted(root.rglob("config.json")) if is_finished(path.parent)]
        if not rows:
            print(f"\n{prefix}: no finished run under {a.data_root}")
            continue
        frame = pd.DataFrame(rows)
        keys = [k for k in ("spectrum", "nu_target", "f_b", "conc_std_pooled", "R")
                if k in frame and frame[k].notna().any()]
        table = frame.groupby(keys).mean(numeric_only=True)
        table.insert(0, "worlds", frame.groupby(keys).size())
        print(f"\n{prefix}  (mean over worlds)\n{table.round(3).to_string()}")


if __name__ == "__main__":
    main()
