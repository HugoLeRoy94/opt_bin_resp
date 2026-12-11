#!/usr/bin/env python3
"""Test 1: isotropic cloud, one concentration channel per ligand.

Reference: ../doc/theory/analytic/draft/generalized_nu_part1.md, sect. 3.
Ligand l has log10 c ~ N(m_l, s_l^2), drawn independently of its position:

    m_l    Gaussian, variance f_b sigma_s^2              (between-channel share f_b)
    s_l^2  (1 - f_b) sigma_s^2 times a lognormal factor of mean 1 and log-sd eta

Both are rescaled over the pool so the pooled sigma_s^2 = <s_l^2> + Var(m_l) is
exactly the target, here the sigma_c of the baseline's low and high nu. The
theory predicts the MI of the baseline at that nu whatever f_b and eta.

Trains only. Measure with test_exact.py.

    python -m tasks.analytic_asym_multichannel.train_multichannel --dry_run
"""
import argparse
import math

import numpy as np

from tasks.analytic_asym_multichannel import _common as C
from tasks.analytic_asym_multichannel import theory_gen as G

F_B_DEFAULT = [0.0, 0.5, 0.9]
ETA = 1.0


def draw_channels(n, sigma_s, f_b, eta, rng):
    """(conc_mean, conc_std) per ligand, log10 units, pooled spread exactly sigma_s (ln)."""
    m = rng.standard_normal(n)
    m = (m - m.mean()) / m.std() * math.sqrt(f_b) * sigma_s
    g = rng.lognormal(-eta ** 2 / 2, eta, n)
    s = np.sqrt(g / g.mean() * (1 - f_b)) * sigma_s
    return tuple((m / C.LN10).tolist()), tuple((s / C.LN10).tolist())


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--R", type=int, nargs="+", default=C.R_DEFAULT)
    p.add_argument("--conc_std", type=float, nargs="+", default=C.CONC_STD_LEVELS,
                   help="log10 pooled spread, one per nu level")
    p.add_argument("--f_b", type=float, nargs="+", default=F_B_DEFAULT)
    p.add_argument("--eta", type=float, default=ETA)
    p.add_argument("--replicates", type=int, default=3)
    p.add_argument("--epochs_per_R", type=int, default=600)
    p.add_argument("--epochs_base", type=int, default=2000)
    p.add_argument("--data_root", default=f"data/{C.GOAL}")
    p.add_argument("--gpu_gb", type=float, default=80.0)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    if any(not 0 <= f < 1 for f in a.f_b):
        raise ValueError("f_b must be in [0, 1): f_b = 1 leaves zero-width channels")
    rng = np.random.default_rng()
    print(f"  {'conc_std':>9} {'sigma_s':>8} {'nu':>7}")
    for cs in a.conc_std:
        sigma_s = cs * C.LN10
        print(f"  {cs:>9.4f} {sigma_s:>8.3f} "
              f"{G.nu_gen(C.SIGMA, C.D, 2, C.LAMBDA, C.EMAX, sigma_s):>7.3f}")

    # One fresh channel draw per run: R inner, f_b, then conc_std outer.
    design = []
    for _ in range(a.replicates):
        for cs in a.conc_std:
            for f_b in a.f_b:
                for R in a.R:
                    mean, std = draw_channels(C.N_LIGANDS, cs * C.LN10, f_b, a.eta, rng)
                    design.append(dict(n_genes=R, family_spread=C.SIGMA,
                                       conc_mean=mean, conc_std=std,
                                       tags={"f_b": f_b, "eta": a.eta,
                                             "conc_std_pooled": cs}))
    runs = C.build_and_run(design, a.epochs_per_R, a.epochs_base, a.gpu_gb,
                           "multichannel_R", a.data_root, a.dry_run)
    if a.dry_run:
        r = runs[0]
        print(f"first run: R = {r.n_genes}, pooled sigma_s = "
              f"{G.pooled_sigma_s(r.conc_mean, r.conc_std):.4f} (ln), "
              f"tags {r.tags}, epochs {r.epochs}, batch {r.batch_size}")


if __name__ == "__main__":
    main()
