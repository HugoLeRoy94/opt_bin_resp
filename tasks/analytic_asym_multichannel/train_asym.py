#!/usr/bin/env python3
"""Test 2: anisotropic cloud, one concentration channel.

Reference: ../doc/theory/analytic/draft/generalized_nu_part1.md, sects. 4 to 6.
Diagonal covariance, coordinates ordered from the largest variance down, total
variance tr(Sigma) = D as in the isotropic baseline:

  step       k = 4 strong and 4 weak coordinates, variance ratio 0.1 (D_eff = 4.8).
             nu is flat while R - 1 <= 4 and jumps at R = 6.
  geometric  variances proportional to q^i, D_eff = 4. nu grows with R from R = 3.

sigma_c is solved so the generalized nu equals the baseline's low and high nu at
R = 2. Beyond, nu(R) follows the theory, and the prediction is the v3 closed form
at nu(R).

Trains only. Measure with test_exact.py.

    python -m tasks.analytic_asym_multichannel.train_asym --dry_run
"""
import argparse

from tasks.analytic_asym_multichannel import _common as C
from tasks.analytic_asym_multichannel import theory_gen as G

K_STRONG, RATIO = 4, 0.1
D_EFF_GEOMETRIC = 4.0
R_REF = 2


def spectra():
    total = C.D * C.SIGMA ** 2
    return {"step": G.step_spread(C.D, K_STRONG, RATIO, total),
            "geometric": G.geometric_spread(C.D, D_EFF_GEOMETRIC, total)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--R", type=int, nargs="+", default=C.R_DEFAULT)
    p.add_argument("--spectrum", nargs="+", default=["step", "geometric"])
    p.add_argument("--replicates", type=int, default=3)
    p.add_argument("--epochs_per_R", type=int, default=600)
    p.add_argument("--epochs_base", type=int, default=2000)
    p.add_argument("--data_root", default=f"data/{C.GOAL}")
    p.add_argument("--gpu_gb", type=float, default=80.0)
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    shapes = spectra()
    design = []
    for name in a.spectrum:
        spread = shapes[name]
        for target in C.nu_levels():
            sigma_s = G.sigma_s_for_nu(target, spread, C.D, R_REF, C.LAMBDA, C.EMAX)
            conc_std = sigma_s / C.LN10
            opt = G.optimum(spread, C.D, R_REF, C.LAMBDA, C.EMAX, sigma_s)
            print(f"\n{name}, nu = {target:.3f} at R = {R_REF}: conc_std = {conc_std:.4f} "
                  f"(log10), D_eff = {opt['D_eff']:.2f}, rho_T^2 = {opt['rho_T2']:.2f}, "
                  f"h/sigma_s = {opt['selfcons']:.2f}")
            print("  R      " + " ".join(f"{R:>5}" for R in a.R))
            print("  alpha  " + " ".join(
                f"{G.optimum(spread, C.D, R, C.LAMBDA, C.EMAX, sigma_s)['alpha']:>5.2f}"
                for R in a.R))
            print("  nu     " + " ".join(
                f"{G.nu_gen(spread, C.D, R, C.LAMBDA, C.EMAX, sigma_s):>5.2f}" for R in a.R))
            print("  MI     " + " ".join(
                f"{G.mi_gen(spread, C.D, R, C.LAMBDA, C.EMAX, sigma_s):>5.2f}" for R in a.R))
            for R in a.R:
                design.append(dict(n_genes=R, family_spread=spread, conc_std=conc_std,
                                   tags={"spectrum": name, "nu_target": round(target, 4)}))
    C.build_and_run(design * a.replicates, a.epochs_per_R, a.epochs_base, a.gpu_gb,
                    "asym_R", a.data_root, a.dry_run)


if __name__ == "__main__":
    main()
