"""Generalized nu: ../doc/theory/analytic/draft/generalized_nu_part1.md.

Diagonal cloud covariance Sigma = diag(spread^2) and one concentration channel per
pool ligand, pooled into sigma_s^2 = <sigma_l^2> + Var(m_l). Natural-log units; the
simulator stores conc_mean / conc_std in log10.

    nu_min^2 = tr(Sigma^2) / (sigma_H^2 lam^2 W(x)),
    x = 2 tr(Sigma^2) Gamma^2 / lam^4 * exp(-2 tr(Sigma) / lam^2 - 1),   Gamma = Emax / sigma_s

sigma_H^2 is the harmonic mean of the R-1 largest variances, so nu depends on R.
The MI prediction is the v3 closed form at that nu (theory.mi_eff).
"""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw

from tasks._lib import theory as T

LN10 = T.LN10


def pooled_sigma_s(conc_mean_log10, conc_std_log10):
    """sigma_s (ln units) of the equal-weight mixture of the pool channels."""
    m, s = np.broadcast_arrays(np.asarray(conc_mean_log10, float) * LN10,
                               np.asarray(conc_std_log10, float) * LN10)
    return float(np.sqrt(np.mean(s ** 2) + np.var(m)))


def variances(spread, D):
    """Eigenvalues of Sigma, largest first. spread: scalar or D per-coordinate values."""
    var = np.broadcast_to(np.asarray(spread, float) ** 2, (D,))
    return np.sort(var)[::-1]


def sigma_H2(var, R):
    """Harmonic mean of the R-1 largest variances (the top one for R = 1)."""
    if R - 1 > len(var):
        raise ValueError(f"R = {R} needs R - 1 <= D = {len(var)}")
    top = var[:max(R - 1, 1)]
    return len(top) / np.sum(1.0 / top)


def optimum(spread, D, R, lam, Emax, sigma_s):
    """Generalized Lambert optimum for an array of R receptors."""
    var = variances(spread, D)
    tr, tr2 = var.sum(), (var ** 2).sum()
    sH2 = sigma_H2(var, R)
    Gamma = Emax / sigma_s
    x = 2 * tr2 * Gamma ** 2 / lam ** 4 * math.exp(-2 * tr / lam ** 2 - 1)
    W = float(np.real(lambertw(x)))
    return {
        "nu": math.sqrt(tr2 / (sH2 * lam ** 2 * W)),
        "x": x, "W": W,
        "V_star": lam * math.sqrt((1 + W) / 2),
        "rho_T2": tr / lam ** 2,
        "D_eff": tr ** 2 / tr2,
        "alpha": (tr2 / tr) / sH2,
        # h / sigma_s at the optimum, the linearization parameter (G3, want >> 1)
        "selfcons": Gamma * math.exp(-tr / lam ** 2 - (1 + W) / 2),
    }


def nu_gen(spread, D, R, lam, Emax, sigma_s):
    return optimum(spread, D, R, lam, Emax, sigma_s)["nu"]


def mi_gen(spread, D, R, lam, Emax, sigma_s):
    """Closed-form MI (bits) at the generalized nu."""
    return T.mi_eff(nu_gen(spread, D, R, lam, Emax, sigma_s), int(R))["MI"]


def sigma_s_for_nu(target, spread, D, R_ref, lam, Emax):
    """sigma_s (ln units) giving nu = target at R = R_ref. nu grows with sigma_s."""
    f = lambda log_s: nu_gen(spread, D, R_ref, lam, Emax, math.exp(log_s)) - target
    return math.exp(brentq(f, math.log(1e-4), math.log(1e3)))


def step_spread(D, k, ratio, total):
    """k strong and D - k weak coordinates, variance ratio weak/strong, tr(Sigma) = total."""
    strong = total / (k + (D - k) * ratio)
    return tuple([math.sqrt(strong)] * k + [math.sqrt(strong * ratio)] * (D - k))


def geometric_spread(D, d_eff, total):
    """Variances proportional to q^i, q set so the participation ratio is d_eff."""
    def deff(q):
        v = q ** np.arange(D)
        return v.sum() ** 2 / (v ** 2).sum() - d_eff
    q = brentq(deff, 1e-6, 1 - 1e-9)
    v = q ** np.arange(D)
    return tuple(np.sqrt(v * total / v.sum()).tolist())
