# %%
"""analytic_asym_multichannel: measured MI against the closed form at the generalized nu.

Reference: ../doc/theory/analytic/draft/generalized_nu_part1.md.
Measured: test_exact (entropy_exact), mean and 1 sd across independent worlds.
Theory: v3 closed form (theory.mi_eff) at the generalized nu of each run's config.
"""
import matplotlib.pyplot as plt
import numpy as np

from analysis.load import across_replicates, runs
from tasks._lib import theory as T
from tasks.analytic_asym_multichannel import _common as C
from tasks.analytic_asym_multichannel import theory_gen as G

EXACT = "entropy_exact"
SERIES = ["#257de0", "#f47230", "#00b894"]     # categorical slots 1 to 3
INK, FAINT = "0.25", "0.7"


def values(cell):
    """A config field the loader flattened: scalar, or a comma-joined sequence."""
    if isinstance(cell, str):
        return np.array(cell.split(","), dtype=float)
    return np.asarray(cell, dtype=float)


def theory_columns(frame):
    """nu and closed-form MI of every run, from its own config fields."""
    nu, mi = [], []
    for r in frame.itertuples():
        spread = values(r.family_spread)
        sigma_s = G.pooled_sigma_s(values(r.conc_mean), values(r.conc_std))
        args = (spread, int(r.latent_dim), int(r.n_genes), r.kernel_lambda,
                r.max_energy, sigma_s)
        nu.append(G.nu_gen(*args))
        mi.append(G.mi_gen(*args))
    return frame.assign(nu_gen=nu, mi_theory=mi)


def band(ax, curve, colour, label):
    R = curve.n_genes.to_numpy()
    ax.plot(R, curve[EXACT], "o-", color=colour, lw=2, ms=6, label=label)
    ax.fill_between(R, curve[f"{EXACT} lo"], curve[f"{EXACT} hi"],
                    color=colour, alpha=.15, linewidth=0)


# %%
# ── test 1: one concentration channel per ligand ─────────────────────────────
multi = theory_columns(runs(C.GOAL, sweeps=["multichannel_R"], latest_only=True))
multi = multi.assign(nu=multi.groupby("conc_std_pooled").nu_gen.transform("mean").round(3))
pts1 = across_replicates(multi, keys=["nu", "f_b", "n_genes"],
                         metrics=[EXACT, "mi_theory"])
nus = sorted(pts1.nu.unique())
fig, axes = plt.subplots(1, len(nus), figsize=(5.5 * len(nus), 4.2), sharey=True,
                         squeeze=False)
for ax, nu in zip(axes[0], nus):
    sub = pts1[pts1.nu == nu]
    for colour, f_b in zip(SERIES, sorted(sub.f_b.unique())):
        band(ax, sub[sub.f_b == f_b].sort_values("n_genes"), colour,
             f"f_b = {f_b:g}")
    th = sub.groupby("n_genes").mi_theory.mean()
    ax.plot(th.index, th.values, "--", color=INK, lw=1.5, label="closed form")
    ax.set(title=f"nu = {nu:.2f}", xlabel="receptors R")
    ax.grid(alpha=.2)
axes[0, 0].set_ylabel("MI [bits]")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Test 1: isotropic cloud, one concentration channel per ligand\n"
             "f_b: share of the pooled variance between channel means. Band: 1 sd across worlds",
             fontsize=10)
plt.tight_layout()
plt.show()

# %%
# ── test 2: anisotropic cloud, one channel ───────────────────────────────────
asym = theory_columns(runs(C.GOAL, sweeps=["asym_R"], latest_only=True))
pts2 = across_replicates(asym, keys=["spectrum", "nu_target", "n_genes"],
                         metrics=[EXACT, "mi_theory", "nu_gen"])
spectra = sorted(pts2.spectrum.unique())
targets = sorted(pts2.nu_target.unique())
fig, axes = plt.subplots(len(spectra), len(targets), sharey=True, squeeze=False,
                         figsize=(5.5 * len(targets), 4.0 * len(spectra)))
for i, name in enumerate(spectra):
    for j, target in enumerate(targets):
        ax = axes[i, j]
        curve = pts2[(pts2.spectrum == name) & (pts2.nu_target == target)].sort_values("n_genes")
        R = curve.n_genes.to_numpy()
        band(ax, curve, SERIES[0], "measured")
        ax.plot(R, curve.mi_theory, "--", color=INK, lw=1.5, label="closed form at nu(R)")
        # MI cannot fall when a receptor is added: the running max is a floor the
        # simplex family of the draft (sect. 4) misses where the formula decreases.
        ax.plot(R, np.maximum.accumulate(curve.mi_theory.to_numpy()), ":", color=INK,
                lw=1.5, label="running max over R")
        ax.plot(R, [T.mi_eff(target, int(r))["MI"] for r in R], "-", color=FAINT, lw=1,
                label="isotropic, nu fixed at R = 2")
        for r, nu in zip(R, curve.nu_gen):
            ax.annotate(f"{nu:.2f}", (r, 0), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
        ax.set(title=f"{name}, nu(R=2) = {target:.2f}   (nu(R) along the bottom)",
               xlabel="receptors R")
        ax.grid(alpha=.2)
    axes[i, 0].set_ylabel("MI [bits]")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Test 2: anisotropic cloud, one concentration channel. Band: 1 sd across worlds",
             fontsize=10)
plt.tight_layout()
plt.show()

# %%
# ── residuals: measured minus closed form ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for colour, f_b in zip(SERIES, sorted(pts1.f_b.unique())):
    for nu, marker in zip(nus, "os"):
        c = pts1[(pts1.f_b == f_b) & (pts1.nu == nu)].sort_values("n_genes")
        axes[0].plot(c.n_genes, c[EXACT] - c.mi_theory, marker + "-", color=colour,
                     lw=1.5, ms=6, label=f"f_b = {f_b:g}, nu = {nu:.2f}")
for colour, name in zip(SERIES, spectra):
    for target, marker in zip(targets, "os"):
        c = pts2[(pts2.spectrum == name) & (pts2.nu_target == target)].sort_values("n_genes")
        axes[1].plot(c.n_genes, c[EXACT] - c.mi_theory, marker + "-", color=colour,
                     lw=1.5, ms=6, label=f"{name}, nu(R=2) = {target:.2f}")
for ax, title in zip(axes, ["Test 1: channels", "Test 2: anisotropy"]):
    ax.axhline(0, color=INK, lw=.8)
    ax.set(title=title, xlabel="receptors R")
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
axes[0].set_ylabel("measured - closed form [bits]")
plt.tight_layout()
plt.show()
