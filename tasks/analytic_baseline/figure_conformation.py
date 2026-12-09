# %%
"""analytic_baseline: receptor conformation in latent space, homomers against heteromers.

m = distinct genes per receptor (m = 1 homomers), n_genes = R, D = latent dimension.
All positions are relative to the family centre c = env.family_latent[0].

u_g = 0.5 (v_plus[g] + v_minus[g]) is where the homomer of gene g would bind,
i.e. its pocket position. In a heteromer run the homomers are not in the array,
but u_g is still the gene's position after an optimisation that accounts for
heteromerization. One u_g per gene, R of them in every run.

Regular simplex centred on c (possible for R <= D+1): all |u_g| equal and all
pairwise cosines cos(u_g, u_h) = -1/(R-1).

Figure 1, one nu: u_g projected on the two leading principal axes of the u_g
(no re-centring, c stays at the origin). Rows m, columns R. Thin lines join
the u_g (drawn for R <= D+1). Dashed circle: 1 sd of the ligand cloud along any axis.
Figure 2, all runs, rows top to bottom: density of cos(u_g, u_h) + 1/(R-1) (0 is
the simplex), cosines against R, norms |u_g| against R, density of
|u_g| / mean|u_g| - 1 (mean within the run, 0 is equal norms). One density per R.
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np

from analysis.load import load_model, runs
from tasks._lib import theory as T

GOAL = "analytic_baseline"

frame = runs(GOAL, sweeps=["homomer_R", "heteromer_m"], latest_only=True)
frame = frame.assign(nu=[
    round(T.nu_from_columns(r.latent_dim, r.family_spread, r.kernel_lambda,
                            r.max_energy, r.conc_std), 4)
    for r in frame.itertuples()])


def geometry(run_dir):
    env, _, ri, _ = load_model(run_dir)
    sizes = {len(set(r)) for r in ri.tolist()}
    assert len(sizes) == 1, f"{run_dir}: mixed heteromerization {sizes}"
    u = (env.homomer_positions() - env.family_latent[0]).numpy()
    return dict(m=sizes.pop(), u=u)


geo = {d: geometry(d) for d in frame.run_dir}
frame = frame.assign(m=[geo[d]["m"] for d in frame.run_dir])
D = int(frame.latent_dim.iloc[0])
SIGMA = float(frame.family_spread.iloc[0])
nus = sorted(frame.nu.unique())
ms = sorted(frame.m.unique())
arm_colours = dict(zip(ms, plt.colormaps["Blues"](np.linspace(.4, 1., len(ms)))))
nu_colours = dict(zip(nus, plt.colormaps["viridis"](np.linspace(0, .85, len(nus)))))

# %%
NU = nus[0]
R_SHOW = [3, 4, int(frame.n_genes[frame.n_genes <= D + 1].max()),
          int(frame.n_genes.max())]

fig, axes = plt.subplots(len(ms), len(R_SHOW), figsize=(3 * len(R_SHOW), 3 * len(ms)),
                         squeeze=False)
for row, m in zip(axes, ms):
    for ax, R in zip(row, R_SHOW):
        pick = frame[(frame.m == m) & (frame.nu == NU) & (frame.n_genes == R)]
        if pick.empty:
            ax.axis("off")
            ax.set_title(f"m = {m}, R = {R}: no run", fontsize=9)
            continue
        g = geo[pick.run_dir.iloc[0]]
        _, s, Vt = np.linalg.svd(g["u"], full_matrices=False)
        P = Vt[:2].T
        x = g["u"] @ P
        if R <= D + 1:
            for a, b in itertools.combinations(range(R), 2):
                ax.plot(*x[[a, b]].T, color="0.8", lw=.6, zorder=1)
        ax.plot(*x.T, "o", color=arm_colours[m], mec="k", mew=.5, ms=6, zorder=3)
        ax.plot(0, 0, "k+", ms=8)
        ax.add_patch(plt.Circle((0, 0), SIGMA, fill=False, ls="--", color="0.5"))
        ax.set_aspect("equal")
        ax.set_title(f"m = {m}, R = {R}   ({(s[:2]**2).sum() / (s**2).sum():.0%} var.)",
                     fontsize=9)
        ax.grid(alpha=.2)
fig.suptitle(f"nu = {NU:.2f}, D = {D}: homomer positions u_g on their 2 leading principal axes",
             fontsize=10)
plt.tight_layout()
plt.show()

# %%
fig, axes = plt.subplots(4, len(ms), figsize=(3.4 * len(ms), 12), squeeze=False,
                         layout="constrained")
for j in range(len(ms)):
    axes[2, j].sharex(axes[1, j])
for i in (1, 2):
    for j in range(1, len(ms)):
        axes[i, j].sharey(axes[i, 0])
R_all = np.arange(2, int(frame.n_genes.max()) + 1)
R_runs = np.sort(frame.n_genes.unique())
R_norm = plt.matplotlib.colors.Normalize(R_runs[0], R_runs[-1])
R_cmap = plt.colormaps["plasma"]
# Pooled over nu and replicates, per (m, R): cos minus -1/(R-1), and |u_g| over its run mean, minus 1.
dcos, dnorm = {}, {}
for j, m in enumerate(ms):
    for i, nu in enumerate(nus):
        shift = .15 * (i - (len(nus) - 1) / 2)
        for r in frame[(frame.m == m) & (frame.nu == nu)].itertuples():
            u = geo[r.run_dir]["u"]
            norm = np.linalg.norm(u, axis=1)
            cos = (u @ u.T) / np.outer(norm, norm)
            cos = cos[np.triu_indices(len(u), 1)]
            axes[1, j].plot(np.full(cos.size, r.n_genes + shift), cos, ".",
                            color=nu_colours[nu], ms=2, alpha=.4)
            axes[2, j].plot(np.full(norm.size, r.n_genes + shift), norm, ".",
                            color=nu_colours[nu], ms=3, alpha=.6)
            dcos.setdefault((m, r.n_genes), []).append(cos + 1 / (r.n_genes - 1))
            dnorm.setdefault((m, r.n_genes), []).append(norm / norm.mean() - 1)
    axes[1, j].plot(R_all, -1 / (R_all - 1), "k-", lw=1)
    axes[0, j].set_title(f"m = {m}" + (" (homomers)" if m == 1 else ""), fontsize=10)
    axes[2, j].set_xlabel("receptors R")
    for ax in axes[1:3, j]:
        ax.axvline(D + 1, color="0.3", lw=.8, ls=":")
    for ax in axes[:, j]:
        ax.grid(alpha=.2)

# Densities drawn on [-WINDOW, WINDOW] only, still normalised over all values,
# so the wide distributions are cut rather than rescaled.
COS_WINDOW, NORM_WINDOW, N_BINS = .3, .5, 41
for row, data, xlabel, window in [(0, dcos, "cos(u_g, u_h) + 1/(R-1)", COS_WINDOW),
                                  (3, dnorm, "|u_g| / mean|u_g| - 1", NORM_WINDOW)]:
    bins = np.linspace(-window, window, N_BINS)
    centres = .5 * (bins[1:] + bins[:-1])
    for j, m in enumerate(ms):
        for R in R_runs:
            if (m, R) not in data:
                continue
            values = np.concatenate(data[m, R])
            counts, _ = np.histogram(values, bins)
            density = counts / (values.size * np.diff(bins))
            axes[row, j].plot(centres, density, color=R_cmap(R_norm(R)), lw=1.2)
        axes[row, j].axvline(0, color="k", lw=.8)
        axes[row, j].set_xlabel(xlabel)
        axes[row, j].set_xlim(-window, window)
    axes[row, 0].set_ylabel("density")

axes[1, 0].set_ylabel("cos(u_g, u_h), all gene pairs")
axes[2, 0].set_ylabel("|u_g|")
for nu in nus:
    axes[1, 0].plot([], [], "o", color=nu_colours[nu], label=f"nu = {nu:.2f}")
axes[1, 0].plot([], [], "k-", label="-1/(R-1), regular simplex")
axes[1, 0].legend(fontsize=7)
fig.colorbar(plt.cm.ScalarMappable(norm=R_norm, cmap=R_cmap), ax=axes.ravel().tolist(),
             label="receptors R (densities)")
fig.suptitle(f"dotted line: R = D+1 = {D + 1}.  Densities pool all nu and replicates.",
             fontsize=9)
plt.savefig('angle_distribution.svg')
plt.show()

# %%
