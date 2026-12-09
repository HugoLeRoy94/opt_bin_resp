# %%
"""fig2: does information keep rising as a cell expresses more genes?

Four arms crossing two binary choices. How gene sets are drawn, complete
coverage against bernoulli; and what a cell builds from them, every receptor
its genes allow against homomers only.

x is the REALISED mean genes per cell, not the target: a target of 2.25 is met
by mixing 2-gene and 3-gene cells, so the realised value is what was run.

The band is one standard deviation across independently drawn chemistries.
Each world draws its own latent_dim, n_ligands, family_spread and mixture
sparsity, so the band says how far a conclusion would move in a different
chemistry. A gap between arms no wider than the bands is not a result.

Everything plotted comes from nested Monte Carlo (test_nested.py): lines at
the lower bound, H(Y) = MI + H(Y|X) with H(Y|X) exact.
"""
import matplotlib.pyplot as plt
import numpy as np

from analysis.load import across_replicates, runs
from analysis.plot import band
from train.io import load_config

GOAL = "fig2"
MI = "mutual_information_nested_lower"
MI_UP = "mutual_information_nested_upper"
H_Y = "response_entropy_nested_lower"
H_YX = "conditional_entropy_response_nested"

G, C = 5, 30              # which array the headline figure is for

frame = runs(GOAL, latest_only=True)
frame["nested_gap"] = frame[MI_UP] - frame[MI]
# The sweep directory is named for the script that wrote it, so the arm is its
# name with the timestamp stripped. Derived rather than tagged, so a run
# recorded before tags existed still lands on the right curve.
frame = frame.assign(
    arm=frame["sweep"].str.replace(r"_\d{8}_\d{6}(_\d+)?$", "", regex=True)
                      .str.replace("^fig2_", "", regex=True)
                      .str.replace("_", "/", regex=False))
# Mean of the zero-truncated Poisson that sets the ligands per sniff: mu / (1 - e^-mu).
mu = frame["mu_ligands_per_source"]
frame["ligands_per_sniff"] = mu / -np.expm1(-mu)

# Group by the TARGET, plot the REALISED mean. Under the bernoulli strategy the
# number of genes a cell gets is a Binomial draw, so the realised mean lands
# somewhere different in every world. Grouping by it would put every world on
# its own x with n = 1, and a point backed by one world has no band.
points = across_replicates(frame, keys=["arm", "n_genes", "n_cells", "target_genes"])

panel = points[(points.n_genes == G) & (points.n_cells == C)]
if panel.empty:
    raise SystemExit(f"No fig2 run at G={G}, C={C}. Run the four arm scripts first.")

# %%
MIXTURE = ["complete/heteromers", "complete/homomers",
           "bernoulli/heteromers", "bernoulli/homomers"]
mixture = panel[panel.arm.isin(MIXTURE)]
lps = mixture.ligands_per_sniff          # each arm drew its own value
fig, ax = plt.subplots(figsize=(7, 5))
band(ax, mixture, "genes_per_cell", MI, by="arm")
ax.set(xlabel="genes expressed per cell (realised)", ylabel="MI [bits]",
       title=f"G = {G} genes available, C = {C} cells\n"
             f"{mixture.n_families.iloc[0]:.0f} family, "
             f"mean ligands per sniff {lps.min():.1f} to {lps.max():.1f}")
ax.legend()
plt.tight_layout()
#plt.savefig('compare_genes_expression_strat.svg')
plt.show()

# %%
# ── one family, one ligand per sniff ────────────────────────────────────────
SINGLE = {"single/ligand/homomers": "homomers",
          "single/ligand/heteromers": "heteromers",
          "single/ligand/uniform/heteromers": "uniform receptor distribution heteromers"}
single = panel[panel.arm.isin(SINGLE)].assign(receptors=lambda f: f.arm.map(SINGLE))
fig, ax = plt.subplots(figsize=(7, 5))
band(ax, single, "genes_per_cell", MI, by="receptors")
ax.set(xlabel="genes expressed per cell (realised)", ylabel="MI [bits]",
       title=f"one family, one ligand per sniff, G = {G}, C = {C}")
ax.legend()
plt.tight_layout()
#plt.savefig('heteromerization_in_cell.svg')
plt.show()

# %%
# ── where the MI comes from: H(Y) minus the response noise H(Y|X) ───────────
# A curve that saturates because H(Y) stopped growing means something different
# from one that saturates because H(Y|X) caught up.
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for ax, metric, label in ((axes[0], H_Y, "H(Y) [bits]"),
                          (axes[1], H_YX, "H(Y|X) [bits]")):
    band(ax, panel, "genes_per_cell", metric, by="arm")
    ax.set(xlabel="genes expressed per cell", ylabel=label)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
# ── is the estimate trustworthy at every point? ─────────────────────────────
# Nested Monte Carlo upper minus lower bound: near 0 means the inner sample
# was large enough. Where it opens, the MI line (lower bound) is biased DOWN.
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
band(axes[0], panel, "genes_per_cell", "nested_gap", by="arm")
axes[0].set(xlabel="genes expressed per cell", ylabel="upper - lower [bits]",
            title="nested Monte Carlo gap")
for arm, curve in panel.groupby("arm"):
    axes[1].plot(curve.genes_per_cell, curve.n, "o-", label=arm)
axes[1].set(xlabel="genes expressed per cell", ylabel="independent worlds, n",
            title="how many worlds back each point")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
# ── the gene sets each strategy hands the cells ─────────────────────────────
# Read from the heteromer arms' configs; the homomer arms share the same sets.
# Top: % cells expressing each gene, genes ranked per curve. Bottom: % cells
# expressing k genes. Colour: realised mean genes per cell, g.
STRATEGIES = {"complete": "complete coverage", "bernoulli": "bernoulli"}
cmap, norm = plt.get_cmap("viridis"), plt.Normalize(1, G)
fig, axes = plt.subplots(2, 2, figsize=(8, 5), sharey="row", layout="constrained",
                         gridspec_kw=dict(height_ratios=[2, 1]))
for col, (strategy, name) in enumerate(STRATEGIES.items()):
    arm = frame[(frame.arm == f"{strategy}/heteromers")
                & (frame.n_genes == G) & (frame.n_cells == C)]
    for _, run in arm.sort_values("target_genes").iterrows():
        sets = load_config(run.run_dir).cell_gene_sets
        on = np.zeros((len(sets), G), bool)
        for c, gs in enumerate(sets):
            on[c, list(gs)] = True
        colour = cmap(norm(on.sum(1).mean()))
        axes[0, col].plot(np.arange(1, G + 1), 100 * np.sort(on.mean(0))[::-1],
                          "o-", color=colour, lw=1, ms=3)
        k = np.bincount(on.sum(1), minlength=G + 1)
        axes[1, col].plot(np.arange(G + 1), 100 * k / len(sets),
                          "o-", color=colour, lw=1, ms=3)
    axes[0, col].set(title=name, xlabel="gene rank", xticks=range(1, G + 1))
    axes[1, col].set(xlabel="expressed genes per cell, k", xticks=range(G + 1))
axes[0, 0].set_ylabel("% cells expressing")
axes[1, 0].set_ylabel("% cells")
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
             label="mean genes per cell, g")
fig.suptitle(f"G = {G} genes, C = {C} cells")
#plt.savefig('genes_expression_statistics.svg')
plt.show()

# %%
