# %%
"""dilution: MI against m_eff, the mean number of receptors per cell.

One panel per conc_std (nu). One colour per receptor set (most genes per
receptor). Solid: random groups, dashed: gene groups. Both curves share the
separate-receptor point (m_eff = 1) and the one-cell point (m_eff = R).

MI of a separate run: its receptors' codewords counted (test_pool).
MI of a cell run: grouped counting (line and markers) and the KT bracket
(band between lower and upper bound).
Second figure: the MI of each run's own receptors read one by one (test_pool),
to see how much training under mixing changed the receptors themselves.
Third figure: missing mass of both counted estimates.
"""
import matplotlib.pyplot as plt
import numpy as np

from analysis.load import runs
from tasks.dilution._common import nu
from train.io import load_config

frame = runs("dilution", latest_only=False)


def meff(run_dir):
    cells = load_config(run_dir).cell_receptors
    if cells is None:
        return 1.0
    return float(np.mean([len({tuple(r) for r in c}) for c in cells]))


frame["m_eff"] = frame.run_dir.map(meff)
POOL = "pool_entropy_mm"
COUNT = "mutual_information_grouped_counting_mm"
LO, HI = "mutual_information_kt", "mutual_information_kt_upper"
# A separate run is read without mixing: its MI is the counted codeword entropy,
# also used as both ends of the band there, since KT saturates near log2(batch).
sep = frame.grouping == "separate"
for col in (COUNT, LO, HI):
    frame.loc[sep, col] = frame.loc[sep, POOL]


def curve(part, grouping):
    """Runs of one grouping plus the two shared endpoints, sorted by m_eff."""
    one_cell = (part.grouping == "random") & (part.m_eff == part.m_eff.max())
    keep = (part.grouping == grouping) | (part.grouping == "separate") | one_cell
    return part[keep].sort_values("m_eff")


stds = sorted(frame.conc_std.unique())
sets = sorted(frame.receptors_genes.unique())
colours = dict(zip(sets, plt.cm.viridis(np.linspace(0, .9, len(sets)))))

# %%
fig, axes = plt.subplots(1, len(stds), figsize=(5.5 * len(stds), 4.5),
                         sharey=True, squeeze=False)
for ax, cs in zip(axes[0], stds):
    for n in sets:
        part = frame[(frame.conc_std == cs) & (frame.receptors_genes == n)]
        for grouping, spec in (("random", "-"), ("genes", "--")):
            c = curve(part, grouping)
            if len(c) < 2:
                continue
            ax.fill_between(c.m_eff, c[LO], c[HI], color=colours[n], alpha=.2,
                            linewidth=0)
            ax.plot(c.m_eff, c[COUNT], "o" + spec, color=colours[n],
                    label=f"{grouping}, at most {n} genes, R = {int(c.m_eff.max())}")
    ax.set(xscale="log", xlabel="m_eff, receptors per cell",
           title=f"conc_std = {cs}, nu = {nu(cs):.2f}")
    ax.grid(alpha=.2)
axes[0][0].set_ylabel("MI [bits]")
axes[0][-1].legend(fontsize=7)
plt.tight_layout()
plt.show()

# %%
fig, axes = plt.subplots(1, len(stds), figsize=(5.5 * len(stds), 4.5),
                         sharey=True, squeeze=False)
for ax, cs in zip(axes[0], stds):
    for n in sets:
        part = frame[(frame.conc_std == cs) & (frame.receptors_genes == n)]
        for grouping, spec in (("random", "o-"), ("genes", "s--")):
            c = curve(part, grouping)
            ax.plot(c.m_eff, c[POOL], spec, color=colours[n],
                    label=f"{grouping}, at most {n} genes")
    ax.set(xscale="log", xlabel="m_eff, receptors per cell",
           title=f"conc_std = {cs}, nu = {nu(cs):.2f}")
    ax.grid(alpha=.2)
axes[0][0].set_ylabel("receptors read one by one, MI [bits]")
axes[0][-1].legend(fontsize=7)
plt.tight_layout()
plt.show()

# %%
# ── Good-Turing missing mass of the two counted estimates ────────────────────
# Filled: receptors read one by one (test_pool), every run. Open: grouped
# counting of the cells, where it was run. KT has no missing mass. symlog so
# that an exact 0 stays on the plot.
MM_POOL, MM_COUNT = "pool_missing_mass", "grouped_counting_missing_mass"
fig, axes = plt.subplots(1, len(stds), figsize=(5.5 * len(stds), 4.5),
                         sharey=True, squeeze=False)
for ax, cs in zip(axes[0], stds):
    for n in sets:
        part = frame[(frame.conc_std == cs) & (frame.receptors_genes == n)]
        for grouping, spec in (("random", "-"), ("genes", "--")):
            c = curve(part, grouping)
            ax.plot(c.m_eff, c[MM_POOL], "o" + spec, color=colours[n],
                    label=f"{grouping}, at most {n} genes, one by one")
            if MM_COUNT in c:
                k = c.dropna(subset=[MM_COUNT])
                ax.plot(k.m_eff, k[MM_COUNT], "s" + spec, color=colours[n],
                        markerfacecolor="none")
    ax.set(xscale="log", xlabel="m_eff, receptors per cell",
           title=f"conc_std = {cs}, nu = {nu(cs):.2f}")
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.grid(alpha=.2)
axes[0][0].set_ylabel("missing mass")
axes[0][-1].legend(fontsize=7)
plt.tight_layout()
plt.show()

# %%
