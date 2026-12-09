# %%
"""expression_dilution: pool growth against dilution.

Figure 1, one panel per conc_std (nu): MI against m_eff. One colour per g.
Line: the receptors of g regrouped (separate at m_eff = 1, then random cells).
Star: the expression run of g, at its own m_eff.
Black squares: the same receptors read alone (separate run of g), placed at the
m_eff of the expression run of g. Past g = 2 no separate run exists, but the
pool is already all R = 208 receptors, so the separate run with the same R is
reused (hollow squares): the plateau of R.
Figure 2: MI against g. Expression runs (the fig2-like curve) and separate runs
(the same receptors read alone, pool growth only).

MI: nested Monte Carlo (test_nested). Dot: mean of the lower and upper bound.
Bar: from the lower to the upper bound.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.load import runs
from tasks.dilution._common import nu
from tasks.expression_dilution._common import m_eff_of
from train.io import load_config

frame = runs("expression_dilution", latest_only=False)
frame["m_eff"] = frame.run_dir.map(lambda d: m_eff_of(load_config(d)))
LO, HI = "mutual_information_nested_lower", "mutual_information_nested_upper"
frame["mid"] = (frame[LO] + frame[HI]) / 2
frame["err_lo"] = frame["mid"] - frame[LO]
frame["err_hi"] = frame[HI] - frame["mid"]

stds = sorted(frame.conc_std.unique())
gs = sorted(frame.target_genes.unique())
colours = dict(zip(gs, plt.cm.viridis(np.linspace(0, .9, len(gs)))))


def bars(ax, part, x, fmt, colour, label=None, **kw):
    ax.errorbar(part[x], part.mid, yerr=[part.err_lo, part.err_hi], fmt=fmt,
                color=colour, capsize=3, label=label, **kw)


def read_alone(part):
    """Separate MI at each expression run's m_eff, reusing the separate run of
    equal R where g has none of its own."""
    sep = part[part.grouping == "separate"]
    rows = []
    for e in part[part.grouping == "expression"].sort_values("target_genes").itertuples():
        own = sep[sep.target_genes == e.target_genes]
        match = own if len(own) else sep[sep.n_receptors_resolved == e.n_receptors_resolved]
        if match.empty:
            continue
        s = match.sort_values("target_genes").iloc[-1]
        rows.append(dict(m_eff=e.m_eff, mid=s.mid, err_lo=s.err_lo, err_hi=s.err_hi,
                         reused=own.empty))
    return pd.DataFrame(rows)


# %%
fig, axes = plt.subplots(1, len(stds), figsize=(5.5 * len(stds), 4.5),
                         sharey=True, squeeze=False)
for ax, cs in zip(axes[0], stds):
    for g in gs:
        part = frame[(frame.conc_std == cs) & (frame.target_genes == g)]
        line = part[part.grouping.isin(["separate", "random"])].sort_values("m_eff")
        if len(line):
            bars(ax, line, "m_eff", "o-", colours[g],
                 f"g = {g:g}, R = {int(line.m_eff.max())}", markersize=4)
        bars(ax, part[part.grouping == "expression"], "m_eff", "*", colours[g],
             markersize=12)
    alone = read_alone(frame[frame.conc_std == cs])
    ax.plot(alone.m_eff, alone.mid, "k--", lw=1)
    bars(ax, alone[~alone.reused], "m_eff", "s", "k", "same receptors read alone",
         markersize=5)
    bars(ax, alone[alone.reused], "m_eff", "s", "k", markersize=5, mfc="none")
    ax.plot([], [], "*", color="0.4", markersize=12, label="expression law")
    ax.set(xscale="log", xlabel="m_eff, receptors per cell",
           title=f"conc_std = {cs}, nu = {nu(cs):.2f}")
    ax.grid(alpha=.2)
axes[0][0].set_ylabel("MI [bits]")
axes[0][-1].legend(fontsize=7)
plt.tight_layout()
# One colour bin per g, centred on its value.
edges = np.concatenate([[gs[0] - .25], np.add(gs[:-1], gs[1:]) / 2, [gs[-1] + .25]])
g_bar = plt.cm.ScalarMappable(
    norm=plt.matplotlib.colors.BoundaryNorm(edges, len(gs)),
    cmap=plt.matplotlib.colors.ListedColormap([colours[g] for g in gs]))
fig.colorbar(g_bar, ax=axes[0].tolist(), ticks=gs,
             label="g, mean genes per cell (expression law)")
#plt.savefig('expression_vs_dilution.svg')
plt.show()

# %%
fig, axes = plt.subplots(1, len(stds), figsize=(5.5 * len(stds), 4.5),
                         sharey=True, squeeze=False)
for ax, cs in zip(axes[0], stds):
    part = frame[frame.conc_std == cs]
    for grouping, fmt, label in (("expression", "*-", "30 cells, expression law"),
                                 ("separate", "o--", "same receptors read alone")):
        bars(ax, part[part.grouping == grouping].sort_values("target_genes"),
             "target_genes", fmt, "k", label)
    ax.set(xlabel="g, mean genes per cell (target)",
           title=f"conc_std = {cs}, nu = {nu(cs):.2f}")
    ax.grid(alpha=.2)
axes[0][0].set_ylabel("MI [bits]")
axes[0][-1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
