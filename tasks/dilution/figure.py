# %%
"""dilution: MI against m_eff, the mean number of receptors per cell.

One panel per conc_std (nu). One colour per receptor set (most genes per
receptor). Solid: random groups, dashed: gene groups. Both curves share the
separate-receptor point (m_eff = 1) and the one-cell point (m_eff = R).

MI of every run, separate receptors included: nested Monte Carlo (test_nested).
Dot: mean of the lower and upper bound. Bar: from the lower to the upper bound.
Second figure: the MI of each run's own receptors read one by one (test_pool),
to see how much training under mixing changed the receptors themselves.
Third figure: validity of the nested Monte Carlo, its bounds against the number
of inner sniffs N, one panel per conc_std and receptor set. Converged when the
dot stops moving and the bar closes as N grows.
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
NLO, NHI = "mutual_information_nested_lower", "mutual_information_nested_upper"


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
            mid = (c[NLO] + c[NHI]) / 2
            ax.errorbar(c.m_eff, mid, yerr=[mid - c[NLO], c[NHI] - mid],
                        fmt="o" + spec, color=colours[n], markersize=4, capsize=3,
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
# ── validity of the nested Monte Carlo: bounds against the inner sample size N ─
sizes = sorted(int(c[len("nested_lower_N"):]) for c in frame.columns
               if c.startswith("nested_lower_N"))
if not sizes:
    raise SystemExit("No nested_lower_N<n> columns: rerun test_nested with --overwrite.")
fig, axes = plt.subplots(len(stds), len(sets), figsize=(4 * len(sets), 3.5 * len(stds)),
                         sharex=True, squeeze=False)
for row, cs in zip(axes, stds):
    for ax, n in zip(row, sets):
        part = frame[(frame.conc_std == cs) & (frame.receptors_genes == n)]
        part = part.sort_values(["grouping", "step"])
        for k, (_, run) in enumerate(part.iterrows()):
            lo = np.array([run[f"nested_lower_N{s}"] for s in sizes])
            hi = np.array([run[f"nested_upper_N{s}"] for s in sizes])
            mid = (lo + hi) / 2
            ax.errorbar(sizes, mid, yerr=[mid - lo, hi - mid], fmt="o-",
                        color=plt.cm.tab10(k), markersize=3, capsize=2,
                        label=f"{run.grouping}, m_eff = {run.m_eff:.0f}")
        ax.set(title=f"nu = {nu(cs):.2f}, at most {n} genes")
        ax.set_xscale("log", base=2)
        ax.grid(alpha=.2)
        ax.legend(fontsize=6)
for ax in axes[-1]:
    ax.set_xlabel("inner sniffs N")
for row in axes:
    row[0].set_ylabel("MI [bits]")
plt.tight_layout()
plt.show()

# %%
