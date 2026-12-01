# %%
"""peak: MI_cell = MI_pool - L against g, genes per cell.

Left: MI_cell (filled, solid) and MI_pool (hollow, dashed) per cell arm, and
the receptor arm (the best MI of the heteromer pool, read one receptor at a
time). Right: L = MI_pool - MI_cell. The maximum of MI_cell is where the
slopes of MI_pool and L are equal.

Band: 1 sd across independently drawn worlds.
"""
import matplotlib.pyplot as plt

from analysis.load import across_replicates, runs

GOAL = "peak"
CELL = "mutual_information_grouped_counting_mm"
POOL = "pool_entropy_mm"
COLOURS = {"heteromers": "tab:blue", "homomers": "tab:orange", "receptors": "k"}

frame = runs(GOAL, latest_only=True)
frame = frame.assign(
    sweep_arm=frame["sweep"].str.replace(r"_\d{8}_\d{6}(_\d+)?$", "", regex=True)
                            .str.replace("^peak_", "", regex=True))
frame["arm"] = frame.sweep_arm.str.replace(r"_x\d+$", "", regex=True)
if CELL in frame and POOL in frame:
    frame["L"] = frame[POOL] - frame[CELL]
points = across_replicates(frame, keys=["sweep_arm", "arm", "g"])


def draw(ax, part, y, spec, colour, label, fill=True):
    part = part.dropna(subset=[y]).sort_values("g")
    if part.empty:
        return
    ax.plot(part.g, part[y], spec, color=colour, label=label,
            markerfacecolor=colour if fill else "none")
    ax.fill_between(part.g, part[f"{y} lo"], part[f"{y} hi"],
                    color=colour, alpha=.15, linewidth=0)


# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
for sweep_arm, part in points.groupby("sweep_arm"):
    arm = part.arm.iloc[0]
    colour = COLOURS.get(arm)
    if arm == "receptors":
        draw(left, part, POOL, "^-", colour, "receptors, pool read one by one")
        continue
    if CELL in part:
        draw(left, part, CELL, "o-", colour, f"{sweep_arm}, MI_cell")
    if POOL in part:
        draw(left, part, POOL, "o--", colour, f"{sweep_arm}, MI_pool", fill=False)
    if "L" in part:
        draw(right, part, "L", "o-", colour, sweep_arm)
left.set(xlabel="genes per cell, g", ylabel="MI [bits]")
right.set(xlabel="genes per cell, g", ylabel="L = MI_pool - MI_cell [bits]")
for ax in (left, right):
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
# ── is each estimate resolved? Good-Turing missing mass ──────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
for sweep_arm, part in points.groupby("sweep_arm"):
    colour = COLOURS.get(part.arm.iloc[0])
    for y, spec, name in (("grouped_counting_missing_mass", "o-", "cells"),
                          ("pool_missing_mass", "o--", "pool")):
        if y in part:
            draw(ax, part, y, spec, colour, f"{sweep_arm}, {name}",
                 fill=spec == "o-")
ax.set(xlabel="genes per cell, g", ylabel="missing mass", yscale="log")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
