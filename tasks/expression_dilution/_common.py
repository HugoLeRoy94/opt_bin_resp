"""Everything the expression_dilution task shares.

QUESTION. As cells express more genes (g, mean genes per cell), the receptors
they build grow in number (pool growth, raises MI) and each cell mixes more of
them (dilution, lowers MI). Separate the two.

For each g:
    expression  30 cells, gene sets drawn by the Bernoulli law (each gene
                expressed independently at probability p, p set so the mean
                genes per cell is g, empty cells redrawn). Every receptor a
                cell's genes allow, equal shares inside the cell.
    separate    the same receptors (the union over the 30 cells), receptor
                mode, every receptor read alone
    random      the same receptors shuffled and split into ceil(R / m) cells of
                about m receptors, each receptor in exactly one cell, equal
                shares. m in powers of 2 below R, then R (one cell)

Separate and random runs only for g <= CURVE_UP_TO. At G = 4 the 30 cells
already build all 208 receptors at g = 2, so past it the receptors no longer
grow and only the expression run is trained.

So each g gives one curve, MI against m_eff, for its own receptors, and the
expression run is one point at its own m_eff. Going from g to g', the vertical
step between curves at fixed m_eff is the pool growth, the slide along the
curve of g' is the dilution.

m_eff = 1 / sum_r w_r^2 per cell (w_r = share of receptor r), averaged over
cells. Environment, epochs and tests: as tasks/dilution.
"""
import time

import numpy as np

from model.cells import CellArray, build_cell_array
from tasks._lib.repertoires import bernoulli_gene_sets
from tasks.dilution._common import (
    BASE, CELL_EVAL_CHUNK, CONC_STD, EPOCHS_BASE, EPOCHS_PER_RECEPTOR, G, GPU_GB,
    K_SUB, N_LIGANDS, nu, random_cells)
from train.batching import suggest
from train.config import sweep
from train.sweep import Sweep

TARGETS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
CURVE_UP_TO = 2.0                   # regrouping curves only up to this g
N_CELLS = 30
STOICHIOMETRY = "uniform"


def random_steps(R):
    """Powers of 2 below R, then R."""
    return [2 ** k for k in range(1, 20) if 2 ** k < R] + [R]


def m_eff_of(config):
    """Mean over cells of 1 / sum w^2, from the run's own cells; 1 if no cells."""
    if not config.is_cell_mode():
        return 1.0
    cells = build_cell_array(
        repertoires=config.cell_receptors, k_sub=config.k_sub,
        n_genes=config.n_genes,
        gene_sets=None if config.cell_receptors is not None else config.cell_gene_sets,
        stoichiometry=config.cell_stoichiometry)
    return float((1.0 / (cells.W ** 2).sum(1)).mean())


def design(targets):
    """One row per run. Each g draws its gene sets once; its curve uses that pool."""
    rows = []
    for g in targets:
        sets, p, realised = bernoulli_gene_sets(G, N_CELLS, g,
                                                int(np.random.randint(1 << 30)))
        receptors = CellArray(sets, K_SUB, stoichiometry=STOICHIOMETRY
                              ).receptor_indices.tolist()
        R = len(receptors)
        common = dict(g=g, realised=realised, p=p, R=R, receptors=receptors)
        rows.append(dict(common, grouping="expression", step=0, gene_sets=sets,
                         cells=None))
        if g > CURVE_UP_TO:
            continue
        rows.append(dict(common, grouping="separate", step=1, gene_sets=None,
                         cells=None))
        for m in random_steps(R):
            rows.append(dict(common, grouping="random", step=m, gene_sets=None,
                             cells=random_cells(receptors, m)))
    return rows


def build(conc_std, targets):
    rows = design(targets)
    budget = int(GPU_GB * (1 << 30))
    configs = []
    for row in rows:
        tags = dict(target_genes=row["g"], grouping=row["grouping"], step=row["step"])
        epochs = EPOCHS_PER_RECEPTOR * row["R"] + EPOCHS_BASE
        if row["grouping"] == "separate":
            b = suggest(row["R"], "kt", n_ligands=N_LIGANDS, k_sub=K_SUB,
                        mem_budget_bytes=budget, recompute_backward=True)
            extra = dict(receptor_indices=row["receptors"], eval_chunk_size=4096)
        else:
            n_cells = N_CELLS if row["cells"] is None else len(row["cells"])
            b = suggest(n_cells, "kt", n_ligands=N_LIGANDS, k_sub=K_SUB,
                        mem_budget_bytes=budget, recompute_backward=True,
                        n_physics_receptors=row["R"])
            extra = (dict(cell_gene_sets=row["gene_sets"],
                          cell_stoichiometry=STOICHIOMETRY)
                     if row["grouping"] == "expression" else
                     dict(cell_receptors=row["cells"]))
            extra["eval_chunk_size"] = CELL_EVAL_CHUNK
        configs.append(dict(BASE, conc_std=conc_std, epochs=epochs, tags=tags,
                            batch_size=b["batch_size"],
                            test_batch_size=b["test_batch_size"], **extra))
    return rows, [sweep(c)[0] for c in configs]


def report(conc_std, rows, runs):
    print(f"\nexpression_dilution: conc_std = {conc_std}, nu = {nu(conc_std):.3f}, "
          f"{len(runs)} runs, {sum(r.epochs for r in runs):,} epochs in total")
    print(f"  {'g':>4} {'real':>5} {'p':>5} {'R':>4} {'grouping':>10} {'m':>4} "
          f"{'cells':>5} {'types':>5} {'m_eff':>6} {'epochs':>7} {'batch':>6}")
    for row, run in zip(rows, runs):
        sep = row["grouping"] == "separate"
        cells = "-" if sep else run.n_cells
        types = "-" if sep else len({tuple(gs) for gs in run.cell_gene_sets}) \
            if row["grouping"] == "expression" else run.n_cells
        print(f"  {row['g']:>4} {row['realised']:>5.2f} {row['p']:>5.2f} {row['R']:>4} "
              f"{row['grouping']:>10} {row['step']:>4} {cells:>5} {types:>5} "
              f"{m_eff_of(run):>6.1f} {run.epochs:>7} {run.batch_size:>6}")


def sweep_name(conc_std, targets):
    return f"expression_dilution_cs{conc_std}_g{'-'.join(f'{g:g}' for g in targets)}"


def train(conc_std, targets, data_root):
    rows, runs = build(conc_std, targets)
    report(conc_std, rows, runs)
    name = sweep_name(conc_std, targets)
    start = time.time()
    root = Sweep(runs, name=name, data_root=data_root).execute()
    hours, rest = divmod(time.time() - start, 3600)
    print(f"\n{name}: {len(runs)} runs trained in {int(hours)}h {int(rest // 60)}m "
          f"-> {root}")
    return root
