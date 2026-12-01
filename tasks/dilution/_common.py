"""Everything the dilution task shares.

QUESTION. Take a fixed set of receptors and read them through cells that mix
them, more and more. How fast does the MI fall, and does a more heteromerized
set stay above a less heteromerized one at every level of mixing?

RECEPTOR SETS. G = 4 genes, rings of k_sub = 5 subunits. Set n holds every
receptor built from at most n distinct genes:

    n          1    2    3    4
    receptors  4   40  160  208

GROUPINGS of one set, each a separate trained run:
    separate   receptor mode, every receptor read alone (the figure_ratio limit)
    random     receptors shuffled and split into ceil(R / m) cells of about m
               receptors, each receptor in exactly one cell. m in powers of 4,
               up to m = R (one cell holding everything)
    genes      one cell per gene set of size h, holding the receptors of the set
               whose genes all lie in it, for h = max(n, 2) .. G - 1. h = 1 is
               the separate run and h = G is the one-cell random run, so both
               are not repeated.

Every cell is one copy, and receptors in a cell have equal shares. Dilution
rate: m_eff = 1 / sum_r w_r^2 per cell (w_r = share of receptor r), averaged
over cells. With equal shares it is the number of receptors in the cell.

ENVIRONMENT. figure_ratio (analytic_baseline) settings, with 1000 ligands
instead of 10000 so that 160 and 208 receptors fit in memory. nu (spread of
receptor thresholds over the ligand spread) is varied through conc_std, one
value per session. Epochs follow figure_ratio's rule, 600 R + 2000, with R the
receptor count of the set, so every point of one curve gets the same training.
"""
import math
import time
from itertools import combinations

import numpy as np

from model.cells import CellArray
from tasks._lib import theory as T
from tasks._lib.budget import projected_counting_bias
from tasks.analytic_baseline.train_sweep_R import (
    CONC_MEAN, D_DEFAULT, EMAX, K_SUB, LAMBDA, SIGMA, TEMPERATURE)
from train.batching import suggest
from train.config import sweep
from train.sweep import Sweep

G = 4
N_LIGANDS = 1000
SETS = (1, 2, 3, 4)
CONC_STD = (1.7372, 0.2171)         # largest and smallest nu of figure_ratio
EPOCHS_PER_RECEPTOR = 600
EPOCHS_BASE = 2000
GPU_GB = 80.0

# Tests, run by the same session once training is done.
POOL_SAMPLES = 2 ** 23              # receptors thresholded and counted
POOL_CHUNK = 2 ** 12
KT_BATCH = 8192
KT_CHUNK = 2048
COUNTING_BATCH = 2 ** 26
COUNTING_CHUNK = 512
# Counting runs only where its projected bias is below this. The projection
# assumes every cell fires half the time (1 bit of noise per cell), the worst
# case, since mixed cells fire near their fraction of open receptors.
COUNTING_MAX_BIAS = 0.1

BASE = dict(
    n_genes=G, n_families=1, n_ligands=N_LIGANDS, latent_dim=D_DEFAULT,
    family_spread=SIGMA, average_family_distance=1.0,
    distribution_type="gaussian", observation_noise_sigma=0.0,
    initial_temperature="auto",
    n_presence_blocks=1, mu_sources=1, mu_ligands_per_source=1e-6,
    block_shared_conc_mean=False, shared_unit_energies=True,
    max_energy=EMAX, conc_mean=CONC_MEAN,
    k_sub=K_SUB, temperature=TEMPERATURE, kernel_params=(LAMBDA,),
    mi="kt", grouped=False, lr=0.01, per_epoch_measure=False,
    recompute_backward=True, measurement_fns=(),
)


def receptor_set(n):
    """Every receptor built from at most n of the G genes."""
    gene_sets = list(combinations(range(G), n))
    return CellArray(gene_sets, K_SUB).receptor_indices.tolist()


def random_steps(R):
    """m = 2 for the 4-receptor set, else powers of 4 below R, then R."""
    if R <= 4:
        return [2, R]
    return [4 ** k for k in range(1, 10) if 4 ** k < R] + [R]


def random_cells(receptors, m):
    """Shuffle (unseeded) and split into ceil(R / m) cells of nearly equal size."""
    order = np.random.permutation(len(receptors))
    parts = np.array_split(order, math.ceil(len(receptors) / m))
    return [[receptors[i] for i in part] for part in parts]


def gene_cells(receptors, h):
    """One cell per gene set of size h, holding the receptors inside it."""
    return [[r for r in receptors if set(r) <= set(genes)]
            for genes in combinations(range(G), h)]


def m_eff(cells):
    """Mean over cells of 1 / sum w^2, with equal shares inside a cell."""
    return float(np.mean([len({tuple(r) for r in cell}) for cell in cells]))


def design(sets):
    """One row per run: the set, the grouping, and the cells (None if separate)."""
    rows = []
    for n in sets:
        receptors = receptor_set(n)
        R = len(receptors)
        rows.append(dict(n=n, R=R, grouping="separate", step=1, cells=None,
                         receptors=receptors))
        for m in random_steps(R):
            rows.append(dict(n=n, R=R, grouping="random", step=m,
                             cells=random_cells(receptors, m), receptors=receptors))
        for h in range(max(n, 2), G):
            rows.append(dict(n=n, R=R, grouping="genes", step=h,
                             cells=gene_cells(receptors, h), receptors=receptors))
    return rows


def counting_allowed(n_cells):
    bias, _, _ = projected_counting_bias([(c,) for c in range(n_cells)],
                                         COUNTING_BATCH, firing_p=0.5)
    return bias < COUNTING_MAX_BIAS


def build(conc_std, sets):
    rows = design(sets)
    budget = int(GPU_GB * (1 << 30))
    configs = []
    for row in rows:
        tags = dict(receptors_genes=row["n"], grouping=row["grouping"],
                    step=row["step"])
        epochs = EPOCHS_PER_RECEPTOR * row["R"] + EPOCHS_BASE
        if row["cells"] is None:
            b = suggest(row["R"], "kt", n_ligands=N_LIGANDS, k_sub=K_SUB,
                        mem_budget_bytes=budget, recompute_backward=True)
            extra = dict(receptor_indices=row["receptors"], eval_chunk_size=4096)
        else:
            b = suggest(len(row["cells"]), "kt", n_ligands=N_LIGANDS, k_sub=K_SUB,
                        mem_budget_bytes=budget, recompute_backward=True,
                        n_physics_receptors=row["R"])
            extra = dict(cell_receptors=row["cells"], eval_chunk_size=COUNTING_CHUNK)
        configs.append(dict(BASE, conc_std=conc_std, epochs=epochs, tags=tags,
                            batch_size=b["batch_size"],
                            test_batch_size=b["test_batch_size"], **extra))
    runs = [sweep(c)[0] for c in configs]
    return rows, runs


def nu(conc_std):
    return T.nu_from_columns(D_DEFAULT, SIGMA, LAMBDA, EMAX, conc_std)


def report(conc_std, rows, runs):
    print(f"\ndilution: conc_std = {conc_std}, nu = {nu(conc_std):.3f}, "
          f"{len(runs)} runs, {sum(r.epochs for r in runs):,} epochs in total")
    print(f"  {'genes':>5} {'R':>4} {'grouping':>9} {'m/h':>4} {'cells':>5} "
          f"{'m_eff':>6} {'epochs':>7} {'batch':>6} {'counting':>8}")
    for row, run in zip(rows, runs):
        cells = row["cells"]
        n_cells = "-" if cells is None else len(cells)
        meff = 1.0 if cells is None else m_eff(cells)
        counting = "-" if cells is None else ("yes" if counting_allowed(len(cells)) else "no")
        print(f"  {row['n']:>5} {row['R']:>4} {row['grouping']:>9} {row['step']:>4} "
              f"{n_cells:>5} {meff:>6.1f} {run.epochs:>7} {run.batch_size:>6} "
              f"{counting:>8}")


def sweep_name(conc_std, sets):
    return f"dilution_cs{conc_std}_sets{''.join(map(str, sets))}"


def train(conc_std, sets, data_root):
    rows, runs = build(conc_std, sets)
    report(conc_std, rows, runs)
    name = sweep_name(conc_std, sets)
    start = time.time()
    root = Sweep(runs, name=name, data_root=data_root).execute()
    hours, rest = divmod(time.time() - start, 3600)
    print(f"\n{name}: {len(runs)} runs trained in {int(hours)}h {int(rest // 60)}m "
          f"-> {root}")
    return root
