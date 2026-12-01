"""Everything the three peak arms share. Each arm script states only what it is.

peak asks why the cell MI has a maximum in g, the number of genes per cell.
For every trained cell model

    MI_cell = MI_pool - L

MI_pool  information in the pool receptors read one by one (test_pool.py)
MI_cell  information in the cells (test_counting.py)
L        what the cells lose by pooling their receptors

The maximum of MI_cell(g) sits where the slopes of MI_pool(g) and L(g) are equal.

DESIGN. Cyclic gene sets: cell type i expresses genes i, i+1, ..., i+g-1 mod G.
For every g there are G distinct types, every gene sits in g types and coverage
is complete, so only g changes. Each type has COPIES identical cells.

    g      1   2    3    4
    pool   5  35  215  605      (G = 5, k_sub = 5, heteromers)

ARMS
    heteromers  each cell builds its full repertoire, multinomial abundance
    homomers    each cell holds only the homomers of its genes, pool = G
    receptors   every pool receptor read on its own (receptor mode), the best
                MI that pool can give. Only where the pool has at most
                MAX_RECEPTORS receptors, since larger arrays do not train.

ENVIRONMENT. The fig2 single-ligand category, constants imported from fig2 so
the two tasks stay comparable. Worlds are drawn independently by every arm and
never shared.
"""
import time

import numpy as np

from model.cells import CellArray
from tasks._lib.budget import counting_budget_report
from tasks._lib.repertoires import heterogeneous_conc_means, homomers_only
from tasks.fig2 import _common as fig2
from train.batching import suggest
from train.config import sweep
from train.sweep import Sweep

ARMS = ("heteromers", "homomers", "receptors")

G = 5
GENES_PER_CELL = (1, 2, 3, 4)       # g = G gives one cell type only
COPIES = 6                          # cells per type: C = G * COPIES = 30, as fig2
WORLDS = 3
MAX_RECEPTORS = 50

# Receptor arm only: epochs grow with R (analytic_baseline rule).
EPOCHS_PER_RECEPTOR = 600
EPOCHS_BASE = 2000
GPU_GB = 80.0

ENV = dict(
    n_genes=G, n_families=fig2.N_FAMILIES,
    average_family_distance=fig2.FAMILY_DIST,
    distribution_type="gaussian", observation_noise_sigma=0.0,
    n_presence_blocks=1, mu_sources=1.0,
    mu_ligands_per_source=fig2.SINGLE_LIGAND_MU,
    block_shared_conc_mean=False,
    k_sub=fig2.K_SUB, temperature=fig2.TEMPERATURE, kernel_params=(1.0,),
    max_energy=fig2.EMAX, initial_temperature=fig2.INIT_TEMPERATURE,
    lr=fig2.LR, mi=fig2.MI, grouped=False, per_epoch_measure=False,
)

CELLS = dict(
    measurement_fns=("grouped_counting",), epochs=fig2.EPOCHS,
    batch_size=fig2.BATCH_SIZE, test_batch_size=fig2.TEST_BATCH_SIZE,
    eval_chunk_size=fig2.EVAL_CHUNK_SIZE, cell_stoichiometry="multinomial",
    cell_pool_chunk=fig2.CELL_POOL_CHUNK, recompute_backward=True,
)


def cyclic_gene_sets(n_genes, g, copies):
    """G cyclic windows of g genes, each repeated `copies` times."""
    types = [tuple(sorted((i + j) % n_genes for j in range(g))) for i in range(n_genes)]
    return tuple(t for t in types for _ in range(copies))


def heteromer_pool(gene_sets):
    """Every distinct receptor the cells build, in CellArray's order."""
    return CellArray(gene_sets, fig2.K_SUB).receptor_indices.tolist()


def draw_worlds(n_worlds):
    """One chemistry per world, drawn fresh. Never seeded."""
    worlds = []
    for _ in range(n_worlds):
        n_ligands = int(np.random.randint(*fig2.N_LIGANDS_RANGE))
        worlds.append(dict(
            latent_dim=int(np.random.randint(*fig2.LATENT_DIM_RANGE)),
            n_ligands=n_ligands,
            family_spread=float(np.random.uniform(*fig2.FAMILY_SPREAD_RANGE)),
            conc_std=(fig2.CONC_STD,) * n_ligands,
            conc_mean=heterogeneous_conc_means(
                1, n_ligands, fig2.CONC_SPAN, int(np.random.randint(1 << 30)))[0]))
    return worlds


def design(arm, n_worlds, copies):
    rows = []
    for w, world in enumerate(draw_worlds(n_worlds)):
        for g in GENES_PER_CELL:
            sets = cyclic_gene_sets(G, g, copies)
            pool = heteromer_pool(sets)
            if arm == "receptors" and len(pool) > MAX_RECEPTORS:
                continue
            rows.append(dict(world=w, g=g, gene_sets=sets, pool=pool, **world))
    return rows


def build(arm, n_worlds=WORLDS, copies=COPIES):
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}.")
    rows = design(arm, n_worlds, copies)
    world_axes = {k: [r[k] for r in rows]
                  for k in ("latent_dim", "n_ligands", "family_spread",
                            "conc_std", "conc_mean")}
    tags = [dict(g=r["g"]) for r in rows]

    if arm == "receptors":
        budget = int(GPU_GB * (1 << 30))
        batches = [suggest(len(r["pool"]), "kt", n_ligands=r["n_ligands"],
                           k_sub=fig2.K_SUB, mem_budget_bytes=budget) for r in rows]
        base = dict(ENV, measurement_fns=("codeword_entropy",), eval_chunk_size=4096)
        runs = sweep(base, **world_axes, tags=tags,
                     receptor_indices=[r["pool"] for r in rows],
                     epochs=[EPOCHS_PER_RECEPTOR * len(r["pool"]) + EPOCHS_BASE
                             for r in rows],
                     batch_size=[b["batch_size"] for b in batches],
                     test_batch_size=[b["test_batch_size"] for b in batches])
    else:
        # Refuses to launch if sampled counting cannot resolve this design.
        counting_budget_report(rows, fig2.FINAL_BATCH_SIZE)
        repertoire = ({"cell_gene_sets": [r["gene_sets"] for r in rows]}
                      if arm == "heteromers" else
                      {"cell_receptors": [homomers_only(r["gene_sets"], fig2.K_SUB)
                                          for r in rows]})
        runs = sweep(dict(ENV, **CELLS), **world_axes, tags=tags, **repertoire)
    return rows, runs


def report(arm, rows, runs):
    print(f"\npeak/{arm}: {len(runs)} runs")
    print(f"  {'w':>2} {'g':>2} {'cells':>6} {'types':>6} {'pool':>5} "
          f"{'D':>3} {'L':>4} {'spread':>7} {'epochs':>7} {'batch':>6}")
    for row, run in zip(rows, runs):
        cells = "-" if arm == "receptors" else len(row["gene_sets"])
        print(f"  {row['world']:>2} {row['g']:>2} {cells:>6} "
              f"{len(set(row['gene_sets'])):>6} {len(run.receptor_indices):>5} "
              f"{run.latent_dim:>3} {run.n_ligands:>4} {run.family_spread:>7.3f} "
              f"{run.epochs:>7} {run.batch_size:>6}")


def sweep_name(arm, copies):
    return "peak_receptors" if arm == "receptors" else f"peak_{arm}_x{copies}"


def launch(arm, data_root, dry_run=False, n_worlds=WORLDS, copies=COPIES):
    rows, runs = build(arm, n_worlds, copies)
    if dry_run:
        report(arm, rows, runs)
        return
    name = sweep_name(arm, copies)
    start = time.time()
    root = Sweep(runs, name=name, data_root=data_root).execute()
    hours, rest = divmod(time.time() - start, 3600)
    minutes, seconds = divmod(rest, 60)
    print(f"\n{name}: {len(runs)} runs in {int(hours)}h {int(minutes)}m "
          f"{seconds:.0f}s -> {root}")


def cli(arm, doc):
    import argparse
    p = argparse.ArgumentParser(description=doc,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/peak")
    p.add_argument("--worlds", type=int, default=WORLDS,
                   help="independently drawn chemistries")
    if arm != "receptors":
        p.add_argument("--copies", type=int, default=COPIES,
                       help="identical cells per type")
    p.add_argument("--dry_run", action="store_true",
                   help="print the design and the budget projection, run nothing")
    a = p.parse_args()
    launch(arm, a.data_root, a.dry_run, a.worlds, getattr(a, "copies", COPIES))
