"""Shared settings of the asym_multichannel_analytic training scripts.

Everything not under test is copied from analytic_baseline/train_sweep_R.py, so
the closed form of homomer_array_mi_v3.tex applies unchanged: one Gaussian
cloud, one ligand per sniff, no observation noise, homomers sharing one E_base.
"""
import time

from tasks._lib import theory as T
from train.batching import suggest
from train.config import sweep
from train.sweep import Sweep

GOAL = "asym_multichannel_analytic"
LN10 = T.LN10
D = 8
LAMBDA = 4.0
EMAX = 10.0
SIGMA = 1.0                     # isotropic per-coordinate spread, tr(Sigma) = D
R_DEFAULT = list(range(1, 10))  # up to D + 1
# The baseline's low and high nu (0.67, 1.68), as their log10 conc_std.
CONC_STD_LEVELS = [0.2171, 0.8686]
TEMPERATURE = 0.005
N_LIGANDS = 10000
K_SUB = 5

BASE = dict(
    n_families=1, n_ligands=N_LIGANDS, latent_dim=D,
    average_family_distance=1.0, distribution_type="gaussian",
    observation_noise_sigma=0.0,
    initial_temperature="auto",
    n_presence_blocks=1, mu_sources=1, mu_ligands_per_source=1e-6,
    block_shared_conc_mean=False,
    shared_unit_energies=True,
    max_energy=EMAX, conc_mean=0.0,
    k_sub=K_SUB, temperature=TEMPERATURE, kernel_params=(LAMBDA,),
    mi="kt", grouped=False, lr=0.01, per_epoch_measure=False,
    eval_chunk_size=4096,
    measurement_fns=("codeword_entropy",),
)


def nu_levels():
    """Target nu of each baseline level, the isotropic closed form."""
    return [T.lambert_optimum(T.Params(D, SIGMA, LAMBDA, EMAX, cs * T.LN10))["nu_min"]
            for cs in CONC_STD_LEVELS]


def build_and_run(rows, epochs_per_R, epochs_base, gpu_gb, name, data_root, dry_run):
    """rows: one dict of per-run Config fields per run, replicates included.

    The global RNG advances run to run, so every replicate is an independent
    environment.
    """
    budget = int(gpu_gb * (1 << 30))
    batches = [suggest(r["n_genes"], "kt", n_ligands=N_LIGANDS, k_sub=K_SUB,
                       mem_budget_bytes=budget) for r in rows]
    axes = {k: [r[k] for r in rows] for k in rows[0]}
    axes["epochs"] = [int(epochs_per_R * r["n_genes"] + epochs_base) for r in rows]
    axes["batch_size"] = [b["batch_size"] for b in batches]
    axes["test_batch_size"] = [b["test_batch_size"] for b in batches]
    runs = sweep(BASE, **axes)
    print(f"\n{len(runs)} runs")
    if dry_run:
        return runs
    start = time.time()
    root = Sweep(runs, name=name, data_root=data_root).execute()
    hours, rest = divmod(time.time() - start, 3600)
    print(f"\n{name}: {len(runs)} runs in {int(hours)}h {rest / 60:.0f}m -> {root}")
    return runs
