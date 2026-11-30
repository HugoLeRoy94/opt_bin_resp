#!/usr/bin/env python3
"""fig2 measurement: WITHIN-CELL MIXING. Exploratory, safe to delete.

A cell's firing probability is the abundance-weighted average of its receptors'
open probabilities:

    drive_c(x) = sum_r w_cr p_r(x)

If every receptor in the cell responds the same way to every sniff, the cell is
one clean detector however many receptors it holds. If they disagree, the cell
averages detectors that are tuned to different things and its output is a blur.
This measures that disagreement:

    mixing_c = mean over sniffs x of [ sum_r w_cr ( p_r(x) - drive_c(x) )^2 ]

the abundance-weighted variance of receptor activation inside the cell, averaged
over sniffs. Zero is a clean cell.

WHY NOT COUNT RECEPTORS. A combinatorial proxy (the spread of receptors' pocket
compositions) says a 625-receptor heteromer cell is three times LESS mixed than
a 2-receptor homomer cell, because multinomial assembly puts 62.5% of a two-gene
cell's abundance on the balanced 3:2 and 2:3 compositions, which are nearly
identical to each other. But that proxy treats every pocket as equally distinct,
while the optimizer chooses where pockets sit in the latent space. Two pockets
placed close together are not really different receptors. This measurement uses
the trained response instead, so the learned geometry is included.

Reported alongside, because mixing alone is not interpretable without a scale:

    drive_variance   how much a cell's own output varies across sniffs (signal)
    clean_fraction   drive_variance / (drive_variance + mixing)
    between_cells    variance of drive ACROSS cells within a sniff, which is
                     what makes two cells distinguishable in the first place

Writes test_mixing.json beside each run's config, next to test_counting.json and
test_kt.json. It touches nothing in estimate/ or train/: delete this one file and
the JSONs to remove the experiment.

    python -m tasks.fig2.test_mixing
    python -m tasks.fig2.test_mixing --prefix fig2_            # every fig2 arm
"""
import argparse
import json
from pathlib import Path

import torch

from analysis.load import load_model
from train.io import RunLogger, is_finished, load_config

# The single-ligand arms first: one ligand per sniff is the easiest case to
# reason about, with no mixture aggregation on top of the cell averaging.
PREFIX = ["fig2_single_ligand_"]
BATCH_SIZE = 2 ** 14
CHUNK = 512


@torch.no_grad()
def measure_run(run_dir, batch_size=BATCH_SIZE, chunk=CHUNK, device=None):
    config = load_config(run_dir)
    env, physics, receptor_indices, readout = load_model(run_dir, device=device or "cpu")
    if readout is None:
        return None                      # receptor-mode run: no cells, no mixing
    env.bind_receptors(receptor_indices)
    physics.temperature = config.temperature
    W = readout.W                        # (C, R_pool), rows sum to 1

    n, s1, s2, sq, cross = 0, None, None, None, None
    for _ in range(max(1, batch_size // chunk)):
        E, concs, _ = env.sample_batch(chunk)
        p = physics(E, concs, env.composition)        # (B, R_pool) receptor activity
        drive = p @ W.T                               # (B, C) what the cell reports
        # sum_r w_cr p_r^2 minus drive^2 is the weighted variance within the cell,
        # because the weights already sum to one.
        within = (p * p) @ W.T - drive * drive        # (B, C)
        s1 = drive.sum(0) if s1 is None else s1 + drive.sum(0)
        sq = (drive * drive).sum(0) if sq is None else sq + (drive * drive).sum(0)
        s2 = within.sum(0) if s2 is None else s2 + within.sum(0)
        b = drive.var(dim=1, unbiased=False).sum()
        cross = b if cross is None else cross + b
        n += drive.shape[0]

    mixing = s2 / n                                   # (C,)
    drive_var = sq / n - (s1 / n) ** 2                # (C,)
    clean = drive_var / (drive_var + mixing + 1e-12)
    return {
        "mixing_mean": [float(mixing.mean())],
        "mixing_max": [float(mixing.max())],
        "drive_variance_mean": [float(drive_var.mean())],
        "clean_fraction_mean": [float(clean.mean())],
        "between_cell_variance": [float(cross / n)],
        "mixing_per_cell": [[float(x) for x in mixing]],
        "n_cells": [int(W.shape[0])],
        "n_receptors": [int(W.shape[1])],
    }


def main(data_root, prefixes, batch_size, device, overwrite):
    root = Path(data_root)
    done = 0
    for sweep in sorted(root.iterdir()):
        if not sweep.is_dir() or not any(sweep.name.startswith(p) for p in prefixes):
            continue
        for path in sorted(sweep.rglob("config.json")):
            run_dir = path.parent
            if not is_finished(run_dir):
                continue
            if not overwrite and (run_dir / "test_mixing.json").is_file():
                continue
            results = measure_run(run_dir, batch_size, device=device)
            if results is None:
                continue
            RunLogger(run_dir).save_results(results, "mixing")
            done += 1
            print(f"  [{done}] {run_dir.relative_to(root)}  "
                  f"mixing={results['mixing_mean'][0]:.4f}  "
                  f"clean={results['clean_fraction_mean'][0]:.3f}")
    print(f"\n{done} runs measured.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/fig2")
    p.add_argument("--prefix", nargs="+", default=PREFIX)
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    main(a.data_root, a.prefix, a.batch_size, a.device, a.overwrite)
