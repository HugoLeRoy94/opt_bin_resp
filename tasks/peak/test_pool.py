#!/usr/bin/env python3
"""peak measurement: MI_pool, the information in the pool receptors read one by one.

Works on every arm. In a cell run it ignores the readout: the receptors of the
pool are thresholded at 0.5 (equivalently ln c > ln EC50, whatever T) and their
codewords counted. Then L = MI_pool - MI_cell. The identity is exact for hard
receptors, approximate at T = 0.05 because the cells see the soft open
probability.

Budget. One ligand per sniff, so for a fixed ligand the receptors switch on in
a fixed order as concentration rises: at most L (R + 1) codewords, about 8e4 at
L = 130 ligands and R = 605 receptors. 2^23 samples leave about 100 per
codeword in the worst case. Check pool_missing_mass anyway.

Writes test_pool.json beside each run's config.

    python -m tasks.peak.test_pool
"""
import argparse
from pathlib import Path

import torch

from analysis.load import load_model
from estimate.counting import SymbolCounter
from train.io import RunLogger, find_sweeps, is_finished

LABEL = "pool"
BATCH_SIZE = 2 ** 23
CHUNK = 2 ** 15


@torch.no_grad()
def measure_run(run_dir, batch_size=BATCH_SIZE, chunk=CHUNK, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    env, physics, receptor_indices, _readout = load_model(run_dir, device=device)
    env.bind_receptors(receptor_indices)
    R = receptor_indices.shape[0]
    counter = SymbolCounter(radices=[2] * R)
    n = 0
    while n < batch_size:
        b = min(chunk, batch_size - n)
        E, concs, _ = env.sample_batch(b)
        counter.update((physics(E, concs, env.composition) > 0.5).long())
        n += b
    plugin, mm, unique, _log2n, missing = counter.entropy()
    return {"pool_entropy_plugin": [plugin], "pool_entropy_mm": [mm],
            "pool_unique": [unique], "pool_missing_mass": [missing],
            "pool_samples": [n], "pool_size": [R]}


def main(data_root, prefixes, batch_size, device, overwrite):
    root = Path(data_root)
    done = 0
    for prefix in prefixes:
        sweeps = [p for p in find_sweeps(root) if p.name.startswith(prefix)]
        if not sweeps:
            raise FileNotFoundError(f"No sweep under {root} starting with {prefix!r}.")
        for sweep_root in sweeps:
            for path in sorted(sweep_root.rglob("config.json")):
                run_dir = path.parent
                if not is_finished(run_dir):
                    continue
                if not overwrite and (run_dir / f"test_{LABEL}.json").is_file():
                    continue
                results = measure_run(run_dir, batch_size, device=device)
                RunLogger(run_dir).save_results(results, LABEL)
                done += 1
                print(f"  [{done}] {run_dir.relative_to(root)}  "
                      f"R={results['pool_size'][0]}  "
                      f"H={results['pool_entropy_mm'][0]:.2f}  "
                      f"missing={results['pool_missing_mass'][0]:.1e}")
    print(f"\nmeasured {done} run(s) as {LABEL!r}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", default="data/peak")
    p.add_argument("--prefix", nargs="+", default=["peak_"])
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    main(a.data_root, a.prefix, a.batch_size, a.device, a.overwrite)
