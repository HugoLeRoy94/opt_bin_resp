#!/usr/bin/env python3
"""dilution measurements. overnight.py calls test_sweep after training; run this
alone to (re)measure finished sweeps.

Per run, three files:
    test_pool.json      the run's receptors thresholded at 0.5 and read one by
                        one, codewords counted: MI before mixing, same receptors
    test_kt.json        KT lower and upper bounds on the MI of the run's outputs
                        (cells, or receptors in a separate run)
    test_counting.json  grouped counting, cell runs whose projected counting
                        bias is below COUNTING_MAX_BIAS only

    python -m tasks.dilution.test --prefix dilution_
"""
import argparse
from pathlib import Path

import torch

from analysis.load import load_model
from estimate.counting import SymbolCounter
from tasks._lib.measure import measure_run
from tasks.dilution._common import (
    COUNTING_BATCH, COUNTING_CHUNK, KT_BATCH, KT_CHUNK, POOL_CHUNK, POOL_SAMPLES,
    counting_allowed)
from train.io import RunLogger, find_sweeps, is_finished, load_config


@torch.no_grad()
def measure_pool(run_dir, samples=POOL_SAMPLES, chunk=POOL_CHUNK, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    env, physics, receptor_indices, _readout = load_model(run_dir, device=device)
    env.bind_receptors(receptor_indices)
    R = receptor_indices.shape[0]
    counter = SymbolCounter(radices=[2] * R)
    n = 0
    while n < samples:
        b = min(chunk, samples - n)
        E, concs, _ = env.sample_batch(b)
        counter.update((physics(E, concs, env.composition) > 0.5).long())
        n += b
    plugin, mm, unique, _log2n, missing = counter.entropy()
    RunLogger(run_dir).save_results(
        {"pool_entropy_plugin": [plugin], "pool_entropy_mm": [mm],
         "pool_unique": [unique], "pool_missing_mass": [missing],
         "pool_samples": [n], "pool_size": [R]}, "pool")


def test_sweep(sweep_root, device=None, overwrite=False):
    sweep_root = Path(sweep_root)
    for path in sorted(sweep_root.rglob("config.json")):
        run_dir = path.parent
        if not is_finished(run_dir):
            continue
        config = load_config(run_dir)
        name = run_dir.relative_to(sweep_root)

        def todo(label):
            return overwrite or not (run_dir / f"test_{label}.json").is_file()

        if todo("pool"):
            measure_pool(run_dir, device=device)
            print(f"  pool      {name}")
        if todo("kt"):
            measure_run(run_dir, ("mutual_information_kt", "mutual_information_kt_upper"),
                        KT_BATCH, KT_CHUNK, device, "kt")
            print(f"  kt        {name}")
        if (config.is_cell_mode() and counting_allowed(config.n_cells)
                and todo("counting")):
            measure_run(run_dir, ("grouped_counting",), COUNTING_BATCH,
                        COUNTING_CHUNK, device, "counting")
            print(f"  counting  {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/dilution")
    p.add_argument("--prefix", nargs="+", default=["dilution_"])
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    root = Path(a.data_root)
    for prefix in a.prefix:
        sweeps = [s for s in find_sweeps(root) if s.name.startswith(prefix)]
        if not sweeps:
            raise FileNotFoundError(f"No sweep under {root} starting with {prefix!r}.")
        for s in sweeps:
            print(f"\n{s.name}")
            test_sweep(s, a.device, a.overwrite)
