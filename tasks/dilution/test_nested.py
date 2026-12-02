#!/usr/bin/env python3
"""dilution measurement: nested Monte Carlo bounds on the MI (estimate/nested_mc.py),
every finished run, cells and separate receptors alike.

Sizes. N inner sniffs estimate p(y); the lower bound cannot exceed
log2(N + 1), so N = 2^18 leaves room above the 16.3 bits of the largest
separate run. M outer sniffs set the statistical error (sem columns).
Check nested_self_weight: near 1 means N is too small for that run.

Writes test_nested.json beside each run's config.

    python -m tasks.dilution.test_nested
"""
import argparse
from pathlib import Path

import torch

from analysis.load import load_model
from estimate.nested_mc import nested_mc_mi
from train.io import RunLogger, find_sweeps, is_finished, load_config
from train.runner import Runner

LABEL = "nested"
INNER = 2 ** 18
OUTER = 2 ** 14
SNIFF_CHUNK = 1024


def build(run_dir, device):
    """Trained runner, as in tasks/_lib/measure.py::measure_run."""
    config = load_config(run_dir)
    runner = Runner(config, logger=None, device=device)
    runner.build(verbose=False)
    env, physics, _indices, readout = load_model(run_dir, device=runner.device)
    runner.env.load_state_dict(env.state_dict())
    runner.physics.load_state_dict(physics.state_dict())
    runner.physics.temperature = config.temperature
    if runner.readout is not None and readout is not None:
        runner.readout.load_state_dict(readout.state_dict())
    runner.env.bind_receptors(runner.receptor_indices)
    return runner


@torch.no_grad()
def firing(runner, n, chunk=SNIFF_CHUNK):
    """(n, C) firing probabilities of n fresh sniffs."""
    out = []
    for i0 in range(0, n, chunk):
        E, concs, _ = runner.env.sample_batch(min(chunk, n - i0))
        out.append(runner._activity(runner.physics, E, concs,
                                    runner.receptor_indices, runner.env).float())
    return torch.cat(out)


def measure(run_dir, inner, outer, device):
    runner = build(run_dir, device)
    results = nested_mc_mi(firing(runner, outer), firing(runner, inner))
    RunLogger(run_dir).save_results({k: [v] for k, v in results.items()}, LABEL)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default="data/dilution")
    p.add_argument("--prefix", nargs="+", default=["dilution_"])
    p.add_argument("--inner", type=int, default=INNER)
    p.add_argument("--outer", type=int, default=OUTER)
    p.add_argument("--device", default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    root = Path(a.data_root)
    for prefix in a.prefix:
        sweeps = [s for s in find_sweeps(root) if s.name.startswith(prefix)]
        if not sweeps:
            raise FileNotFoundError(f"No sweep under {root} starting with {prefix!r}.")
        for s in sweeps:
            print(f"\n{s.name}  ->  test_{LABEL}.json  (N = {a.inner:,}, M = {a.outer:,})")
            for path in sorted(s.rglob("config.json")):
                run_dir = path.parent
                if not is_finished(run_dir):
                    continue
                if not a.overwrite and (run_dir / f"test_{LABEL}.json").is_file():
                    continue
                r = measure(run_dir, a.inner, a.outer, a.device)
                print(f"  {run_dir.relative_to(s)}  "
                      f"MI in [{r['mutual_information_nested_lower']:.2f}, "
                      f"{r['mutual_information_nested_upper']:.2f}]  "
                      f"self_weight={r['nested_self_weight']:.3f}")
