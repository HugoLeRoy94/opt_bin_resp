"""Re-measure trained runs. The test half of a task.

Training writes a checkpoint and stops. Measuring is separate because the
estimators want incompatible batch sizes:

    codeword counting  hard receptors only; needs B far above 2^H(Y).
    nested Monte Carlo cells or receptors; N inner sniffs well above 2^MI, the
                       firing noise is never sampled (estimate/nested_mc.py).
    KT bounds          cost O(B^2 * R), linear in the array size but QUADRATIC
                       in B. Happy with a modest batch, unhappy with a huge one.

Folding any of them into training would privilege it and force a retrain to
change it.

Each pass writes test_<label>.json into every run directory, so the estimators
sit side by side and analysis.load merges them into one row.
"""
import numpy as np
import torch

from analysis.load import load_model
from train.io import find_sweeps, is_finished
from train.runner import Runner


def trained_runner(run_dir, device=None):
    """A Runner built from the run's config, carrying its trained weights."""
    from train.io import load_config

    config = load_config(run_dir)
    runner = Runner(config, logger=None, device=device)
    runner.build(verbose=False)
    env, physics, _indices, readout = load_model(run_dir, device=runner.device)
    # Swap the trained weights into the runner's own components, so evaluate()
    # uses the loss and grouping it built rather than a second construction.
    runner.env.load_state_dict(env.state_dict())
    runner.physics.load_state_dict(physics.state_dict())
    runner.physics.temperature = config.temperature
    if runner.readout is not None and readout is not None:
        runner.readout.load_state_dict(readout.state_dict())
    runner.env.bind_receptors(runner.receptor_indices)
    return runner


def measure_run(run_dir, measurements, batch_size, eval_chunk_size=None,
                device=None, label="results"):
    """Measure one finished run and write test_<label>.json beside its config."""
    from train.io import RunLogger

    runner = trained_runner(run_dir, device)
    with torch.no_grad():
        results = runner.evaluate(measurements, batch_size, eval_chunk_size)

    # Provenance, not a measurement: how many samples THIS pass used. Two passes
    # legitimately differ here, so scope it to the label. Keys that are genuine
    # measurements stay unscoped, and load_run raises if two passes claim one.
    for key in ("response_evaluation_samples",):
        if key in results:
            results[f"{label}_samples"] = results.pop(key)
    results[f"{label}_batch_size"] = [batch_size]
    RunLogger(run_dir).save_results(results, label)
    return results


def measure_sweep(sweep_root, measurements, batch_size, label,
                  eval_chunk_size=None, device=None, overwrite=False):
    """Measure every finished run under one sweep root."""
    from pathlib import Path

    root = Path(sweep_root)
    done = 0
    for path in sorted(root.rglob("config.json")):
        run_dir = path.parent
        if not is_finished(run_dir):
            continue                       # interrupted: no checkpoint to measure
        if not overwrite and (run_dir / f"test_{label}.json").is_file():
            continue
        measure_run(run_dir, measurements, batch_size, eval_chunk_size, device, label)
        done += 1
        print(f"  [{done}] {run_dir.relative_to(root)}")
    return done


def measure_goal(data_root, prefixes, measurements, batch_size, label,
                 eval_chunk_size=None, device=None, overwrite=False):
    """Measure every sweep under data_root whose name starts with one of `prefixes`.

    Raises when a prefix matches nothing: a silent zero would look like a
    finished measurement pass that simply found nothing to do.
    """
    from pathlib import Path

    root = Path(data_root)
    total = 0
    for prefix in prefixes:
        sweeps = [p for p in find_sweeps(root) if p.name.startswith(prefix)]
        if not sweeps:
            raise FileNotFoundError(
                f"No sweep under {root} starting with {prefix!r}. Train it first.")
        for sweep_root in sweeps:
            print(f"\n{sweep_root.name}  ->  test_{label}.json  (B = {batch_size:,})")
            total += measure_sweep(sweep_root, measurements, batch_size, label,
                                   eval_chunk_size, device, overwrite)
    print(f"\nmeasured {total} run(s) as {label!r}")
    return total


def _exact_config(run_dir):
    """The run's config, after checking it is inside the exact model."""
    from train.io import load_config

    config = load_config(run_dir)
    assert (config.n_families == 1 and config.distribution_type == "gaussian"
            and config.observation_noise_sigma == 0 and config.shared_unit_energies
            ), f"{run_dir}: outside the exact model"
    return config


def _exact_inputs(run_dir):
    """Arguments of the estimate/exact.py estimators for one trained run."""
    _exact_config(run_dir)
    env, _physics, receptor_indices, _readout = load_model(run_dir)
    return _exact_inputs_env(env, receptor_indices)


def _exact_inputs_env(env, receptor_indices):
    """Arguments of the estimate/exact.py estimators for `env` with this array.

    Homomers go through the squared-distance path (w = None), heteromers
    through the pocket-fraction matrix w, shape (R, P), over the P distinct
    pockets of the array.
    """
    import math

    env.bind_receptors(receptor_indices)
    if (receptor_indices == receptor_indices[:, :1]).all():
        u, w = env.homomer_positions()[receptor_indices[:, 0]], None
    else:
        u, _ = env.pocket(env.pocket_pairs[:, 0], env.pocket_pairs[:, 1])
        w = (env.composition / receptor_indices.shape[1]).T.double().numpy()
    conc = env.concentration_model
    mu_c = conc.mu.double().cpu().numpy() * math.log(10)               # stored in log10
    sigma_c = conc.log_sigma.exp().double().cpu().numpy() * math.log(10)
    if (mu_c == mu_c[0]).all() and (sigma_c == sigma_c[0]).all():
        mu_c, sigma_c = float(mu_c[0]), float(sigma_c[0])                # one channel
    return dict(
        u=u.double().numpy(), w=w,
        m=env.family_latent[0].double().numpy(),
        sigma=np.asarray(env.family_spread, dtype=float),               # scalar or (D,)
        mu_c=mu_c, sigma_c=sigma_c,                                     # per-ligand channels
        e_base=env.base_energy_shared.item(),
        e_max=env.max_energy.item(),
        lam=env.kernel_params[0])


def _save(run_dir, results, label):
    from train.io import RunLogger
    RunLogger(run_dir).save_results({k: [float(v)] for k, v in results.items()}, label)


def measure_exact_run(run_dir, n_samples, n_chains, device=None, label="exact"):
    """Exact codeword entropy of one run against its continuous ligand cloud.

    See estimate/exact.py. Hard threshold, so H(Y|X) = 0 and this is the MI.
    """
    from estimate.exact import exact_codeword_entropy

    _save(run_dir, exact_codeword_entropy(**_exact_inputs(run_dir), n_samples=n_samples,
                                          n_chains=n_chains, device=device), label)


def measure_channels_run(run_dir, n_ligand, n_conc, n_chains, device=None,
                         label="channels"):
    """H(Y | l) and H(Y | s) of one run, for I(Y; l) and I(Y; s) against entropy_exact."""
    from estimate.exact import (exact_entropy_given_concentration,
                                exact_entropy_given_ligand)

    inputs = _exact_inputs(run_dir)
    results = exact_entropy_given_ligand(**inputs, n_samples=n_ligand, device=device)
    results.update(exact_entropy_given_concentration(
        **inputs, n_samples=n_conc, n_chains=n_chains, device=device))
    _save(run_dir, results, label)


@torch.no_grad()
def measure_frozen_run(run_dir, ratios, n_samples, n_chains, max_genes=None,
                       device=None, label="frozen"):
    """Exact entropy of heteromers added, untrained, to a trained homomer array.

    Both faces of every gene are set to its trained homomer position, so the
    pocket between genes i and j sits at the midpoint of homomers i and j, with
    the shared E_base. For each ratio r, a cascading array of R = r G receptors
    is drawn without seed (the G homomers, then 2-gene rings, then 3-gene ones)
    and measured as entropy_exact_frozen_r<r>. Ratios with R above the pool are
    skipped. The drawn arrays go to frozen_arrays.json beside the config.
    Returns False, writing nothing, when G > max_genes.
    """
    import json

    from estimate.exact import exact_codeword_entropy
    from model.arrays import build_heteromer_array, pool_size

    config = _exact_config(run_dir)
    G, k = config.n_genes, config.k_sub
    if max_genes is not None and G > max_genes:
        return False
    env, _physics, homomers, _readout = load_model(run_dir)
    assert homomers.shape[0] == G and (homomers == homomers[:, :1]).all(), \
        f"{run_dir}: not one homomer per gene"
    env.set_homomer_positions(torch.arange(G), env.homomer_positions().clone())

    results, arrays = {}, {}
    for r in ratios:
        if r * G > pool_size(G, k):
            continue
        array = build_heteromer_array(G, k, r * G, "cascading", seed=None)
        out = exact_codeword_entropy(**_exact_inputs_env(env, array),
                                     n_samples=n_samples, n_chains=n_chains,
                                     device=device)
        # entropy_exact, _sem, _samples -> entropy_exact_frozen_r<r>, _sem, _samples
        results.update({f"entropy_exact_frozen_r{r}{key[len('entropy_exact'):]}": v
                        for key, v in out.items()})
        arrays[r] = array.tolist()
    _save(run_dir, results, label)
    (run_dir / f"{label}_arrays.json").write_text(json.dumps(arrays))


def _each_run(data_root, prefixes, label, overwrite, measure, what):
    """measure(run_dir) on every finished, not yet measured run of the matching sweeps."""
    from pathlib import Path

    root = Path(data_root)
    total = 0
    for prefix in prefixes:
        sweeps = [p for p in find_sweeps(root) if p.name.startswith(prefix)]
        if not sweeps:
            raise FileNotFoundError(
                f"No sweep under {root} starting with {prefix!r}. Train it first.")
        for sweep_root in sweeps:
            print(f"\n{sweep_root.name}  ->  test_{label}.json  ({what})")
            for path in sorted(sweep_root.rglob("config.json")):
                run_dir = path.parent
                if not is_finished(run_dir):
                    continue
                if not overwrite and (run_dir / f"test_{label}.json").is_file():
                    continue
                if measure(run_dir) is False:      # out of scope for this pass
                    continue
                total += 1
                print(f"  [{total}] {run_dir.relative_to(sweep_root)}")
    print(f"\nmeasured {total} run(s) as {label!r}")
    return total


def measure_exact_goal(data_root, prefixes, n_samples, n_chains, device=None,
                       overwrite=False, label="exact"):
    """measure_exact_run on every finished run of the matching sweeps."""
    return _each_run(
        data_root, prefixes, label, overwrite,
        lambda d: measure_exact_run(d, n_samples, n_chains, device, label),
        f"{n_samples} codewords x {n_chains} chains")


def measure_channels_goal(data_root, prefixes, n_ligand, n_conc, n_chains, device=None,
                          overwrite=False, label="channels"):
    """measure_channels_run on every finished run of the matching sweeps."""
    return _each_run(
        data_root, prefixes, label, overwrite,
        lambda d: measure_channels_run(d, n_ligand, n_conc, n_chains, device, label),
        f"{n_ligand} ligands; {n_conc} codewords x {n_chains} chains")


def measure_frozen_goal(data_root, prefixes, ratios, n_samples, n_chains,
                        max_genes=None, device=None, overwrite=False, label="frozen"):
    """measure_frozen_run on every finished run of the matching sweeps."""
    return _each_run(
        data_root, prefixes, label, overwrite,
        lambda d: measure_frozen_run(d, ratios, n_samples, n_chains, max_genes,
                                     device, label),
        f"R/G = {list(ratios)}, {n_samples} codewords x {n_chains} chains")


# -- nested Monte Carlo ----------------------------------------------------

NESTED_INNER = 2 ** 20
NESTED_OUTER = 2 ** 14
NESTED_SNIFF_CHUNK = 1024


@torch.no_grad()
def firing(runner, n, chunk=NESTED_SNIFF_CHUNK):
    """(n, N) firing probabilities of n fresh sniffs: cells, or receptors."""
    out = []
    for i0 in range(0, n, chunk):
        E, concs, _ = runner.env.sample_batch(min(chunk, n - i0))
        out.append(runner._activity(runner.physics, E, concs,
                                    runner.receptor_indices, runner.env).float())
    return torch.cat(out)


def measure_nested_run(run_dir, inner=NESTED_INNER, outer=NESTED_OUTER,
                       device=None, label="nested"):
    """Nested Monte Carlo bounds on I(Y;X) of one run (estimate/nested_mc.py).

    The lower bound cannot exceed log2(inner + 1). The bounds are also recorded
    for the first n inner sniffs, n = 2^10, 2^12, ... below inner, on the same
    outer samples (nested_lower_N<n>, nested_upper_N<n>): converged when both
    stop moving as n grows. Also records H(Y|X), exact per outer sniff, and
    H(Y) = MI + H(Y|X) for each bound.
    """
    from estimate.entropy import compute_response_conditional_entropy
    from estimate.nested_mc import nested_mc_mi
    from train.io import RunLogger

    runner = trained_runner(run_dir, device)
    a_outer = firing(runner, outer)
    sizes = [2 ** k for k in range(10, inner.bit_length(), 2) if 2 ** k < inner]
    results = nested_mc_mi(a_outer, firing(runner, inner), sizes)
    h_cond = compute_response_conditional_entropy(a_outer).item()
    results.update(
        conditional_entropy_response_nested=h_cond,
        response_entropy_nested_lower=results["mutual_information_nested_lower"] + h_cond,
        response_entropy_nested_upper=results["mutual_information_nested_upper"] + h_cond)
    RunLogger(run_dir).save_results({k: [v] for k, v in results.items()}, label)
    return results


def measure_nested_goal(data_root, prefixes, inner=NESTED_INNER, outer=NESTED_OUTER,
                        device=None, overwrite=False, label="nested"):
    """measure_nested_run on every finished run of the matching sweeps."""
    return _each_run(
        data_root, prefixes, label, overwrite,
        lambda d: measure_nested_run(d, inner, outer, device, label),
        f"nested Monte Carlo, N = {inner:,} inner, M = {outer:,} outer sniffs")
