"""Fit and resume H&E posteriors independently of the morphology checkpoints."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from atpase.sam_inputs import verify_hash
from atpase.storage import digest, write_json
from experiments.he_nuclei.fields import fingerprint
from .central_prevalence import CENTRAL, central_design
from .fitting import chain_diagnostics, fit_resources, sample_attempts
from .nuclear_model import count_distribution, designs, fitted_draws, make_model


def active_designs(data, central_cutoff):
    """Select outcomes here because the model definitions are bound to the published draws."""
    models = [d for d in designs(data) if not d.adjusted]
    return [*models, central_design(data, central_cutoff)]


def checkpoint_directory(a, data, create, *, central=False):
    settings = {k: a.config[k] for k in ("nuclear", "sampling", "diagnostics")}
    # Keep the published internalization binding independent of the additional outcome.
    settings["nuclear"] = dict(settings["nuclear"])
    cutoff = settings["nuclear"].pop("central_cutoff")
    cutoffs = list(data.cutoffs)
    code = ["nuclear_model.py", "nuclear_inputs.py"]
    if central:
        settings["nuclear"].pop("sensitivity_cutoffs")
        settings["nuclear"]["central_cutoff"] = cutoff
        cutoffs = [cutoff]
        code.append("central_prevalence.py")
    effective = dict(settings=settings, cutoffs=cutoffs, source=str(data.source), hashes=data.hashes,
                     specimens=a.effective["specimens"],
                     code={name: digest(Path(__file__).with_name(name)) for name in code},
                     software={k: version(k) for k in ("pymc", "nutpie", "arviz", "numpy", "numba", "pytensor", "scipy")})
    root = a.output / "he_nuclear" / "checkpoints" / fingerprint(effective)
    marker = root / "effective_config.json"
    if marker.is_file():
        if json.loads(marker.read_text()) != effective:
            raise ValueError(f"Incompatible nuclear posterior binding in {marker}")
    elif create:
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Unbound nuclear checkpoints in {root}")
        write_json(marker, effective)
    else:
        raise ValueError("Missing compatible H&E draws. Run the Bayesian analysis first.")
    return root


def sample_nuclear(d, cfg, directory, cores, seed, confirm):
    def diagnose(trace):
        post = trace.posterior
        people, contrast = fitted_draws(d, post)
        variables = ["section_logit", "intercept", "patient_effect", "section_sd", "person_sd"]
        if d.radial:
            variables.append("precision")
        if d.adjusted:
            variables.append("count_slope")
        monitored = post[variables].copy()
        monitored["cohort_contrast"] = (("chain", "draw"), contrast)
        for person, values in people.items():
            monitored["fitted_" + person] = (("chain", "draw"), values)
        return chain_diagnostics(trace, monitored, cfg["diagnostics"])

    return sample_attempts("H&E", d.name, cfg, directory, cores, confirm, seed,
                           lambda alternate: make_model(d, cfg["nuclear"]["priors"], alternate), None, diagnose)


def predictive_checks(d, post, config, seed):
    """Replicate the observed section sizes and each fiber's observed score count."""
    rng = np.random.default_rng(seed)
    if list(post.section.values) != list(d.sections.section):
        raise ValueError("Predictive section inventory differs from the trace")
    eta = post.section_logit.values.reshape(-1, len(d.sections))
    idx = rng.choice(len(eta), min(len(eta), config["diagnostics"]["predictive_draws"]), replace=False)
    eta = eta[idx]
    rows = []

    def compare(person, section, statistic, observed, replicated):
        lo, med, hi = np.quantile(replicated, [0.025, 0.5, 0.975])
        rows.append(dict(model=d.name, participant=person, section=section, statistic=statistic,
                         observed=observed, predicted=med, low=lo, high=hi, inside=lo <= observed <= hi))

    if not d.radial:
        cells = d.cells.set_index("section").loc[d.sections.section]
        simulated = rng.binomial(cells.n.to_numpy(), expit(eta)) / cells.n.to_numpy()
        for j, r in enumerate(d.sections.itertuples()):
            compare(r.participant, r.section, "section prevalence", cells.positive.iloc[j] / cells.n.iloc[j],
                    simulated[:, j])
    else:
        precision = post.precision.values.ravel()[idx]
        if d.adjusted:
            x, _ = count_distribution(d)
            centered = pd.Series(x, index=np.sort(d.cells.scored.unique()))
            slopes = post.count_slope.values.ravel()[idx]
        probs = [0.1, 0.5, 0.9]
        for person, sections in d.sections.groupby("participant"):
            obs = d.observations.loc[d.observations.section.isin(sections.section)]
            j = pd.Index(d.sections.section).get_indexer(obs.section)
            if d.adjusted:
                counts = obs.scored.map(centered).to_numpy()
            values = []
            for i, phi in enumerate(precision):
                linear = eta[i, j]
                if d.adjusted:
                    linear = linear + slopes[i] * counts
                draws = rng.beta(phi * expit(linear), phi * expit(-linear))
                values.append(np.quantile(draws, probs))
            for q, observed, simulated in zip(probs, np.quantile(obs.minimum, probs), np.asarray(values).T):
                compare(person, "", f"q{int(100*q)}", observed, simulated)
    return pd.DataFrame(rows)


def latest(root, d):
    directory = root / "fits" / d.name
    records = [json.loads(p.read_text()) for p in directory.glob("attempt_*.json")]
    if not records:
        raise ValueError(f"Missing completed fit for {d.name}")
    record = max(records, key=lambda r: r["attempt"])
    verify_hash(root / record["trace"], record["trace_sha256"])
    return record


def nuclear_seed(config, d, index):
    offset = 2000 if d.name == CENTRAL else 1000 + 100 * index
    return config["sampling"]["seed"] + offset


def run_nuclear(a, designs, roots):
    import arviz as az

    workers, cores = fit_resources(a, len(designs))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {}
        for i, d in enumerate(designs):
            seed = nuclear_seed(a.config, d, i)
            directory = roots[d.name] / "fits" / d.name
            future = pool.submit(sample_nuclear, d, a.config, directory, cores, seed, False)
            futures[future] = (d, directory, seed)
        confirmations = []
        for future in as_completed(futures):
            record = future.result()
            if record["attempt"] == 1 and not record["warnings"]:
                d, directory, seed = futures[future]
                with closing(az.from_netcdf(roots[d.name] / record["trace"])) as trace:
                    checks = predictive_checks(d, trace.posterior, a.config, seed)
                tails = checks.loc[checks.statistic.ne("q50")]
                if (tails.groupby("statistic").inside.mean() < 0.5).any():
                    confirmations.append(pool.submit(sample_nuclear, d, a.config, directory, cores, seed, True))
        for future in as_completed(confirmations):
            future.result()
