"""Fit, diagnose and checkpoint each metric independently."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from .cohort import FITS
from .model import effect_draws, make_model, prepare, restore_coefficients
from atpase.storage import digest


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def warning_flags(values, limits):
    checks = {"divergences": values["divergences"] > 0, "tree_depth": values["depth_hits"] > 0,
              "rhat": values["max_rhat"] is None or values["max_rhat"] > limits["max_rhat"],
              "bulk_ess": values["min_bulk_ess"] is None or values["min_bulk_ess"] < limits["min_ess"],
              "tail_ess": values["min_tail_ess"] is None or values["min_tail_ess"] < limits["min_ess"],
              "energy": values["min_bfmi"] is None or values["min_bfmi"] < limits["min_bfmi"]}
    return [key for key, failed in checks.items() if failed]


def diagnose(idata, mode, limits):
    post = idata.posterior[["random_sd", "residual_sd", "coefficient"]].copy()
    for label, draws in effect_draws(post, mode).items():
        post["contrast_" + label] = (("chain", "draw"), draws)
    return chain_diagnostics(idata, post, limits)


def chain_diagnostics(idata, post, limits):
    import arviz as az

    stats = az.summary(post, kind="diagnostics", round_to="none")
    values = dict(divergences=int(idata.sample_stats.diverging.sum()),
                  depth_hits=int(idata.sample_stats.maxdepth_reached.sum()),
                  max_rhat=float(stats.r_hat.max()), min_bulk_ess=float(stats.ess_bulk.min()),
                  min_tail_ess=float(stats.ess_tail.min()), min_bfmi=float(min(az.bfmi(idata))))
    for key, series in (("max_rhat", stats.r_hat), ("min_bulk_ess", stats.ess_bulk),
                        ("min_tail_ess", stats.ess_tail), ("min_bfmi", az.bfmi(idata))):
        if not np.isfinite(series).all():
            values[key] = None
    return values, warning_flags(values, limits), stats


def sample_fit(d, metric, mode, cfg, directory, cores, confirm_predictive):
    seed = cfg["sampling"]["seed"] + 100 * FITS.index((metric, mode))
    return sample_attempts(metric, mode, cfg, directory, cores, confirm_predictive, seed,
                           lambda alternate: make_model(d, cfg["priors"], alternate),
                           lambda trace, seed: restore_coefficients(trace, d, seed + 10_000),
                           lambda trace: diagnose(trace, mode, cfg["diagnostics"]))


def sample_attempts(metric, mode, cfg, directory, cores, confirm_predictive, seed, build, restore, check):
    import nutpie

    directory.mkdir(parents=True, exist_ok=True)
    schedule = cfg["sampling"]["attempts"]
    sampling = cfg["sampling"]
    compiled = None
    for index, attempt in enumerate([*schedule, schedule[-1]]):
        standardized = index == len(schedule)
        name = f"attempt_{index + 1}"
        record = directory / (name + ".json")
        trace = directory / (name + ".nc")
        if record.exists() and trace.exists():
            saved = json.loads(record.read_text())
            if "trace_sha256" in saved and digest(trace) != saved["trace_sha256"]:
                raise ValueError(f"Checkpoint checksum differs: {trace}")
            newer = directory / f"attempt_{index + 2}.json"
            if not saved["warnings"] and not newer.exists() and (index > 0 or not confirm_predictive):
                return saved
            continue
        if compiled is None or standardized:
            compiled = nutpie.compile_pymc_model(build(standardized))
        print(f"{metric}/{mode} {name} {attempt}", flush=True)
        idata = nutpie.sample(compiled, **attempt, chains=sampling["chains"], cores=cores,
                              seed=seed + index, save_warmup=False, progress_bar=False,
                              maxdepth=sampling["max_depth"])
        if restore is not None:
            restore(idata, seed + index)
        values, warnings, detail = check(idata)
        tmp = trace.with_suffix(".tmp.nc")
        idata.to_netcdf(tmp)
        tmp.replace(trace)
        detail.to_csv(directory / (name + "_diagnostics.csv"), index_label="parameter")
        reason = "initial" if index == 0 else "sampling diagnostics"
        if index == 1 and confirm_predictive:
            reason = "systematic predictive tail misses"
        saved = dict(metric=metric, mode=mode, attempt=index + 1, reason=reason, **attempt,
                     standardized=standardized, seed=seed + index, chains=sampling["chains"],
                     cores=cores, trace=str(trace.relative_to(directory.parent.parent)),
                     trace_sha256=digest(trace), **values, warnings=warnings)
        write_json(record, saved)
        print(f"{metric}/{mode} {name} diagnostics {values}, warnings={warnings}", flush=True)
        if not warnings:
            return saved
    return saved


def bind_run(analysis, create):
    from importlib.metadata import version

    out = analysis.output
    marker = out / "effective_config.json"
    effective = dict(analysis.effective, software={k: version(k) for k in (
        "pymc", "nutpie", "arviz", "numpy", "numba", "pytensor", "scipy")})
    effective["model_sha256"] = hashlib.sha256(Path(__file__).with_name("model.py").read_bytes()).hexdigest()
    if marker.is_file():
        if json.loads(marker.read_text()) != effective:
            raise ValueError(f"Inputs, configuration or model changed. Use a fresh output directory for {out}.")
    elif create:
        if any(p.name != ".run.lock" for p in out.iterdir()):
            raise ValueError(f"Output directory already contains unbound results: {out}")
        write_json(marker, effective)
    else:
        raise ValueError(f"Missing completed fit configuration in {out}")


def fit_resources(a, n_fits):
    cfg = a.config
    cpu = min(a.effective["cpu_limit"], len(os.sched_getaffinity(0)))
    mem = min(a.effective["memory_gb"], psutil.virtual_memory().available / 1e9)
    per_fit = cfg["sampling"]["memory_per_fit_gb"]
    chains = cfg["sampling"]["chains"]
    workers = min(n_fits, cfg["sampling"]["concurrent_fits"], max(1, cpu // chains), int(mem // per_fit))
    if workers < 1:
        raise ValueError("Insufficient configured memory for one fit")
    cores = min(chains, cpu // workers)
    print(f"Running up to {workers} fits, {cores} parallel chains per fit", flush=True)
    return workers, cores


def run_fits(a, fits=FITS, confirm_predictive=False):
    cfg = a.config
    workers, cores = fit_resources(a, len(fits))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = []
        for metric, mode in fits:
            design = prepare(a.fibers, metric, mode, cfg["priors"])
            directory = a.output / "fits" / f"{metric}_{mode}"
            futures.append(pool.submit(sample_fit, design, metric, mode, cfg, directory, cores, confirm_predictive))
        for future in as_completed(futures):
            future.result()


def selected_attempts(a):
    all_attempts, selected = [], {}
    for metric, mode in FITS:
        directory = a.output / "fits" / f"{metric}_{mode}"
        records = [json.loads(p.read_text()) for p in sorted(directory.glob("attempt_*.json"))]
        if not records:
            raise ValueError(f"Missing fit for {metric}/{mode}")
        selected[metric, mode] = records[-1]
        for record in records:
            record.setdefault("reason", "initial" if record["attempt"] == 1 else "sampling diagnostics")
        all_attempts.extend(records)
    return selected, pd.DataFrame(all_attempts)
