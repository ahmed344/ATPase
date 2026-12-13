"""Fit, resume and check the independent age-matched comparisons."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass, replace
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import arviz as az
import pandas as pd

from atpase.sam_inputs import verify_hash
from .age_models import morphology_design, nuclear_designs, nuclear_model
from .cohort import FITS, METRICS
from .fitting import chain_diagnostics, diagnose, fit_resources, sample_attempts
from .model import effect_draws, make_model, restore_coefficients
from .nuclear_fitting import predictive_checks
from .nuclear_model import fitted_draws
from .report import predictive_summary


@dataclass
class PairFit:
    patient: str
    control: str
    metric: str
    mode: str
    design: object
    seed: int
    fibers: pd.DataFrame | None = None

    @property
    def pair(self):
        return f"{self.patient}-{self.control}"

    @property
    def name(self):
        return f"{self.metric}_{self.mode}" if self.metric in METRICS else self.metric

    def directory(self, output):
        return output / self.pair / "fits" / self.name

    def effects(self, post):
        if self.metric in METRICS:
            return {k: v for k, v in effect_draws(post, self.mode).items() if k != "interaction"}
        return {"all": fitted_draws(self.design, post)[1]}

    def checks(self, post, cfg):
        if self.metric in METRICS:
            a = SimpleNamespace(config=cfg, fibers=self.fibers)
            rows, _, _ = predictive_summary(a, post, self.metric, self.mode, design=self.design)
            frame = pd.DataFrame(rows).rename(columns={"person": "participant"})
            frame["statistic"] = frame["quantile"].map({.1: "q10", .5: "q50", .9: "q90"})
            return frame.drop(columns=["quantile", "metric", "mode"])
        return predictive_checks(self.design, post, cfg, self.seed).drop(columns="model")


def build_fits(a, nuclear, panels):
    seed = a.config["sampling"]["seed"]
    tasks = []
    for panel in panels.values():
        control = panel["control"]
        for patient in panel["patients"]:
            pair = [patient, control]
            fibers = a.fibers.loc[a.fibers.person.isin(pair)]
            local = replace(nuclear, sections=nuclear.sections.loc[nuclear.sections.participant.isin(pair)],
                            fibers=nuclear.fibers.loc[nuclear.fibers.participant.isin(pair)])
            for metric, mode in FITS:
                d = morphology_design(fibers, metric, mode, a.config["priors"])
                if len(d.cells.groupby(["group", "stratum"])) != (2 if mode == "all" else 4):
                    raise ValueError(f"{pair} lacks fibers for {metric}/{mode}")
                tasks.append(PairFit(patient, control, metric, mode, d, seed + 100 * len(tasks), fibers))
            for d in nuclear_designs(local, a.config["nuclear"]["central_cutoff"]):
                tasks.append(PairFit(patient, control, d.name, "all", d, seed + 100 * len(tasks)))
    return tasks


def selected_record(task, output):
    folder = task.directory(output)
    records = [json.loads(p.read_text()) for p in folder.glob("attempt_*.json")]
    if not records:
        raise ValueError(f"Missing completed fit for {task.pair}/{task.name}")
    record = max(records, key=lambda row: row["attempt"])
    path = output / task.pair / record["trace"]
    if path != folder / f"attempt_{record['attempt']}.nc" or record["seed"] != task.seed + record["attempt"] - 1:
        raise ValueError(f"Incorrect posterior binding for {task.pair}/{task.name}")
    verify_hash(path, record["trace_sha256"])
    return record, path


def fit_task(task, cfg, directory, cores):
    d = task.design
    if task.metric in METRICS:
        def build(alternate):
            return make_model(d, cfg["priors"], alternate)

        def restore(trace, seed):
            restore_coefficients(trace, d, seed + 10_000)

        def check(trace):
            return diagnose(trace, task.mode, cfg["diagnostics"])
    else:
        def build(alternate):
            return nuclear_model(d, cfg["nuclear"]["priors"], alternate)

        restore = None

        def check(trace):
            names = ["section_logit", "section_sd"] + (["precision"] if d.radial else [])
            monitored = trace.posterior[names].copy()
            monitored["contrast"] = (("chain", "draw"), task.effects(trace.posterior)["all"])
            return chain_diagnostics(trace, monitored, cfg["diagnostics"])

    def sample(confirm):
        return sample_attempts(task.metric, task.mode, cfg, directory, cores, confirm, task.seed, build, restore, check)

    print(f"Fitting {task.pair}/{task.name}", flush=True)
    result = sample(False)
    if result["attempt"] == 1 and not result["warnings"]:
        with closing(az.from_netcdf(directory.parent.parent / result["trace"])) as trace:
            checks = task.checks(trace.posterior, cfg)
        tails = checks.loc[checks.statistic.ne("q50")]
        if (tails.groupby("statistic").inside.mean() < .5).any():
            result = sample(True)
    print(f"Completed {task.pair}/{task.name} at attempt {result['attempt']}", flush=True)


def run_fits(a, tasks, output):
    workers, cores = fit_resources(a, len(tasks))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(fit_task, task, a.config, task.directory(output), cores) for task in tasks]
        for future in as_completed(pending):
            future.result()
