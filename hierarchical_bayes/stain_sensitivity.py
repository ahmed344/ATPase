"""Fit only the two resolved-type models for the alternative color score."""

import argparse
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path


def attempts(analysis, metric):
    folder = analysis.output / "fits" / f"{metric}_typed"
    return [json.loads(p.read_text()) for p in sorted(folder.glob("attempt_*.json"))]


def fit(analysis, sample):
    import arviz as az
    import pandas as pd

    from atpase.sam_inputs import verify_hash
    from . import diagnostic_plots as plots
    from .cohort import METRICS
    from .fitting import bind_run, run_fits
    from .report import predictive_summary, summarize, tail_mismatch

    out = analysis.output
    bind_run(analysis, create=sample)
    estimates, checks, records = [], [], []
    for metric in METRICS:
        key = (metric, "typed")
        for confirm in (False, True):
            if sample:
                run_fits(analysis, [key], confirm_predictive=confirm)
            history = attempts(analysis, metric)
            if not history:
                raise ValueError(f"No sensitivity fit for {metric}")
            record = history[-1]
            trace = out / record["trace"]
            verify_hash(trace, record["trace_sha256"])
            with closing(az.from_netcdf(trace)) as data:
                rows, hist, edges = predictive_summary(analysis, data.posterior, *key, distributions=True)
                frame = pd.DataFrame(rows)
                frame.to_csv(trace.with_name(trace.stem + "_predictive.csv"), index=False)
                if record["attempt"] == 1 and not record["warnings"] and tail_mismatch(frame):
                    if not sample or confirm:
                        raise ValueError(f"Missing predictive confirmation for {metric}")
                    continue
                stats = pd.read_csv(trace.with_name(trace.stem + "_diagnostics.csv"), index_col="parameter")
                directory = out / "diagnostics"
                plots.chains(data, *key, record, stats, directory)
                plots.posterior_forest(data.posterior, *key, stats, analysis.config["diagnostics"], directory)
                plots.predictive_distributions(hist, edges, *key, directory)
                plots.predictive_quantiles(frame, *key, analysis.effective["specimens"], directory)
                estimates.extend(summarize(data.posterior, *key, analysis.people_per_group))
                checks.append(frame)
                records.extend(history)
                break
    pd.DataFrame(estimates).to_csv(out / "contrasts.csv", index=False)
    pd.concat(checks).to_csv(out / "predictive.csv", index=False)
    pd.DataFrame(records).to_csv(out / "attempts.csv", index=False)
    analysis.coverage.to_csv(out / "section_coverage.csv", index=False)


def main():
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    from .cohort import read_analysis

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "plot"])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    analysis = read_analysis(args.config)
    if not analysis.effective["typing_settings"]["classifier"].startswith("local log("):
        raise ValueError("Expected the registered log-ratio assignments")
    if args.command == "run":
        analysis.output.mkdir(parents=True, exist_ok=True)
    with (analysis.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(analysis, args.command == "run")


if __name__ == "__main__":
    main()
