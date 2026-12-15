"""Fit the age-matched biopsy comparisons with fibers nested directly in tissues."""
import argparse
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path


def load_inputs(filename, *, metadata_path=None):
    import pandas as pd
    import yaml
    from atpase.config import load_config
    from atpase.sam_inputs import verified_csv
    from atpase.storage import digest
    from .cohort import read_analysis
    from .nuclear_inputs import read_nuclear

    filename = filename.resolve()
    cfg = yaml.safe_load(filename.read_text())
    study = load_config(filename.parent / cfg["study_config"])
    panels = study.values["age_comparisons"]
    patients = [p for panel in panels.values() for p in panel["patients"]]
    controls = [panel["control"] for panel in panels.values()]
    roster = {"patients": patients, "controls": controls}
    a = read_analysis(filename, study=study, participants=roster)
    nuclear = read_nuclear(a, study)
    path = metadata_path if metadata_path is not None else study.path("sample_metadata")
    metadata_hash = digest(path)
    source = verified_csv(path, metadata_hash)
    source["person"] = source.id.str.split().str[0]
    entries = source.loc[source.person.isin(a.effective["specimens"])].set_index("person", verify_integrity=True)
    expected = pd.Series({p: g for p, (g, _) in a.effective["specimens"].items()})
    if not entries.Cond.reindex(expected.index).equals(expected):
        raise ValueError("Selected IDs or conditions disagree with the biopsy metadata")
    ages = entries.Age.str.extract(r"^(\d+)\s+(mo|yo)$")
    if ages.isna().any().any():
        raise ValueError("Expected an age in months or years for each selected biopsy")
    ages = (ages[0] + " " + ages[1].map({"mo": "months", "yo": "years"})).to_dict()
    output = study.path("age_matched")
    binding = dict(panels=panels, ages=ages, metadata_sha256=metadata_hash, fast_myo=a.effective["sha256"],
                   nuclear=nuclear.hashes, cutoffs=[nuclear.cutoffs[0], a.config["nuclear"]["central_cutoff"]],
                   settings={k: a.config[k] for k in ("priors", "nuclear", "diagnostics", "sampling")},
                   source={name: digest(Path(__file__).with_name(name)) for name in
                           ("age_models.py", "age_fitting.py", "model.py", "nuclear_model.py",
                            "nuclear_inputs.py", "fitting.py", "nuclear_fitting.py")},
                   strict_counts_sha256=digest(Path(__file__).resolve().parents[1] / "atpase/nuclear_display.py"),
                   software={k: version(k) for k in ("pymc", "nutpie", "arviz", "numpy", "numba", "pytensor", "scipy")})
    return a, nuclear, panels, ages, output, binding


def main():
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    from atpase.storage import write_json
    from .age_fitting import build_fits, run_fits
    from .cohort import DEFAULT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "run", "plot"])
    parser.add_argument("--config", type=Path, default=DEFAULT, help="Bayesian analysis configuration")
    args = parser.parse_args()
    a, nuclear, panels, ages, output, binding = load_inputs(args.config)
    tasks = build_fits(a, nuclear, panels)
    for t in tasks:
        print(f"{t.pair} ({ages[t.patient]} vs {ages[t.control]})  {t.name}: "
              f"{t.design.cells.n.sum():,} eligible fibers", flush=True)
    if args.command == "validate":
        return
    if args.command == "run":
        output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = output / "effective_config.json"
        if marker.is_file():
            if json.loads(marker.read_text()) != binding:
                raise ValueError(f"Inputs or model changed. Configure a fresh age_matched output directory: {output}")
        elif args.command == "run" and all(p.name == ".run.lock" for p in output.iterdir()):
            write_json(marker, binding)
        else:
            raise ValueError(f"Missing posterior provenance in {output}")
        if args.command == "run":
            run_fits(a, tasks, output)
        from .age_report import publish
        publish(a, nuclear, panels, ages, tasks, output)
        print(output / "report.html", flush=True)


if __name__ == "__main__":
    main()
