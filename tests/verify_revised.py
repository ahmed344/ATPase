"""Reconcile the 15 December estimates, participants, plots and prior publications."""

from contextlib import closing
import json
import re

import arviz as az
import numpy as np
import pandas as pd
from PIL import Image
import yaml

from atpase.config import activate, load_config
from atpase.expanded_report import diagnostics
from atpase.revised import ARCHIVE, ORIGINAL, RUN, SNAPSHOT, archived_metadata, configurations, method_hashes
from atpase.revised_report import QC, cohort_comparison, selected_calls, sensitivity, stain_tables
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, verify_links, write_json
from hierarchical_bayes.central_prevalence import CENTRAL
from hierarchical_bayes.cohort import FITS, METRICS, read_analysis
from hierarchical_bayes.expanded_outcomes import expanded_designs
from hierarchical_bayes.fitting import bind_run, chain_diagnostics, diagnose, selected_attempts
from hierarchical_bayes.nuclear_fitting import checkpoint_directory, latest, nuclear_seed
from hierarchical_bayes.nuclear_fitting import predictive_checks as nuclear_predictions
from hierarchical_bayes.nuclear_inputs import read_nuclear
from hierarchical_bayes.nuclear_model import fitted_draws
from hierarchical_bayes.report import predictive_checks, summarize
from hierarchical_bayes.stain_sensitivity import attempts
from tests.verify_expanded import verify_age_inputs, verify_morphology, verify_nuclei

PEOPLE = {"P1", "P2", "P3", "P10", "C2", "C3", "C5", "C6"}


def verify_sources():
    if json.loads((RUN / "methods.json").read_text()) != method_hashes():
        raise ValueError("The study methods differ from the published report")
    hashes = json.loads((RUN / "inputs.json").read_text())
    verify_hash(ARCHIVE / "verification.json", hashes.pop("archive_verification"))
    verify_hash(ORIGINAL.path("sample_metadata"), hashes.pop("updated_metadata"))
    for name, sha in hashes.items():
        verify_hash(RUN / name, sha)
    if archived_metadata() != SNAPSHOT or SNAPSHOT.with_suffix(".sha256").read_text() != (
        f"{digest(SNAPSHOT)}  {SNAPSHOT.name}\n"
    ):
        raise ValueError("Missing or altered metadata record")
    for name, cfg in configurations():
        if yaml.safe_load((RUN / name).read_text()) != cfg:
            raise ValueError(f"Unexpected study or model settings in {name}")
    proof = json.loads((ARCHIVE / "verification.json").read_text())
    verify_hash(ARCHIVE / "input_check.json", proof["inputs"])
    for name, sha in json.loads((ARCHIVE / "input_check.json").read_text()).items():
        verify_hash(ARCHIVE / name, sha)
    for name, sha in proof["reports"].items():
        verify_hash(ARCHIVE / name, sha)
    verify_age_inputs(RUN / "bayes.yaml")


def verify_roster(primary, ratio, data, models):
    for analysis, resolved in ((primary, 107486), (ratio, 108754)):
        bind_run(analysis, create=False)
        if (set(analysis.effective["specimens"]) != PEOPLE or set(analysis.superplot_colors) != PEOPLE
                or set(analysis.coverage.person) != PEOPLE or set(analysis.fibers.person) != PEOPLE
                or len(analysis.coverage) != 17 or len(analysis.fibers) != 115020
                or analysis.fibers.fiber_type.ne("unresolved").sum() != resolved
                or analysis.fibers.groupby("group").size().to_dict() != {"Patient": 77902, "Control": 37118}):
            raise ValueError("Unexpected Fast Myo roster or coverage")
    counts = {d.name: int(d.cells.n.sum()) for d in models}
    if (len(data.sections) != 36 or set(data.sections.participant) != PEOPLE
            or set(data.fibers.participant) != PEOPLE
            or any(set(d.sections.participant) != PEOPLE for d in models)
            or counts != {"prevalence_0.75": 80428, "prevalence_0.7": 79832, "prevalence_0.8": 81670,
                          CENTRAL: 77761, "radial": 68750}):
        raise ValueError("Unexpected H&E model populations")
    counts.update(fast_myo=len(primary.fibers), resolved=int(primary.coverage[["type_1", "type_2"]].sum().sum()),
                  unresolved=int(primary.coverage.unresolved.sum()))
    if (counts["resolved"], counts["unresolved"]) != (107486, 7534):
        raise ValueError("Unexpected primary typing coverage")
    print("Verified the eight participants and model denominators", counts, flush=True)
    return counts


def verify_diagnostics(record, result, path):
    values, warnings, parameters = result
    if warnings or record["warnings"]:
        raise ValueError(f"Unresolved convergence warnings for {path}")
    for key, value in values.items():
        np.testing.assert_allclose(value, record[key], rtol=1e-10)
    stored = pd.read_csv(path.with_name(path.stem + "_diagnostics.csv"), index_col="parameter")
    pd.testing.assert_frame_equal(parameters, stored, check_names=False, rtol=1e-10, atol=1e-12)


def check_table(path, expected):
    saved = pd.read_csv(path, float_precision="round_trip", keep_default_na=False)
    pd.testing.assert_frame_equal(expected.reset_index(drop=True), saved, check_names=False, check_dtype=False,
                                  rtol=1e-10, atol=1e-12)


def check_draws(primary, ratio, data, models):
    limits = primary.config["diagnostics"]
    for a in (primary, ratio):
        checks, estimates = [], []
        fits = (selected_attempts(a)[0] if a is primary else
                {(metric, "typed"): attempts(a, metric)[-1] for metric in METRICS})
        if set(fits) != {key for key in FITS if a is primary or key[1] == "typed"}:
            raise ValueError("Missing morphology or sensitivity fit")
        for (metric, mode), record in fits.items():
            path = a.output / record["trace"]
            verify_hash(path, record["trace_sha256"])
            with closing(az.from_netcdf(path)) as trace:
                # The predictive reader requires exact coefficient and section coordinates.
                checks.extend(predictive_checks(a, trace.posterior, metric, mode))
                verify_diagnostics(record, diagnose(trace, mode, limits), path)
                if a is ratio:
                    estimates.extend(summarize(trace.posterior, metric, mode, a.people_per_group))
        filename = "predictive_checks.csv" if a is primary else "predictive.csv"
        check_table(a.output / filename, pd.DataFrame(checks))
        if a is ratio:
            check_table(a.output / "contrasts.csv", pd.DataFrame(estimates))
            check_table(a.output / "section_coverage.csv", a.coverage)
    predictions = []
    for i, model in enumerate(models):
        root = checkpoint_directory(primary, data, create=False, central=model.name == CENTRAL)
        record = latest(root, model)
        path = root / record["trace"]
        with closing(az.from_netcdf(path)) as trace:
            post = trace.posterior
            people, contrast = fitted_draws(model, post)
            seed = nuclear_seed(primary.config, model, i)
            predictions.append(nuclear_predictions(model, post, primary.config, seed))
            if set(people) != PEOPLE or set(post.person.values) != PEOPLE:
                raise ValueError(f"Unexpected nuclear posterior participants in {path}")
            variables = ["section_logit", "intercept", "patient_effect", "section_sd", "person_sd"]
            if model.radial:
                variables.append("precision")
            monitored = post[variables].copy()
            monitored["cohort_contrast"] = (("chain", "draw"), contrast)
            for person, values in people.items():
                monitored["fitted_" + person] = (("chain", "draw"), values)
            verify_diagnostics(record, chain_diagnostics(trace, monitored, limits), path)
    check_table(primary.output / "he_nuclear/predictive_checks.csv", pd.concat(predictions))
    print("Recomputed convergence diagnostics from all 11 selected traces.", flush=True)


def verify_reports(primary, ratio, study):
    out = primary.output
    calls = selected_calls(primary, ratio)
    sections, people = stain_tables(calls)
    check_table(QC / "people.csv", people)
    check_table(QC / "sections.csv", sections)
    check_table(QC / "agreement.csv", pd.crosstab(calls.primary, calls.ratio).reset_index())
    proof = json.loads((ARCHIVE / "stain_qc/verification.json").read_text())
    for name in ("readings.csv", "quantiles.csv"):
        source = ARCHIVE / "stain_qc" / name
        verify_hash(source, proof[name])
        archived = pd.read_csv(source, float_precision="round_trip")
        selected = archived.loc[archived.image_id.isin(primary.coverage.image_id)].reset_index(drop=True)
        pd.testing.assert_frame_equal(selected, pd.read_csv(QC / name, float_precision="round_trip"), check_exact=True)
    check_table(QC / "sensitivity_comparison.csv", sensitivity(primary, ratio))
    check_table(RUN / "comparison.csv", cohort_comparison(out))
    summary = diagnostics(out, ratio.output, study.path("age_matched"))
    pd.testing.assert_frame_equal(summary, pd.read_csv(RUN / "diagnostics.csv", dtype=str).astype(summary.dtypes))
    pages = {RUN / "index.html", QC / "report.html", out / "report.html", out / "he_nuclear/report.html"}
    if set(RUN.rglob("*.html")) != pages:
        raise ValueError("Unexpected report inventory")
    for page in pages:
        verify_links(page)
    for path in RUN.rglob("*.csv"):
        if path != SNAPSHOT and re.search(r"\bC[14]\b", path.read_text()):
            raise ValueError(f"Excluded participant in statistics or plot data: {path}")
    images = list(RUN.rglob("*.png"))
    if len(images) != 65:
        raise ValueError("Incomplete figure inventory")
    for path in images:
        with Image.open(path) as figure:
            figure.verify()
    files = sorted(p for p in RUN.rglob("*") if p.is_file() and p.suffix in {".html", ".png", ".csv", ".nc"})
    print(f"Checked {len(images)} plots and all local links in {len(pages)} reports.")
    return {str(p.relative_to(RUN)): digest(p) for p in files}


def main():
    study = load_config(RUN / "config.yaml")
    activate(study)
    verify_sources()
    primary, ratio = (read_analysis(RUN / name) for name in ("bayes.yaml", "sensitivity.yaml"))
    data = read_nuclear(primary)
    models = expanded_designs(data, primary.config["nuclear"]["central_cutoff"])
    counts = verify_roster(primary, ratio, data, models)
    verify_morphology(primary)
    verify_nuclei(primary, data)
    check_draws(primary, ratio, data, models)
    publications = verify_reports(primary, ratio, study)
    write_json(RUN / "verification.json", dict(inputs=digest(RUN / "inputs.json"), methods=digest(RUN / "methods.json"),
                                               participants=sorted(PEOPLE), counts=counts, files=publications))


if __name__ == "__main__":
    main()
