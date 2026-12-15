"""Run from the repository root with python -m hierarchical_bayes."""
import argparse
import fcntl
import os
from pathlib import Path


def main():
    # Set before numerical libraries are imported, including in spawned workers.
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    from .cohort import DEFAULT, GROUPS, read_analysis

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "run", "plot"])
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    analysis = read_analysis(args.config)
    from .central_prevalence import CENTRAL, central_counts
    from .nuclear_fitting import active_designs
    from .nuclear_inputs import read_nuclear

    nuclear = read_nuclear(analysis)
    from atpase.config import load_config
    from atpase.storage import digest
    study = load_config(analysis.effective["study_config"])
    if "extension" in study.values:
        from .expanded_outcomes import expanded_designs as active_designs
        nuclear.hashes["outcome_rules"] = digest(Path(__file__).with_name("expanded_outcomes.py"))
    models = active_designs(nuclear, analysis.config["nuclear"]["central_cutoff"])
    for group in GROUPS:
        people = [person for person, (assigned, _) in analysis.effective["specimens"].items() if assigned == group]
        print(f"{group}s ({len(people)}): {', '.join(people)}")
    print(f"Results directory: {analysis.output}")
    print(analysis.coverage.groupby("group")[["type_1", "type_2", "unresolved", "all"]].sum(), flush=True)
    coverage = nuclear.sections.groupby(["group", "participant"]).agg(
        sections=("section", "size"), positive=("positive", "sum"), evaluable=("evaluable", "sum"),
        indeterminate=("indeterminate", "sum"))
    coverage["radial"] = nuclear.fibers.groupby("participant").radial_eligible.sum().reindex(
        coverage.index.get_level_values("participant")).to_numpy()
    print(f"H&E at cutoff {nuclear.cutoffs[0]:g} after verifying {len(nuclear.hashes['sections'])} sections")
    print(coverage, "\nSelected totals\n", coverage.sum(), flush=True)
    central = next(d for d in models if d.name == CENTRAL)
    from .expanded_outcomes import full_counts
    _, central_people = central_counts(full_counts(nuclear,central))
    central_coverage = central_people.set_index(["group", "participant"])[
        ["positive", "evaluable", "indeterminate", "qc_excluded"]]
    print(f"H&E fibers with a central nucleus (radial ratio < {central.cutoff:g})")
    print(central_coverage, "\nSelected totals\n", central_coverage.sum(), flush=True)
    print("Selected H&E outcomes (eligible fibers)")
    for d in models:
        print(f"  {d.name} ({d.cells.n.sum():,})")
    if args.command == "validate":
        return
    from .fitting import bind_run, run_fits

    if args.command == "run":
        analysis.output.mkdir(parents=True, exist_ok=True)
    with (analysis.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        bind_run(analysis, create=args.command == "run")
        from .nuclear_fitting import checkpoint_directory, run_nuclear
        legacy = checkpoint_directory(analysis, nuclear, create=args.command == "run")
        checkpoints = dict.fromkeys((d.name for d in models), legacy)
        checkpoints[CENTRAL] = checkpoint_directory(analysis, nuclear, create=args.command == "run", central=True)
        from .report import predictive_retries, publish
        if args.command == "run":
            run_nuclear(analysis, models, checkpoints)
            run_fits(analysis)
            retries = predictive_retries(analysis)
            if retries:
                run_fits(analysis, retries, confirm_predictive=True)
        from .nuclear_report import publish_nuclear
        from atpase.section_overviews import ensure_galleries
        # An analysis that borrows a published inventory must leave its galleries intact.
        if all(root.is_relative_to(study.path("results")) for root in (Path(analysis.effective["typing"]), nuclear.source)):
            ensure_galleries(analysis, nuclear)
        publish_nuclear(analysis, nuclear, models, checkpoints)
        publish(analysis)
        from atpase.storage import verify_links
        verify_links(analysis.output / "report.html")
        verify_links(analysis.output / "he_nuclear/report.html")
        for name in ("radial_count_adjusted.png", "radial_count_adjusted_chains.png"):
            (analysis.output / "he_nuclear" / "figures" / name).unlink(missing_ok=True)
        print(f"Published {len(models)} H&E cohort contrasts to {analysis.output / 'he_nuclear/report.html'}",
              flush=True)


if __name__ == "__main__":
    main()
