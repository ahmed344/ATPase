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
    for group in GROUPS:
        people = [person for person, (assigned, _) in analysis.effective["specimens"].items() if assigned == group]
        print(f"{group}s ({len(people)}): {', '.join(people)}")
    print(f"Results directory: {analysis.output}")
    print(analysis.coverage.groupby("group")[["type_1", "type_2", "unresolved", "all"]].sum(), flush=True)
    if args.command == "validate":
        return
    from .fitting import bind_run, run_fits

    if args.command == "run":
        analysis.output.mkdir(parents=True, exist_ok=True)
    with (analysis.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        bind_run(analysis, create=args.command == "run")
        from .report import predictive_retries, publish
        if args.command == "run":
            run_fits(analysis)
            retries = predictive_retries(analysis)
            if retries:
                run_fits(analysis, retries, confirm_predictive=True)
        publish(analysis)


if __name__ == "__main__":
    main()
