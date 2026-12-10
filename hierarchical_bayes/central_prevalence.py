"""Centrally nucleated fibers in the verified H&E cohort."""
from dataclasses import replace

from .nuclear_model import designs


CENTRAL = "central_nucleation"


def central_design(data, cutoff):
    if not isinstance(cutoff, (float, int)) or not 0 < cutoff < 1:
        raise ValueError("nuclear.central_cutoff must be a radial ratio inside (0, 1)")
    # Use the same verified fiber statuses and section-binomial likelihood as internalization.
    prevalence = next(designs(replace(data, cutoffs=(cutoff,))))
    return replace(prevalence, name=CENTRAL)


def central_counts(design):
    sections = design.sections.merge(design.cells, on="section", validate="one_to_one").rename(
        columns={"n": "evaluable", "excluded": "qc_excluded"})
    counts = ["positive", "negative", "evaluable", "indeterminate", "qc_excluded"]
    people = sections.groupby(["group", "participant"], sort=False, as_index=False)[counts].sum()
    for frame in (sections, people):
        frame["cutoff"] = design.cutoff
        frame["observed_pct"] = 100 * frame.positive / frame.evaluable
    return sections, people
