"""Preserve zero-denominator sections in tables, omitting them from that likelihood."""
from dataclasses import replace

import numpy as np
import pandas as pd

from .central_prevalence import CENTRAL
from .nuclear_inputs import fiber_status
from .nuclear_model import designs


def threshold_counts(data, cutoff, *, strict):
    # The archived radial scorer includes ties. The specified maps and primary
    # prevalence models use strict boundaries, including for unresolved overlaps.
    value = np.nextafter(cutoff, 0.) if strict else cutoff
    f = data.fibers
    status = fiber_status(f, value)
    counts = pd.crosstab(f.section, status).reindex(
        index=data.sections.section, columns=["positive","negative","indeterminate","excluded"], fill_value=0)
    counts["n"] = counts.positive + counts.negative
    return counts.reset_index()


def expanded_designs(data, central_cutoff):
    def subset(ids, cutoffs):
        return replace(data, sections=data.sections.loc[data.sections.section.isin(ids)].reset_index(drop=True),
                       fibers=data.fibers.loc[data.fibers.section.isin(ids)], cutoffs=cutoffs)

    def prevalence(cutoff, central=False):
        strict = central or cutoff==data.cutoffs[0]
        counts = threshold_counts(data,cutoff,strict=strict)
        keep = counts.loc[counts.n.gt(0)]
        value = np.nextafter(cutoff,0.) if strict else cutoff
        d = next(designs(subset(keep.section,(value,))))
        pd.testing.assert_frame_equal(keep.reset_index(drop=True),d.cells)
        return replace(d,cutoff=cutoff,name=CENTRAL if central else f"prevalence_{cutoff:g}")

    models = [prevalence(c) for c in data.cutoffs]
    radial = next(designs(subset(data.fibers.loc[data.fibers.radial_eligible,"section"],())))
    return [*models,radial,prevalence(central_cutoff,True)]


def full_counts(data, model):
    counts = threshold_counts(data,model.cutoff,strict=model.name==CENTRAL or model.cutoff==data.cutoffs[0])
    sections = data.sections[["section","participant","group"]]
    return replace(model,sections=sections,cells=counts)
