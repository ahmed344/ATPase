"""Strict, fiber-level radial categories used in the tissue maps and prevalence plots."""
import numpy as np
import pandas as pd


def position_classes(fibers, minimum, central, internal):
    if not 0 < central < internal < 1:
        raise ValueError("Expected 0 < central cutoff < internalization cutoff < 1")
    return np.select(
        [fibers.reason.ne(""), minimum.lt(central), minimum.lt(internal),
         fibers.unresolved.gt(0), minimum.notna()],
        ["excluded", "central", "internal", "indeterminate", "peripheral"],
        default="zero")


def strict_counts(fibers, cutoff):
    positive = fibers.reason.eq("") & fibers.minimum.lt(cutoff)
    evaluable = positive | (fibers.reason.eq("") & fibers.unresolved.eq(0))
    return pd.DataFrame(dict(section=fibers.section, positive=positive, n=evaluable)).groupby("section").sum()
