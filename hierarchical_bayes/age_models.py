"""Pair-specific designs and likelihoods for fibers nested in tissue sections."""
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.special import logit

from atpase.nuclear_display import strict_counts
from .model import prepare
from .nuclear_model import NuclearDesign, designs, section_coordinates


def morphology_design(fibers, metric, mode, priors):
    """Keep the original likelihood and fixed effects, with only section random effects."""
    d = prepare(fibers, metric, mode, priors)
    families = [i for i, name in enumerate(d.scale_names) if name in ("section", "section_type")]
    random = np.isin(d.random_index, families)
    columns = np.r_[np.ones(len(d.fixed_sd), dtype=bool), random]
    return replace(d, matrix=d.matrix[:, columns],
                   coefficient_names=[k for k, keep in zip(d.coefficient_names, columns) if keep],
                   scale_names=[d.scale_names[i] for i in families],
                   random_index=np.searchsorted(families, d.random_index[random]))


def nuclear_designs(data, central):
    sections = data.sections[["section", "participant", "group"]].reset_index(drop=True)
    inventory = data.sections.set_index("section")
    if not 0 < central < data.cutoffs[0] < 1:
        raise ValueError("Expected central cutoff below the internalization cutoff")
    for name, cutoff in (("internalization", data.cutoffs[0]), ("centralization", central)):
        cells = strict_counts(data.fibers, cutoff).reindex(sections.section)
        if cells.isna().any().any() or cells.n.le(0).any():
            raise ValueError(f"No evaluable fibers in a section for {name}")
        cells["negative"] = cells.n - cells.positive
        cells["excluded"] = inventory.excluded
        cells["indeterminate"] = inventory.benchmark - cells.n - cells.excluded
        yield NuclearDesign(name, sections, cells.reset_index(), False, False, cutoff)
    yield next(d for d in designs(replace(data, sections=sections, cutoffs=())) if d.name == "radial")


def nuclear_model(d, priors, alternate=False):
    """Integrate the normal intercept and condition slope in the section-logit prior."""
    import pymc as pm
    import pytensor.tensor as pt

    sections = d.sections
    cells = d.cells.set_index("section").loc[sections.section]
    group = sections.group.eq("Patient").to_numpy(int)
    k = np.bincount(group)
    n = cells.n.to_numpy()
    events = cells["mean"] * n if d.radial else cells.positive
    center = logit((events.to_numpy() + .5) / (n + 1))
    mean, basis, sizes = section_coordinates(group, n, center)
    with pm.Model(coords={"section": sections.section.tolist()}) as model:
        sd = pm.HalfNormal("section_sd", sigma=priors["section"])
        # Conditional on sd, the two logit means have covariance Var(intercept).
        # The patient mean also contains the independent condition slope.
        intercept_var = priors["intercept"] ** 2
        control_var = intercept_var + sd**2 / k[0]
        patient_var = intercept_var + priors["group"]**2 + sd**2 / k[1]
        if alternate:
            raw = pm.Flat("section_coordinate", dims="section")
            eta = center + raw / np.sqrt(n)
            means = pt.stack([eta[np.flatnonzero(group == i)].mean() for i in (0, 1)])
            pm.Potential("within_condition", -pt.sum((eta - means[group])**2) / (2 * sd**2)
                         - len(sizes) * pt.log(sd))
        else:
            raw = pm.Flat("mean_coordinate", shape=2)
            means = mean + raw / np.sqrt(np.bincount(group, weights=n))
            eta = means[group]
            if len(sizes):
                # Coordinates adapt from a unit Gaussian at small sd to the local observation scale.
                z = pm.Flat("deviation_coordinate", shape=len(sizes))
                shrink = 1 / pt.sqrt(1 + sizes * sd**2)
                u = z * shrink + (basis.T @ center) * sizes * sd * shrink**2
                pm.Potential("within_condition", pt.sum(pt.log(shrink) - .5 * u**2))
                eta = eta + basis @ (sd * u)
        conditional = means[1] - intercept_var / control_var * means[0]
        conditional_var = patient_var - intercept_var**2 / control_var
        pm.Potential("condition_means", -.5 * (pt.log(control_var) + means[0]**2 / control_var
                     + pt.log(conditional_var) + conditional**2 / conditional_var))
        eta = pm.Deterministic("section_logit", eta, dims="section")
        if d.radial:
            phi = pm.LogNormal("precision", mu=priors["log_precision_mean"], sigma=priors["log_precision_sd"])
            alpha, beta = phi * pm.math.sigmoid(eta), phi * pm.math.sigmoid(-eta)
            pm.Potential("radial_likelihood", n.sum() * pt.gammaln(phi) - n @ (pt.gammaln(alpha) + pt.gammaln(beta))
                         + cells.log_y.to_numpy() @ (alpha - 1) + cells.log_1my.to_numpy() @ (beta - 1))
        else:
            pm.Binomial("positive", n=n, logit_p=eta, observed=cells.positive.to_numpy())
    return model
