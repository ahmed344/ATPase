"""Section binomial counts and exact beta sufficient statistics for radial minima."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.special import expit, logit

from .nuclear_inputs import fiber_status


@dataclass
class NuclearDesign:
    name: str
    sections: pd.DataFrame
    cells: pd.DataFrame
    radial: bool
    adjusted: bool
    cutoff: float | None
    observations: pd.DataFrame | None = None


def designs(data):
    sections = data.sections[["section", "participant", "group"]].copy()
    f = data.fibers
    for cutoff in data.cutoffs:
        counts = pd.crosstab(f.section, fiber_status(f, cutoff)).reindex(
            index=sections.section, columns=["positive", "negative", "indeterminate", "excluded"], fill_value=0)
        cells = counts.reset_index()
        cells["n"] = cells.positive + cells.negative
        if cells.n.eq(0).any():
            raise ValueError(f"No evaluable fibers in a selected H&E section at {cutoff}")
        yield NuclearDesign(f"prevalence_{cutoff:g}", sections, cells, False, False, cutoff)
    obs = f.loc[f.radial_eligible, ["section", "scored", "minimum"]].copy()
    if not obs.minimum.between(0, 1, inclusive="neither").all():
        raise ValueError("The continuous beta model requires interior radial minima. Review exact endpoints.")
    if set(obs.section) != set(sections.section):
        raise ValueError("No complete scored fibers in a selected H&E section")
    obs["log_y"] = np.log(obs.minimum)
    obs["log_1my"] = np.log1p(-obs.minimum)
    for adjusted in (False, True):
        by = ["section", "scored"] if adjusted else ["section"]
        cells = obs.groupby(by, as_index=False).agg(n=("minimum", "size"), mean=("minimum", "mean"),
                                                    log_y=("log_y", "sum"), log_1my=("log_1my", "sum"))
        name = "radial_count_adjusted" if adjusted else "radial"
        yield NuclearDesign(name, sections, cells, True, adjusted, None, obs)


def count_distribution(d):
    counts = d.cells.groupby("scored").n.sum()
    weights = counts.to_numpy() / counts.sum()
    x = np.log2(counts.index.to_numpy())
    return x - weights @ x, weights


def section_coordinates(participant, totals, center):
    """Orthonormal within-person contrasts and fixed data scales for sampling."""
    k = np.bincount(participant)
    basis = np.zeros((len(participant), len(participant) - len(k)))
    sizes = []
    start = 0
    for i, size in enumerate(k):
        indices = np.flatnonzero(participant == i)
        stop = start + size - 1
        basis[indices, start:stop] = helmert(size).T
        sizes.extend([totals[indices].mean()] * (size - 1))
        start = stop
    mean = np.bincount(participant, weights=center) / k
    return mean, basis, np.asarray(sizes)


def make_model(d, priors, alternate=False):
    import pymc as pm
    import pytensor.tensor as pt

    people, participant = np.unique(d.sections.participant, return_inverse=True)
    patient = d.sections.drop_duplicates("participant").set_index("participant").loc[people, "group"].eq("Patient")
    section_ids = pd.Index(d.sections.section)
    section_idx = section_ids.get_indexer(d.cells.section)
    n = d.cells.n.to_numpy()
    with pm.Model(coords={"section": section_ids.tolist(), "person": people.tolist()}) as model:
        intercept = pm.Normal("intercept", sigma=priors["intercept"])
        group = pm.Normal("patient_effect", sigma=priors["group"])
        person_sd = pm.HalfNormal("person_sd", sigma=priors["person"])
        section_sd = pm.HalfNormal("section_sd", sigma=priors["section"])
        fixed = intercept + group * patient.to_numpy(dtype=float)
        totals = np.bincount(section_idx, weights=n)
        y = d.cells["mean"] * n if d.radial else d.cells.positive
        center = logit((np.bincount(section_idx, weights=y) + 0.5) / (totals + 1))
        k = np.bincount(participant)
        if not alternate:
            # The person mean and its orthogonal section deviations are independent
            # Gaussians under the nested prior. Scale the deviations smoothly as the
            # section SD approaches zero. The change of variables is exact.
            mean, basis, sizes = section_coordinates(participant, totals, center)
            coordinate = pm.Flat("mean_coordinate", dims="person")
            person_mean = mean + coordinate / np.sqrt(np.bincount(participant, weights=totals))
            sd = pt.sqrt(person_sd**2 + section_sd**2 / k)
            pm.Potential("person_means", pm.logp(pm.Normal.dist(mu=fixed, sigma=sd), person_mean).sum())
            eta = person_mean[participant]
            if len(sizes):
                z = pm.Flat("deviation_coordinate", shape=len(sizes))
                shrink = 1 / pt.sqrt(1 + sizes * section_sd**2)
                standardized = z * shrink + (basis.T @ center) * sizes * section_sd * shrink**2
                pm.Potential("section_deviations", pt.sum(pt.log(shrink) - 0.5 * standardized**2))
                eta = eta + basis @ (section_sd * standardized)
        else:
            # Sample section logits on their measurement scale. Integrate the Gaussian
            # person intercept exactly within each block of 1, 2 or 3 (or more) sections.
            coordinate = pm.Flat("section_coordinate", dims="section")
            eta = center + coordinate / np.sqrt(totals)
            averaging = (np.arange(len(people))[:, None] == participant) / k[:, None]
            person_mean = averaging @ eta
            # Eigenvalues of sigma_section² I + sigma_person² 11' for each person.
            var = section_sd**2
            shared = var + k * person_sd**2
            logp = (pt.sum((eta - person_mean[participant])**2) / var
                    + (len(participant) - len(k)) * pt.log(var)
                    + pt.sum(pt.log(shared) + k * (person_mean - fixed)**2 / shared))
            pm.Potential("nested_intercepts", -0.5 * logp)
        eta = pm.Deterministic("section_logit", eta, dims="section")
        if d.radial:
            linear = eta[section_idx]
            if d.adjusted:
                x, _ = count_distribution(d)
                centered = pd.Series(x, index=np.sort(d.cells.scored.unique()))
                slope = pm.Normal("count_slope", sigma=priors["count_slope"])
                linear = linear + slope * d.cells.scored.map(centered).to_numpy()
            precision = pm.LogNormal("precision", mu=priors["log_precision_mean"], sigma=priors["log_precision_sd"])
            alpha = precision * pm.math.sigmoid(linear)
            beta = precision * pm.math.sigmoid(-linear)
            logp = (n.sum() * pt.gammaln(precision) - n @ (pt.gammaln(alpha) + pt.gammaln(beta))
                    + d.cells.log_y.to_numpy() @ (alpha - 1) + d.cells.log_1my.to_numpy() @ (beta - 1))
            pm.Potential("radial_likelihood", logp)
        else:
            pm.Binomial("positive", n=n, logit_p=eta[section_idx], observed=d.cells.positive.to_numpy())
    return model


def fitted_draws(d, post):
    if list(post.section.values) != list(d.sections.section):
        raise ValueError("Nuclear posterior section coordinates differ from the input")
    eta = post.section_logit.values
    if d.adjusted:
        # Standardize each section to the same pooled empirical count distribution.
        x, weights = count_distribution(d)
        slope = post.count_slope.values[..., None]
        fitted = sum(w * expit(eta + v * slope) for v, w in zip(x, weights))
    else:
        fitted = expit(eta)
    if not d.radial:
        fitted *= 100
    people = {person: fitted[..., idx].mean(axis=-1)
              for person, idx in d.sections.groupby("participant").indices.items()}
    groups = {g: np.mean([people[p] for p in members.participant.unique()], axis=0)
              for g, members in d.sections.groupby("group")}
    return people, groups["Patient"] - groups["Control"]
