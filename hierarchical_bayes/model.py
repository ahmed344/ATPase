"""Gaussian integration of the exact lognormal fiber likelihood and conditional draws."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cohort import select_fibers


@dataclass
class Design:
    cells: pd.DataFrame
    matrix: np.ndarray
    fixed_sd: np.ndarray
    random_index: np.ndarray
    scale_names: list
    coefficient_names: list
    residual_index: np.ndarray
    residual_names: list
    center: float


def prepare(fibers, metric, mode, priors):
    data = select_fibers(fibers, mode).copy()
    typed = mode == "typed"
    data["stratum"] = data.fiber_type if typed else "all"
    center = float(np.median(np.log(data[metric])))
    data["log_value"] = np.log(data[metric]) - center
    cells = data.groupby(["group", "person", "image_id", "stratum"]).log_value.agg(
        n="size", mean="mean", variance="var"
    ).reset_index()
    cells["ss"] = (cells.n - 1) * cells.variance.fillna(0)
    group = (cells.group == "Patient").to_numpy(dtype=float)
    fiber_type = (cells.stratum == "type_2").to_numpy(dtype=float) - 0.5
    fixed = {"intercept": np.ones(len(cells)), "group": group}
    if typed:
        fixed.update(type=fiber_type, interaction=group * fiber_type)
    fixed_sd = np.array([priors[k] for k in fixed])
    columns, names = list(fixed.values()), list(fixed)
    scale_names, random_index = [], []
    for level in ("person", "section"):
        ids = cells.person if level == "person" else cells.image_id
        for slope in ([False, True] if typed else [False]):
            family = level + ("_type" if slope else "")
            for ident in sorted(ids.unique()):
                indicator = (ids == ident).to_numpy(dtype=float)
                columns.append(indicator * fiber_type if slope else indicator)
                names.append(f"{family}/{ident}")
                random_index.append(len(scale_names))
            scale_names.append(family)
    residual_index, residual_names = pd.factorize(cells.group + "/" + cells.stratum, sort=True)
    return Design(cells, np.column_stack(columns), fixed_sd, np.asarray(random_index), scale_names,
                  names, residual_index, residual_names.tolist(), center)


def make_model(d, priors, standardized=False):
    import pymc as pm
    import pytensor.tensor as pt

    n = d.cells.n.to_numpy()
    ss = d.cells.ss.to_numpy()
    scale_prior = np.array([priors[k] for k in d.scale_names])
    coords = {"scale_family": d.scale_names, "residual_cell": d.residual_names}
    with pm.Model(coords=coords) as model:
        # The alternate coordinates express log scales relative to observed dispersions.
        # The Jacobian below preserves the original independent half-normal priors.
        residual_init = np.sqrt(np.bincount(d.residual_index, weights=ss) /
                                np.bincount(d.residual_index, weights=n))
        residual_init = np.maximum(residual_init, 0.01)
        if standardized:
            initial = np.r_[scale_prior / 3, residual_init]
            widths = np.r_[np.ones(len(scale_prior)),
                           1 / np.sqrt(2 * np.bincount(d.residual_index, weights=n))]
            raw = pm.Flat("scale_coordinates", shape=len(initial), initval=np.zeros(len(initial)))
            log_sd = np.log(initial) + widths * raw
            sd = pt.exp(log_sd)
            prior_sd = np.r_[scale_prior, np.repeat(priors["residual"], len(residual_init))]
            pm.Potential("scale_prior", (log_sd - 0.5 * (sd / prior_sd)**2).sum())
            random_sd = pm.Deterministic("random_sd", sd[:len(scale_prior)], dims="scale_family")
            residual_sd = pm.Deterministic("residual_sd", sd[len(scale_prior):], dims="residual_cell")
        else:
            random_sd = pm.HalfNormal("random_sd", sigma=scale_prior, dims="scale_family")
            residual_sd = pm.HalfNormal("residual_sd", sigma=priors["residual"],
                                        dims="residual_cell", initval=residual_init)
        cell_sd = residual_sd[d.residual_index]
        var = pt.concatenate([d.fixed_sd**2, random_sd[d.random_index]**2])
        covariance = (d.matrix * var) @ d.matrix.T + pt.diag(cell_sd**2 / n)
        # Each fiber contributes to both the mean term and within-cell sum of squares.
        # Integrating the Gaussian coefficients removes strongly correlated NUTS coordinates.
        means = pm.MvNormal.dist(mu=np.zeros(len(n)), cov=covariance)
        within = -((n - 1) * pt.log(cell_sd) + ss / (2 * cell_sd**2)).sum()
        pm.Potential("fiber_likelihood", pm.logp(means, d.cells["mean"].to_numpy()) + within)
    return model


def restore_coefficients(idata, d, seed):
    """Draw all fixed and random effects conditional on each sampled set of scales."""
    import xarray as xr

    post = idata.posterior
    shape = post.random_sd.shape[:2]
    random_sd = post.random_sd.values.reshape(-1, len(d.scale_names))
    residual = post.residual_sd.values.reshape(-1, len(d.residual_names))
    rng = np.random.default_rng(seed)
    samples = np.empty((len(random_sd), d.matrix.shape[1]))
    for start in range(0, len(samples), 256):
        part = slice(start, start + 256)
        rand = random_sd[part][:, d.random_index]
        sd = np.column_stack([np.broadcast_to(d.fixed_sd, (len(rand), len(d.fixed_sd))), rand])
        noise = residual[part][:, d.residual_index] / np.sqrt(d.cells.n.to_numpy())
        initial = rng.normal(size=sd.shape) * sd
        cross = d.matrix[None, :, :] * sd[:, None, :]**2
        covariance = cross @ d.matrix.T
        diag = np.arange(len(d.cells))
        covariance[:, diag, diag] += noise**2
        discrepancy = d.cells["mean"].to_numpy() - initial @ d.matrix.T - rng.normal(size=noise.shape) * noise
        weights = np.linalg.solve(covariance, discrepancy[..., None])
        samples[part] = initial + (cross.transpose(0, 2, 1) @ weights)[..., 0]
    post["coefficient"] = xr.DataArray(samples.reshape(*shape, -1), dims=("chain", "draw", "term"),
                                       coords={"term": d.coefficient_names})
    post.attrs["log_center"] = d.center
    return idata


def effect_draws(post, mode):
    coef = post.coefficient
    group = coef.sel(term="group").values
    if mode == "all":
        return {"all": 100 * np.expm1(group)}
    interaction = coef.sel(term="interaction").values
    return {"type_1": 100 * np.expm1(group - 0.5 * interaction),
            "type_2": 100 * np.expm1(group + 0.5 * interaction),
            "interaction": 100 * np.expm1(interaction)}
