"""Summaries of joint posterior contrasts and within-biopsy crop comparisons."""
from itertools import combinations

import arviz as az
import numpy as np
import pandas as pd


STRATA = {"all": "All fibers", "type_1": "Type 1", "type_2": "Type 2"}
SUMMARY_FIELDS = ("change_pct", "hdi_low_pct", "hdi_high_pct", "direction_probability_pct",
                  "probability_positive_pct", "supported", "r_hat", "ess_bulk", "ess_tail")


def posterior_summaries(effects):
    """Keep chain and draw identity for diagnostics, then summarize percent changes."""
    if not effects:
        return {}
    stats = az.summary(az.from_dict(posterior=effects), kind="diagnostics", round_to="none")
    summaries = {}
    for key, draws in effects.items():
        draws = draws.ravel()
        lo, hi = az.hdi(draws, hdi_prob=0.95)
        p = np.mean(draws > 0)
        summaries[key] = dict(change_pct=np.median(draws), hdi_low_pct=lo, hdi_high_pct=hi,
                              direction_probability_pct=100 * max(p, 1 - p), probability_positive_pct=100 * p,
                              supported=bool(lo > 0 or hi < 0),
                              **stats.loc[key, ["r_hat", "ess_bulk", "ess_tail"]].to_dict())
    return summaries


def section_comparisons(a, post, metric, mode, design):
    """Compare fitted medians for the observed sections of the same person and stratum."""
    strata = ["all"] if mode == "all" else ["type_1", "type_2"]
    fibers = a.fibers
    medians = (fibers.groupby("image_id")[metric].median() if mode == "all" else
               fibers.groupby(["image_id", "fiber_type"])[metric].median())
    cells = design.cells.reset_index().set_index(["image_id", "stratum"])["index"]
    coef = post.coefficient.transpose("chain", "draw", "term").load()

    # validate_frames established that image_id ends with the source crop's x_y.
    inventory = a.coverage.copy()
    location = inventory.image_id.str.rsplit("__", n=1, expand=True)
    xy = location[1].str.extract(r"^(\d+)_(\d+)$")
    if xy.isna().any().any():
        raise ValueError("Expected section crop coordinates in level-0 pixels")
    inventory[["x", "y"]] = xy.astype(int)
    inventory["slide"] = location[0]
    inventory = inventory.sort_values(["y", "x"])

    rows, effects = [], {}
    for person, (group, _) in a.effective["specimens"].items():
        sections = inventory.loc[inventory.person == person]
        if sections.empty or sections.slide.nunique() != 1:
            raise ValueError(f"{person}: expected section crops on the same slide")
        records = sections.to_dict("records")
        for pair in combinations(records, min(2, len(records))):
            for stratum in strata:
                row = dict(metric=metric, mode=mode, stratum=stratum, group=group, person=person)
                for label, section in zip(("a", "b"), pair):
                    ident = section["image_id"]
                    median_key = ident if mode == "all" else (ident, stratum)
                    row.update({f"section_{label}": ident, f"x_{label}_px": section["x"],
                                f"y_{label}_px": section["y"], f"n_{label}": section[stratum],
                                f"observed_median_{label}": medians.get(median_key, np.nan)})
                if len(pair) == 1:
                    row["status"] = "One section available."
                elif min(row["n_a"], row["n_b"]) == 0:
                    row["status"] = "No eligible pair."
                else:
                    # Population and person terms cancel within a stratum of the same biopsy.
                    a_id, b_id = row["section_a"], row["section_b"]
                    delta = coef.sel(term=f"section/{b_id}").values - coef.sel(term=f"section/{a_id}").values
                    if mode == "typed":
                        weight = design.matrix[cells[b_id, stratum], design.coefficient_names.index("type")]
                        slope = coef.sel(term=f"section_type/{b_id}").values - coef.sel(term=f"section_type/{a_id}").values
                        delta += weight * slope
                    effects[str(len(rows))] = 100 * np.expm1(delta)
                    row["status"] = "Estimated"
                rows.append(row)
    summaries = posterior_summaries(effects)
    for i, row in enumerate(rows):
        row.update(summaries.get(str(i), {}))
    columns = ["metric", "mode", "stratum", "group", "person", "status"]
    for label in ("a", "b"):
        columns.extend([f"section_{label}", f"x_{label}_px", f"y_{label}_px",
                        f"n_{label}", f"observed_median_{label}"])
    result = pd.DataFrame(rows, columns=[*columns, *SUMMARY_FIELDS])
    return result.astype({f"{key}_{label}{suffix}": "Int64" for label in ("a", "b")
                          for key, suffix in (("x", "_px"), ("y", "_px"), ("n", ""))})
