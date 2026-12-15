"""Reconcile the mounted age-matched report, contrast draws, tissue counts and figure annotations."""
import argparse
from contextlib import closing

import arviz as az
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit

from atpase.config import config, parse_args
from atpase.storage import verify_links
from hierarchical_bayes.age_figures import PREVALENCE, parts
from hierarchical_bayes.cohort import METRICS


def main():
    root = config().path("age_matched")
    key = ["patient", "control", "metric", "stratum"]
    def read(name):
        return pd.read_csv(root / name, float_precision="round_trip")

    results = read("contrasts.csv").set_index(key, verify_integrity=True)
    samples = read("contrast_draws.csv.gz").set_index([*key, "chain", "draw"], verify_integrity=True).sort_index()
    figures = read("figure_manifest.csv")
    fast = read("fast_myo_coverage.csv").groupby("person").sum(numeric_only=True)
    he = read("he_coverage.csv").groupby("person").sum(numeric_only=True)
    pairs = {("P3", "C3"): 29879, ("P1", "C2"): 11274, ("P2", "C2"): 24499}
    expected = {(p, c, m, s) for p, c in pairs for m in [*METRICS, *PREVALENCE, "radial"]
                for s in (("all", "type_1", "type_2") if m in METRICS else ("all",))}
    assert set(results.index) == set(samples.index.droplevel(["chain", "draw"])) == expected
    for pair, total in pairs.items():
        assert fast.loc[list(pair), "all"].sum() == total
    assert len(set(results.trace)) == 21
    for (patient, control, metric, stratum), r in results.iterrows():
        with closing(az.from_netcdf(root / r.trace)) as trace:
            post = trace.posterior
            if metric in METRICS:
                coef = post.coefficient
                assert set(post.scale_family.values) == ({"section"} if stratum == "all" else {"section", "section_type"})
                sections = [v.split("/", 1)[1] for v in post.term.values if v.startswith("section/")]
                log_ratio = coef.sel(term="group").values.copy()
                if stratum != "all":
                    log_ratio += (.5 if stratum == "type_2" else -.5) * coef.sel(term="interaction").values
                delta = 100 * np.expm1(log_ratio)
                expected_counts = fast[stratum]
            else:
                assert "person_sd" not in post
                sections = list(post.section.values)
                owners = np.array([s.split()[0] for s in sections])
                rate = expit(post.section_logit.transpose("chain", "draw", "section").values)
                delta = rate[..., owners == patient].mean(-1) - rate[..., owners == control].mean(-1)
                if metric in PREVALENCE:
                    delta *= 100
                expected_counts = he[metric + "_n"]
            assert {s.split()[0] for s in sections} == {patient, control}
            coord = pd.MultiIndex.from_product([post.chain.values, post.draw.values], names=["chain", "draw"])
            exported = samples.loc[(patient, control, metric, stratum), "delta"]
            pd.testing.assert_index_equal(coord, exported.index)
            np.testing.assert_allclose(exported, delta.ravel(), rtol=1e-12, atol=1e-12)
            lo, hi = az.hdi(delta.ravel(), hdi_prob=.95)
            prob = 100 * max(np.mean(delta > 0), np.mean(delta < 0))
            np.testing.assert_allclose([r.estimate, r.low, r.high, r.pd_pct], [np.median(delta), lo, hi, prob])
        selected = figures.loc[(figures.patient == patient) & (figures.control == control) &
                               (figures.metric == metric) & (figures.stratum == stratum)]
        styles = {"bars"} if metric in PREVALENCE else {"bars", "super_violin", "beeswarm"}
        assert set(selected["style"]) == styles and len(selected) == len(styles)
        assert selected.annotation.eq("  ".join(parts(r))).all()
        assert selected.patient_n.eq(expected_counts[patient]).all() and selected.control_n.eq(expected_counts[control]).all()
    assert figures.png.nunique() == 23
    for png, group in figures.groupby("png"):
        assert set(zip(group.patient, group.control)) == set(pairs)
        older = group.loc[group.control.eq("C2")].set_index("patient")
        np.testing.assert_allclose(older.loc[["P1", "P2"], "bracket_height"], [1.035, 1.225], rtol=0, atol=1e-12)
        with Image.open(root / png) as img:
            img.verify()
    verify_links(root / "report.html")
    print("Verified 27 pairwise contrasts against NetCDF draws, 23 comparison plots and all report links.")


if __name__ == "__main__":
    parse_args(argparse.ArgumentParser(description=__doc__))
    main()
