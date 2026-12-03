import copy
import unittest

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
import yaml

from hierarchical_bayes.cohort import DEFAULT, select_fibers, validate_frames, validate_settings
from hierarchical_bayes.fitting import warning_flags
from hierarchical_bayes.model import effect_draws, prepare


class FiberHierarchyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load(DEFAULT.read_text())
        self.specimens = {"C1": ["Control", "blue"], "P1": ["Patient", "orange"]}
        self.sections = pd.DataFrame([
            dict(image_id=f"{s}__{xy}", source_slide=s, crop=f"{xy}.ome.tiff", n_fibers=5)
            for s, xy in [("C1", "12_30"), ("C1", "80_40"), ("P1", "12_30")]
        ])
        self.fibers = pd.DataFrame([
            dict(image_id=ident, label=j + 1, area_um2=value * (i + 1), min_feret_um=np.sqrt(value),
                 fiber_type=["type_1", "type_1", "type_2", "type_2", "unresolved"][j])
            for i, ident in enumerate(self.sections.image_id) for j, value in enumerate([20, 45, 80, 90, 60])
        ])

    def test_section_local_labels_and_unresolved(self):
        frame, coverage = validate_frames(self.fibers, self.sections, self.specimens)
        self.assertEqual(frame.image_id.nunique(), 3)
        self.assertEqual(frame.person.nunique(), 2)
        self.assertEqual(coverage.unresolved.sum(), 3)
        self.assertEqual(len(select_fibers(frame, "all")), 15)
        self.assertEqual(len(select_fibers(frame, "typed")), 12)
        for field, value in [("label", 2), ("fiber_type", "unknown"), ("area_um2", 0), ("min_feret_um", np.inf),
                             ("image_id", "missing")]:
            with self.subTest(field=field):
                bad = self.fibers.copy()
                bad.loc[0, field] = value
                with self.assertRaises(ValueError):
                    validate_frames(bad, self.sections, self.specimens)
        with self.assertRaises(ValueError):
            validate_frames(self.fibers.iloc[:-1], self.sections, self.specimens)

    def test_grouped_loglikelihood_matches_every_fiber(self):
        # Compare likelihood ratios so all scale-independent normalizing constants cancel.
        frame, _ = validate_frames(self.fibers, self.sections, self.specimens)
        d = prepare(frame, "area_um2", "typed", self.cfg["priors"])
        frame = select_fibers(frame, "typed")
        n = d.cells.n.to_numpy()
        y = np.concatenate([np.log(frame.loc[(frame.image_id == r.image_id) & (frame.fiber_type == r.stratum),
                                              "area_um2"]) - d.center for r in d.cells.itertuples()])
        full_matrix = np.repeat(d.matrix, n, axis=0)
        def exact_and_collapsed(random_sd, residual):
            var = np.r_[d.fixed_sd**2, random_sd[d.random_index]**2]
            fiber_sd = np.repeat(residual[d.residual_index], n)
            exact = multivariate_normal.logpdf(y, cov=(full_matrix * var) @ full_matrix.T + np.diag(fiber_sd**2))
            sd = residual[d.residual_index]
            means = multivariate_normal.logpdf(d.cells["mean"], cov=(d.matrix * var) @ d.matrix.T + np.diag(sd**2 / n))
            within = -np.sum((n - 1) * np.log(sd) + d.cells.ss / (2 * sd**2))
            return np.array([exact, means + within])
        difference = (exact_and_collapsed(np.array([.3, .2, .4, .1]), np.array([.2, .4, .3, .5])) -
                      exact_and_collapsed(np.array([.2, .6, .3, .2]), np.array([.5, .2, .4, .2])))
        self.assertAlmostEqual(*difference, places=9)

    def test_contrasts_and_conditional_draws(self):
        import arviz as az
        import xarray as xr
        from hierarchical_bayes.model import restore_coefficients

        frame, _ = validate_frames(self.fibers, self.sections, self.specimens)
        d = prepare(frame, "area_um2", "typed", self.cfg["priors"])
        shape = (2, 4000, 4)
        post = az.from_dict(posterior={"random_sd": np.full(shape, .28), "residual_sd": np.full(shape, .4)})
        restore_coefficients(post, d, 918)
        var = np.r_[d.fixed_sd**2, np.repeat(.28**2, len(d.random_index))]
        covariance = (d.matrix * var) @ d.matrix.T + np.diag(.4**2 / d.cells.n)
        exact_mean = var * (d.matrix.T @ np.linalg.solve(covariance, d.cells["mean"]))
        np.testing.assert_allclose(post.posterior.coefficient.mean(("chain", "draw")), exact_mean, atol=.023)
        c = xr.Dataset({"coefficient": (("chain", "draw", "term"), [[[np.log(2), np.log(4)]]])},
                       coords={"term": ["group", "interaction"]})
        actual = effect_draws(c, "typed")
        for key, expected in (("type_1", 0), ("type_2", 300), ("interaction", 300)):
            self.assertAlmostEqual(actual[key].item(), expected)
        self.assertAlmostEqual(effect_draws(c, "all")["all"].item(), 100)

    def test_retry_criteria_and_schedule(self):
        from hierarchical_bayes.report import tail_mismatch
        values = dict(divergences=0, depth_hits=0, max_rhat=1.002, min_bulk_ess=2000,
                      min_tail_ess=1000, min_bfmi=0.8)
        self.assertEqual(warning_flags(values, self.cfg["diagnostics"]), [])
        for key, bad in [("divergences", 1), ("depth_hits", 1), ("max_rhat", 1.02), ("min_bulk_ess", 100),
                         ("min_tail_ess", 100), ("min_bfmi", 0.1)]:
            self.assertEqual(len(warning_flags({**values, key: bad}, self.cfg["diagnostics"])), 1)
        validate_settings(self.cfg)
        bad = copy.deepcopy(self.cfg)
        bad["sampling"]["attempts"][1]["target_accept"] = .9
        with self.assertRaises(ValueError):
            validate_settings(bad)
        checks = pd.DataFrame(dict(quantile=[.1, .1, .9, .9], inside=[True, False, True, True]))
        self.assertFalse(tail_mismatch(checks))
        checks.loc[0, "inside"] = False
        self.assertTrue(tail_mismatch(checks))

    def test_chain_ranks_keep_chain_identity(self):
        from hierarchical_bayes.diagnostic_plots import ranked_shares

        values = np.arange(100)
        _, mixed = ranked_shares(np.stack([values, values[::-1]]), bins=10)
        np.testing.assert_array_equal(mixed, 1)
        _, separated = ranked_shares(np.stack([values, values + 100]), bins=10)
        np.testing.assert_array_equal(separated[0], [2]*5 + [0]*5)
        np.testing.assert_array_equal(separated[1], [0]*5 + [2]*5)

    def test_predictive_curves_share_the_quantile_simulations(self):
        from types import SimpleNamespace
        import xarray as xr
        from hierarchical_bayes.report import predictive_checks, predictive_summary

        fibers, _ = validate_frames(self.fibers, self.sections, self.specimens)
        self.cfg["diagnostics"]["predictive_draws"] = 5
        a = SimpleNamespace(config=self.cfg, fibers=fibers)
        d = prepare(fibers, "area_um2", "typed", self.cfg["priors"])
        post = xr.Dataset({
            "coefficient": (("chain", "draw", "term"), np.zeros((2, 5, len(d.coefficient_names)))),
            "residual_sd": (("chain", "draw", "residual_cell"), np.full((2, 5, len(d.residual_names)), .2)),
        }, coords={"term": d.coefficient_names, "residual_cell": d.residual_names})
        rows, histograms, edges = predictive_summary(a, post, "area_um2", "typed", distributions=True)
        self.assertEqual(rows, predictive_checks(a, post, "area_um2", "typed"))
        for (group, stratum), (observed, replicated) in histograms.items():
            subset = fibers.loc[(fibers.group == group) & (fibers.fiber_type == stratum)]
            expected = 100 * np.histogram(np.log(subset.area_um2), edges)[0] / len(subset)
            np.testing.assert_array_equal(observed, expected)
            self.assertEqual(replicated.shape, (5, len(edges)-1))
            self.assertTrue((replicated.sum(axis=1) <= 100).all())
