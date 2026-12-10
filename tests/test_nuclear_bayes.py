import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import betaln, expit
from scipy.stats import beta
import xarray as xr
import yaml

from hierarchical_bayes.central_prevalence import central_counts, central_design
from hierarchical_bayes.cohort import DEFAULT
from hierarchical_bayes.nuclear_fitting import active_designs, checkpoint_directory
from hierarchical_bayes.nuclear_inputs import NuclearData, fiber_status, reconcile_section
from hierarchical_bayes.nuclear_model import count_distribution, designs, fitted_draws, section_coordinates
from hierarchical_bayes.nuclear_report import interval, rates


class NuclearHierarchyTests(unittest.TestCase):
    def setUp(self):
        # Sparse labels, zero detections, shared nuclei, rejected artifacts and unresolved rays.
        self.f = pd.DataFrame([
            (2, "negative", "", 0, 0, 0, 0), (5, "positive", "", 1, 0, 1, 0),
            (8, "negative", "", 0, 1, 0, 0), (11, "indeterminate", "", 0, 1, 1, 0),
            (20, "excluded", "defect", 0, 0, 0, 1), (32, "positive", "", 2, 0, 0, 1)],
            columns=["label", "status", "reason", "internalized", "peripheral", "unresolved", "excluded"])
        self.p = pd.DataFrame([
            (5, 1, .75, "internalized"), (5, 2, None, "unresolved"), (8, 1, .80, "peripheral"),
            (11, 4, .79, "peripheral"), (11, 6, None, "unresolved"), (20, 2, None, "excluded"),
            (32, 7, .70, "internalized"), (32, 8, .55, "internalized"), (32, 9, None, "excluded")],
            columns=["fiber_label", "nucleus_label", "ratio", "position"])
        for frame in (self.f, self.p):
            frame["participant"] = "P1"
            frame["section"] = "s"

    def test_central_cutoff_and_fiber_denominator(self):
        pairs = self.p.copy()
        pairs.loc[pairs.fiber_label.eq(5) & pairs.ratio.notna(), "ratio"] = .25
        pairs.loc[pairs.fiber_label.eq(32) & pairs.ratio.notna(), "ratio"] = [.12, .23]
        f = reconcile_section(self.f, pairs, "P1", "s", .75)
        # Zero nuclei, boundary tie plus unresolved, peripheral, unresolved, QC, two central nuclei.
        self.assertEqual(list(fiber_status(f, .25)),
                         ["negative", "positive", "negative", "indeterminate", "excluded", "positive"])
        sections = pd.DataFrame([dict(participant="P1", group="Patient", section="s")])
        data = NuclearData(f, sections, (.75,), (), None, {})
        d = central_design(data, .25)
        rows, people = central_counts(d)
        for frame in (rows, people):
            self.assertEqual(frame.loc[0, ["positive", "evaluable", "indeterminate", "qc_excluded"]].tolist(),
                             [2, 4, 1, 1])
        just_below = central_design(data, np.nextafter(.25, 0))
        self.assertEqual(just_below.cells.loc[0, ["positive", "n", "indeterminate"]].tolist(), [1, 3, 2])
        for bad in (0, 1, float("nan"), "0.25"):
            with self.assertRaisesRegex(ValueError, "central_cutoff"):
                central_design(data, bad)

    def test_hdi_for_skewed_contrast(self):
        draws = np.arange(100, dtype=float).reshape(4, 25) ** 2
        hdi = interval(draws)
        self.assertEqual(hdi["interval"], "95% HDI")
        self.assertEqual((hdi["low"], hdi["high"]), (0, 95 ** 2))
        self.assertEqual(hdi["median"], np.median(draws))

    def test_active_designs_select_one_radial_outcome(self):
        fibers = reconcile_section(self.f, self.p, "P1", "s", .75)
        sections = pd.DataFrame([dict(participant="P1", group="Patient", section="s")])
        data = NuclearData(fibers, sections, (.75, .70, .80), (), None, {})
        models = active_designs(data, .25)
        self.assertEqual([d.name for d in models],
                         ["prevalence_0.75", "prevalence_0.7", "prevalence_0.8", "radial", "central_nucleation"])
        radial, = [d for d in models if d.radial]
        self.assertFalse(radial.adjusted)
        self.assertEqual(radial.cells.n.sum(), fibers.radial_eligible.sum())

    def test_changing_central_cutoff_only_invalidates_its_own_fit(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        a = SimpleNamespace(config=yaml.safe_load(DEFAULT.read_text()), output=root,
                            effective={"specimens": {"C2": ["Control", "blue"], "P1": ["Patient", "orange"]}})
        data = SimpleNamespace(cutoffs=(.75, .70, .80), source=root, hashes={})
        legacy = checkpoint_directory(a, data, create=True)
        central = checkpoint_directory(a, data, create=True, central=True)
        self.assertNotEqual(legacy, central)
        self.assertEqual(central, checkpoint_directory(a, data, create=False, central=True))
        a.config["nuclear"]["central_cutoff"] = .20
        self.assertEqual(legacy, checkpoint_directory(a, data, create=False))
        with self.assertRaisesRegex(ValueError, "Missing compatible"):
            checkpoint_directory(a, data, create=False, central=True)

    def test_denominators_threshold_ties_and_complete_radial_calls(self):
        f = reconcile_section(self.f, self.p, "P1", "s", .75)
        np.testing.assert_array_equal(fiber_status(f, .75), self.f.status)
        self.assertEqual(list(fiber_status(f, .70)), ["negative", "indeterminate", "negative", "indeterminate",
                                                     "excluded", "positive"])
        self.assertEqual(list(fiber_status(f, .80)), ["negative", "positive", "positive", "positive",
                                                     "excluded", "positive"])
        self.assertEqual(list(f.loc[f.radial_eligible, "minimum"]), [.8, .55])
        self.assertTrue(np.isnan(f.minimum.iloc[0]))
        for pairs in (self.p.iloc[1:], pd.concat([self.p, self.p.iloc[:1]]),
                      self.p.assign(section="wrong"), self.p.assign(ratio=0.25)):
            with self.assertRaises(ValueError):
                reconcile_section(self.f, pairs, "P1", "s", .75)
        with self.assertRaisesRegex(ValueError, "status"):
            reconcile_section(self.f.assign(status="negative"), self.p, "P1", "s", .75)
        bound = rates(pd.DataFrame([dict(evaluable=4, positive=2, indeterminate=1,
                                         internalized=3, classified_overlaps=5)])).iloc[0]
        self.assertEqual((bound.indeterminate_negative_pct, bound.indeterminate_positive_pct), (40, 60))

    def test_actual_section_layout_weighting_and_common_counts(self):
        layout = {"C2": 3, "C3": 2, "P1": 1, "P10": 2, "P2": 2, "P3": 2}
        sections = pd.DataFrame([dict(section=f"{p}-{j}", participant=p, group="Control" if p[0]=="C" else "Patient")
                                 for p, k in layout.items() for j in range(k)])
        f = reconcile_section(self.f, self.p, "P1", "s", .75)
        fibers = pd.concat([pd.concat([f.assign(section=s)] * (1 + i)) for i, s in enumerate(sections.section)])
        data = SimpleNamespace(sections=sections, fibers=fibers, cutoffs=(.75, .70, .80))
        main, low, high, radial, adjusted = designs(data)
        self.assertEqual(low.cells.n.sum(), 3 * sum(range(1, 13)))
        self.assertEqual(high.cells.n.sum(), 5 * sum(range(1, 13)))
        self.assertEqual(radial.cells.n.sum(), 2 * sum(range(1, 13)))
        eta = np.linspace(-2, 2, 12)[None, None, :]
        post = xr.Dataset({"section_logit": (("chain", "draw", "section"), eta),
                           "count_slope": (("chain", "draw"), [[1.]])}, coords={"section": sections.section.values})
        people, contrast = fitted_draws(main, post)
        expected = expit(eta.ravel()) * 100
        self.assertAlmostEqual(people["C2"].item(), expected[:3].mean())
        patient = np.mean([expected[5], expected[6:8].mean(), expected[8:10].mean(), expected[10:].mean()])
        control = (expected[:3].mean() + expected[3:5].mean()) / 2
        self.assertAlmostEqual(contrast.item(), patient - control)
        self.assertNotAlmostEqual(contrast.item(), expected[5:].mean() - expected[:5].mean())
        # Unbalance count mixes across sections. The adjusted prediction uses the pooled distribution everywhere.
        adjusted.cells.loc[(adjusted.cells.section=="C2-0") & adjusted.cells.scored.eq(1), "n"] += 200
        x, weights = count_distribution(adjusted)
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertAlmostEqual(x @ weights, 0)
        standardized = sum(w * expit(eta.ravel() + v) for w, v in zip(weights, x))
        estimates, _ = fitted_draws(adjusted, post)
        self.assertAlmostEqual(estimates["P1"].item(), standardized[5])
        with self.assertRaisesRegex(ValueError, "coordinates"):
            fitted_draws(main, post.isel(section=slice(None, None, -1)))

    def test_beta_sufficient_statistics_and_nested_prior(self):
        f = reconcile_section(self.f, self.p, "P1", "s", .75)
        sections = pd.DataFrame([dict(section="s", participant="P1", group="Patient")])
        data = SimpleNamespace(sections=sections, fibers=f, cutoffs=(.75,))
        for d in list(designs(data))[1:]:
            cell = d.cells
            mu = expit(.4 + .1 * np.log2(cell.scored)) if d.adjusted else expit(.4)
            alpha, b = 8 * mu, 8 * (1-mu)
            logp = (-cell.n * betaln(alpha, b) + (alpha-1)*cell.log_y + (b-1)*cell.log_1my).sum()
            raw = f.loc[f.radial_eligible]
            mu = expit(.4 + .1 * np.log2(raw.scored)) if d.adjusted else expit(.4)
            self.assertAlmostEqual(logp, beta.logpdf(raw.minimum, 8*mu, 8*(1-mu)).sum())
        ids = np.repeat([0, 1, 2], [1, 2, 3])
        mean, basis, sizes = section_coordinates(ids, np.arange(6)+1, np.arange(6))
        np.testing.assert_allclose(mean, [0, 1.5, 4])
        self.assertEqual(len(sizes), 3)
        # Covariance from independent person means and orthogonal deviations recovers both variance components.
        indicator = np.eye(3)[ids]
        actual = (indicator * (.7**2 + .2**2 / np.bincount(ids))) @ indicator.T + .2**2 * basis @ basis.T
        np.testing.assert_allclose(actual, .7**2 * (indicator @ indicator.T) + .2**2 * np.eye(6))
