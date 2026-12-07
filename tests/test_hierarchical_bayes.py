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

    def test_png_only_layout_upgrades_existing_figures(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import matplotlib.pyplot as plt
        from hierarchical_bayes.figures import save_figure
        from hierarchical_bayes.report import remove_legacy_exports

        with TemporaryDirectory() as tmp:
            figures = Path(tmp) / "figures"
            superplots = []
            legacy = []
            for style in ("super_violin", "super_beeswarm"):
                png = save_figure(plt.figure(), figures / f"{style}s", f"area_um2_all_{style}")
                superplots.append(png.relative_to(tmp).as_posix())
                old_png = figures / png.name
                legacy.extend([old_png, old_png.with_suffix(".pdf")])
            diagnostic = save_figure(plt.figure(), figures / "diagnostics", "overview")
            legacy.append(diagnostic.with_suffix(".pdf"))
            self.assertEqual(list(figures.rglob("*.pdf")), [])
            unrelated = figures / "notes.pdf"
            for path in [*legacy, unrelated]:
                path.touch()
            for _ in range(2):
                remove_legacy_exports(figures, superplots, [diagnostic])
            self.assertFalse(any(path.exists() for path in legacy))
            self.assertTrue(all((Path(tmp) / path).is_file() for path in superplots))
            self.assertTrue(diagnostic.is_file() and unrelated.is_file())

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

    def test_type_contrasts_weight_people_and_preserve_joint_draws(self):
        import xarray as xr
        from hierarchical_bayes.cohort import Analysis
        from hierarchical_bayes.report import type_effect_draws

        # Specify ratios of type 1 to type 2 directly, with different and equal effects across groups.
        control = np.array([[.5, 1, 2], [1.5, .8, 1]])
        patient = np.array([[1.5, 2, 1], [.5, .8, 1]])
        terms = np.stack([-np.log(control), np.log(control / patient)], axis=-1)
        post = xr.Dataset({"coefficient": (("chain", "draw", "term"), terms)},
                          coords={"term": ["type", "interaction"]})
        people = pd.DataFrame({"person": ["P1", "P2", "P3", "P4", "C1", "C2", "C3"],
                               "group": ["Patient"] * 4 + ["Control"] * 3})
        repeated = pd.concat([people, people.iloc[[0] * 40 + [4] * 3]])
        for inventory in (people, repeated):
            analysis = Analysis({}, pd.DataFrame(), inventory, None, {}, {})
            actual = type_effect_draws(post, analysis.people_per_group)
            for key, ratio in [("patients", patient), ("controls", control),
                               ("all", patient ** (4 / 7) * control ** (3 / 7))]:
                np.testing.assert_allclose(actual["type_1_vs_type_2_" + key], 100 * (ratio - 1), atol=1e-12)

    def test_section_contrasts_follow_slide_order_and_joint_type_slopes(self):
        import arviz as az
        import xarray as xr
        from hierarchical_bayes.cohort import Analysis
        from hierarchical_bayes.contrasts import SUMMARY_FIELDS, section_comparisons

        # A is topmost despite its larger x. P1 has the same crop coordinates as C1/B.
        ids = ["C1__900_9", "C1__80_40", "P1__80_40"]
        fibers = self.fibers.replace({"image_id": dict(zip(self.sections.image_id, ids))})
        sections = self.sections.assign(image_id=ids, crop=["900_9.ome.tiff", "80_40.ome.tiff", "80_40.ome.tiff"])
        frame, coverage = validate_frames(fibers, sections, self.specimens)
        a = Analysis(self.cfg, frame, coverage, None, {"specimens": self.specimens}, {})
        rng = np.random.default_rng(413)
        center = rng.normal(.16, .08, (4, 100))
        slope = center * 2 + rng.normal(.20, .04, (4, 100))
        for mode in ("all", "typed"):
            design = prepare(frame, "area_um2", mode, self.cfg["priors"])
            names = design.coefficient_names
            draws = rng.normal(size=(*center.shape, len(names)))
            for family, diff in [("section", center), ("section_type", slope)]:
                if f"{family}/{ids[0]}" in names:
                    draws[..., names.index(f"{family}/{ids[1]}")] = draws[..., names.index(f"{family}/{ids[0]}")] + diff
            post = xr.Dataset({"coefficient": (("chain", "draw", "term"), draws[..., ::-1])},
                              coords={"term": names[::-1]})
            result = section_comparisons(a, post, "area_um2", mode, design)
            for row in result.itertuples():
                sub = frame if row.stratum == "all" else frame.loc[frame.fiber_type == row.stratum]
                for label in (("a", "b") if row.person == "C1" else ("a",)):
                    obs = sub.loc[sub.image_id == getattr(row, f"section_{label}"), "area_um2"]
                    self.assertEqual(len(obs), getattr(row, f"n_{label}"))
                    self.assertEqual(obs.median(), getattr(row, f"observed_median_{label}"))
                if row.person == "P1":
                    self.assertEqual(row.status, "One section available.")
                    self.assertEqual(row.section_a, ids[2])
                    for field in ("section_b", "n_b", "x_b_px", "y_b_px", "observed_median_b", *SUMMARY_FIELDS):
                        self.assertTrue(pd.isna(getattr(row, field)), field)
                    continue
                self.assertEqual((row.section_a, row.section_b, row.x_a_px, row.y_a_px), (*ids[:2], 900, 9))
                log_ratio = {"all": center, "type_1": center - slope / 2, "type_2": center + slope / 2}[row.stratum]
                pct = 100 * np.expm1(log_ratio)
                np.testing.assert_allclose([row.change_pct, row.hdi_low_pct, row.hdi_high_pct],
                                           [np.median(pct), *az.hdi(pct.ravel(), hdi_prob=.95)])
                p = (pct > 0).mean()
                self.assertAlmostEqual(row.direction_probability_pct, 100 * max(p, 1 - p))
                reference = az.summary(az.from_dict(posterior={"delta": pct}), kind="diagnostics", round_to="none")
                np.testing.assert_allclose([row.r_hat, row.ess_bulk, row.ess_tail],
                                           reference.loc["delta", ["r_hat", "ess_bulk", "ess_tail"]])

    def test_pooled_section_plots_match_crop_colors_measurements_and_medians(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import matplotlib.pyplot as plt
        from matplotlib.collections import PathCollection, PolyCollection
        from matplotlib.markers import MarkerStyle
        import xarray as xr
        from hierarchical_bayes.cohort import Analysis
        from hierarchical_bayes.contrasts import section_comparisons
        from hierarchical_bayes.figures import section_palette
        from hierarchical_bayes.section_plots import section_superplot

        # Equal y uses numeric x as the tie-breaker. One resolved stratum is empty in B.
        ids = ["C1__9_30", "C1__100_30", "P1__12_30"]
        fibers = self.fibers.replace({"image_id": dict(zip(self.sections.image_id, ids))})
        fibers.loc[(fibers.image_id == ids[1]) & (fibers.fiber_type == "type_2"), "fiber_type"] = "unresolved"
        sections = self.sections.assign(image_id=ids, crop=["9_30.ome.tiff", "100_30.ome.tiff", "12_30.ome.tiff"])
        fibers, coverage = validate_frames(fibers, sections, self.specimens)
        design = prepare(fibers, "area_um2", "typed", self.cfg["priors"])
        draws = np.random.default_rng(718).normal(size=(2, 50, len(design.coefficient_names)))
        post = xr.Dataset({"coefficient": (("chain", "draw", "term"), draws)}, coords={"term": design.coefficient_names})
        with TemporaryDirectory() as tmp:
            a = Analysis(self.cfg, fibers, coverage, Path(tmp), {"specimens": self.specimens},
                         {p: color for p, (_, color) in self.specimens.items()})
            palette = section_palette(a)
            triangle = MarkerStyle("^")
            triangle_path = triangle.get_path().transformed(triangle.get_transform())
            rows = section_comparisons(a, post, "area_um2", "typed", design)
            for stratum, subset in rows.groupby("stratum"):
                c1 = subset.loc[subset.person == "C1"].iloc[0]
                self.assertEqual((c1.section_a, c1.section_b), tuple(ids[:2]))
                if stratum == "type_2":
                    self.assertEqual(c1.n_b, 0)
                    self.assertTrue(pd.isna(c1.observed_median_b) and pd.isna(c1.change_pct))
                for style in ("super_violin", "super_beeswarm"):
                    with patch("hierarchical_bayes.section_plots.save_figure", return_value=a.output / "plot.png") as save:
                        records = section_superplot(a, "area_um2", stratum, style, subset, a.output / "figures")
                    fig = save.call_args.args[0]
                    self.addCleanup(plt.close, fig)
                    fig.canvas.draw()
                    self.assertEqual(len(fig.axes), 2)
                    np.testing.assert_equal(fig.axes[0].get_ylim(), fig.axes[1].get_ylim())
                    for ax, record, row in zip(fig.axes, records, subset.itertuples(), strict=True):
                        self.assertIn(row.person, [t.get_text() for t in ax.texts])
                        labels = ax.get_xticklabels()
                        self.assertEqual(len(labels), 1 if row.person == "P1" else 2)
                        observed = {}
                        for label, tick in zip(("a", "b"), labels):
                            ident = getattr(row, f"section_{label}")
                            obs = fibers.loc[(fibers.image_id == ident) & (fibers.fiber_type == stratum), "area_um2"]
                            x, y = ident.split("__")[1].split("_")
                            self.assertIn(f"{label.upper()}   ({x}, {y})", tick.get_text())
                            self.assertIn(f"n = {len(obs)}", tick.get_text())
                            swatch, = [line for line in ax.lines if line.get_label() == ident]
                            np.testing.assert_allclose(swatch.get_color(), palette[ident])
                            self.assertAlmostEqual(swatch.get_xdata().mean(), tick.get_position()[0])
                            if len(obs):
                                observed[ident] = obs
                                self.assertIn(f"Median {obs.median():,.1f}", tick.get_text())
                        count = sum(map(len, observed.values()))
                        self.assertEqual(record["panel_fibers"], count)
                        markers = [c for c in ax.collections if isinstance(c, PathCollection)
                                   and c.get_zorder() >= 5 and c.get_facecolors().size]
                        triangles = [c for c in markers if np.array_equal(c.get_paths()[0].vertices, triangle_path.vertices)]
                        person_marker, = [c for c in markers if c not in triangles]
                        self.assertAlmostEqual(person_marker.get_offsets()[0, 0], 0.)
                        self.assertEqual(person_marker.get_offsets()[0, 1], pd.concat(observed.values()).median())
                        for symbol, (ident, obs) in zip(triangles, observed.items(), strict=True):
                            self.assertEqual(symbol.get_offsets()[0, 1], obs.median())
                            np.testing.assert_allclose(symbol.get_facecolors()[0, :3], palette[ident])
                        if style == "super_violin":
                            bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
                            for band, symbol, ident in zip(bands, triangles, observed, strict=True):
                                np.testing.assert_allclose(band.get_facecolor()[0, :3], palette[ident])
                                xy = ax.transData.transform(symbol.get_offsets()[0])
                                self.assertTrue(band.get_paths()[0].transformed(ax.transData).contains_point(xy))
                            boundaries = [line.get_xdata() for line in ax.lines if line.get_label() not in ids]
                            self.assertEqual(len(boundaries), len(bands) + 1)
                            np.testing.assert_allclose(boundaries[0], -boundaries[-1], atol=1e-14)
                        else:
                            swarm, = [c for c in ax.collections if c.get_zorder() < 5]
                            self.assertEqual(len(swarm.get_offsets()), count)
                            self.assertLessEqual(np.abs(swarm.get_offsets()[:, 0]).max(), .40)
                            for ident, obs in observed.items():
                                match = np.isclose(swarm.get_facecolors()[:, :3], palette[ident]).all(axis=1)
                                np.testing.assert_array_equal(np.sort(swarm.get_offsets()[match, 1]), np.sort(obs))
                        if row.status != "Estimated":
                            self.assertIn(row.status, [t.get_text() for t in ax.texts])

    def test_type_superplots_show_resolved_counts_and_annotations(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from hierarchical_bayes.cohort import Analysis, TYPE_COMPARISONS
        from hierarchical_bayes.figures import annotation, superplot

        fibers, coverage = validate_frames(self.fibers, self.sections, self.specimens)
        rows = [dict(contrast=key, change_pct=i, hdi_low_pct=-2, hdi_high_pct=4,
                     direction_probability_pct=75, supported=False) for i, key in enumerate(TYPE_COMPARISONS)]
        with TemporaryDirectory() as tmp:
            a = Analysis(self.cfg, fibers, coverage, Path(tmp), {"specimens": self.specimens},
                         {p: color for p, (_, color) in self.specimens.items()})
            for style in ("super_violin", "super_beeswarm"):
                manifest = superplot(a, "area_um2", "typed", style, rows, a.output / "figures", [], compare_types=True)
                self.assertEqual({r["contrast"]: r["panel_fibers"] for r in manifest},
                                 {"type_1_vs_type_2_patients": 4, "type_1_vs_type_2_controls": 8, "type_1_vs_type_2_all": 12})
                self.assertEqual({r["contrast"]: r["annotation"] for r in manifest},
                                 {r["contrast"]: annotation(r) for r in rows})
                self.assertTrue(all(r["fibers"] == 12 and (a.output / r["png"]).is_file() for r in manifest))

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

    def test_violin_medians_follow_the_drawn_bands(self):
        from types import SimpleNamespace
        import matplotlib.pyplot as plt
        from matplotlib.collections import PathCollection
        from matplotlib.transforms import Affine2D
        from hierarchical_bayes.figures import draw_violin

        # Two sections share one person. A narrow, single-section band belongs to the other.
        ids = ["first", "second", "single"]
        fibers = pd.DataFrame({"person": ["A", "A", "A", "A", "B", "B"],
                               "image_id": ["first", "first", "second", "second", "single", "single"],
                               "area": [40, 60, 110, 150, 100, 160]})
        heights = np.array([10, 100, 1000])
        density = np.array([[8, 3, 1], [1, 7, 9], [.2, .4, .6]])
        config = SimpleNamespace(superplot_colors={"A": "blue", "B": "orange"})
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        ax.set(xlim=(-.5, .5), ylim=(10, 1000), yscale="log")
        draw_violin(ax, fibers, "area", 0, ids, density, heights, config,
                    dict(zip(ids, ["navy", "skyblue", "orange"])))
        fig.canvas.draw()
        bands = [c.get_paths()[0].transformed(ax.transData) for c in ax.collections[:len(ids)]]
        symbols = [c for c in ax.collections if isinstance(c, PathCollection)]
        expected = [(85, [0, 1]), (50, [0]), (130, [1]), (130, [2]), (130, [2])]
        for artist, (median, stripe_ids) in zip(symbols, expected, strict=True):
            point = artist.get_offsets()[0]
            self.assertEqual(point[1], median)
            center = ax.transData.transform(point)
            self.assertTrue(any(bands[i].contains_point(center) for i in stripe_ids))
            glyph = artist.get_paths()[0].transformed(Affine2D(artist.get_transforms()[0]))
            outline = glyph.to_polygons()[0] + center
            self.assertTrue(np.any([bands[i].contains_points(outline) for i in stripe_ids], axis=0).all())
        np.testing.assert_allclose(symbols[-1].get_offsets(), symbols[-2].get_offsets())
        self.assertLess(symbols[-1].get_sizes()[0], symbols[-2].get_sizes()[0])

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
