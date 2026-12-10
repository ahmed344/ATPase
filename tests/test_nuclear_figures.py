import unittest
from types import SimpleNamespace

from matplotlib.collections import PolyCollection
from matplotlib.offsetbox import AnnotationBbox
import numpy as np
import pandas as pd
from scipy.special import expit
import xarray as xr

from atpase.config import load_config
from atpase.tissues import tissue_names
from hierarchical_bayes.central_prevalence import CENTRAL
from hierarchical_bayes.cohort import read_analysis
from hierarchical_bayes.figures import plt, section_palette
from hierarchical_bayes.nuclear_figures import observed_figures, prevalence_figure
from hierarchical_bayes.nuclear_fitting import active_designs, checkpoint_directory, latest
from hierarchical_bayes.nuclear_inputs import read_nuclear


def annotation_text(test, parent):
    artist, = [a for a in parent.artists if isinstance(a, AnnotationBbox)]
    parts = [area.get_children()[0] for area in artist.offsetbox.get_children()]
    test.assertEqual(parts[1].get_color(), "#17365D")
    test.assertTrue(all(text.get_fontsize() >= 12 for text in parts))
    fig = artist.get_figure()
    fig.canvas.draw()
    box = artist.get_window_extent(fig.canvas.get_renderer())
    test.assertTrue(fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max))
    return " ".join(text.get_text() for text in parts)


class PrevalenceFigureTests(unittest.TestCase):
    def test_pooled_counts_and_directional_annotations(self):
        sections = pd.DataFrame(dict(participant=["C2", "C2", "C2", "P1"], group=["Control"]*3 + ["Patient"],
                                     section=["C2__2_1", "C2__4_2", "C2__1_3", "P1__2_1"],
                                     positive=[1, 0, 3, 5], n=[2, 1, 7, 10]))
        colors = {"C2": "green", "P1": "orange"}
        palette = dict.fromkeys(sections.section, "gray")
        cuts = (.75, .70, .80)
        models = [SimpleNamespace(cutoff=c, name=str(c)) for c in cuts]
        counts = pd.concat([sections.assign(cutoff=c) for c in cuts])
        contrasts = pd.DataFrame(dict(median=[1.2, -2.3, .5], low=[.1, -3, 0], high=[2, -1, 2],
                                      probability=[.99, .01, .975]), index=[d.name for d in models])
        for model, star, probability in zip(models, (True, True, False), ("99.0%", "99.0%", "97.5%")):
            fig = prevalence_figure(counts, model, contrasts, colors, palette)
            self.addCleanup(plt.close, fig)
            ax, = fig.axes
            np.testing.assert_allclose([bar.get_width() for bar in ax.patches], [40, 50])
            dots = np.vstack([c.get_offsets() for c in ax.collections])
            np.testing.assert_allclose(dots[:, 0], [50, 0, 300 / 7, 50])
            self.assertEqual(len(set(dots[:3, 1])), 3)
            self.assertEqual(dots[3, 1], ax.get_yticks()[1])
            note = annotation_text(self, fig)
            self.assertEqual("*" in note, star)
            self.assertIn(f"pd {probability}", note)


class PublishedNuclearFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        study = load_config()
        if not (study.path("he_nuclear_internalization") / "verification.json").is_file():
            raise unittest.SkipTest("Verified H&E study is not mounted")
        cls.analysis = read_analysis(study=study)
        cls.root = root = cls.analysis.output / "he_nuclear"
        if not (root / "contrasts.csv").is_file():
            raise unittest.SkipTest("Published H&E draws and contrasts are required")
        cls.data = read_nuclear(cls.analysis, study)
        cls.contrasts = pd.read_csv(root / "contrasts.csv").set_index("model")
        cls.people = list(cls.analysis.superplot_colors)
        cls.palette = section_palette(cls.analysis, cls.data.sections.rename(
            columns={"section": "image_id", "participant": "person"}))
        cls.models = active_designs(cls.data, cls.analysis.config["nuclear"]["central_cutoff"])
        cls.figures = dict(observed_figures(cls.analysis, cls.models, pd.read_csv(root / "section_counts.csv"),
                                            pd.read_csv(root / "cutoff_counts.csv"), cls.contrasts.reset_index(),
                                            "Predictive check"))
        for fig in cls.figures.values():
            cls.addClassCleanup(plt.close, fig)

    def check_bars(self, ax, rows, numerator, denominator):
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], self.people)
        labels = [t.get_text() for t in ax.texts]
        dots = iter(ax.collections)
        for p, y, bar in zip(self.people, ax.get_yticks(), ax.patches, strict=True):
            names = tissue_names(rows.section)
            local = rows.loc[rows.participant.eq(p)].sort_values("section", key=lambda s: s.map(names))
            positive, total = local[[numerator, denominator]].sum()
            self.assertAlmostEqual(bar.get_width(), 100 * positive / total)
            self.assertIn(f"{positive:,} / {total:,}", labels)
            for _, s in local.iterrows():
                dot = next(dots)
                xy, = dot.get_offsets()
                self.assertAlmostEqual(xy[0], 100 * s[numerator] / s[denominator])
                self.assertLessEqual(abs(xy[1] - y), .21)
                np.testing.assert_allclose(dot.get_facecolors()[0, :3], self.palette[s.section])
        self.assertIsNone(next(dots, None))

    def test_central_section_dots_counts_and_intervals(self):
        fibers = self.data.fibers
        positive = fibers.reason.eq("") & fibers.minimum.lt(.25)
        evaluable = positive | (fibers.reason.eq("") & fibers.unresolved.eq(0))
        excluded = fibers.reason.ne("")
        counts = fibers[["participant", "section"]].assign(
            positive=positive, evaluable=evaluable, indeterminate=~(evaluable | excluded), qc_excluded=excluded)
        cols = ["positive", "evaluable", "indeterminate", "qc_excluded"]
        for keys, file in [(["section", "participant"], "central_section_counts"), (["participant"], "central_participant_counts")]:
            expected = counts.groupby(keys)[cols].sum()
            saved = pd.read_csv(self.root / (file + ".csv")).set_index(keys).sort_index()
            pd.testing.assert_frame_equal(saved[cols], expected)
            np.testing.assert_allclose(saved.observed_pct, 100 * expected.positive / expected.evaluable)

        rows = counts.groupby(["participant", "section"], as_index=False)[cols].sum()
        self.assertEqual(len(rows), 12)
        ax, = self.figures["central_prevalence_bars"].axes
        self.check_bars(ax, rows, "positive", "evaluable")
        r = self.contrasts.loc[CENTRAL]
        note = annotation_text(self, ax.figure)
        self.assertIn(f"Δ {r['median']:+.1f} pp", note)
        self.assertEqual("*" in note, r.low > 0 or r.high < 0)
        self.assertIn(f"[{r.low:+.1f}, {r.high:+.1f}]", note)
        self.assertIn(f"pd {max(r.probability, 1-r.probability):.1%}", note)

    def check_hdi(self, row, draws):
        ordered = np.sort(draws.values.ravel())
        span = int(.95 * len(ordered))
        start = np.argmin(ordered[span:] - ordered[:-span])
        self.assertEqual(row.interval, "95% HDI")
        np.testing.assert_allclose([row.low, row["median"], row.high],
                                   [ordered[start], np.median(ordered), ordered[start + span]],
                                   rtol=1e-12, atol=1e-12)

    def test_all_estimates_from_saved_section_draws(self):
        participants = pd.read_csv(self.root / "participant_estimates.csv").set_index(["model", "participant"])
        self.assertCountEqual(self.contrasts.index, [d.name for d in self.models])
        self.assertCountEqual(participants.index, [(d.name, p) for d in self.models for p in self.people])
        for d in self.models:
            checkpoint = checkpoint_directory(self.analysis, self.data, create=False, central=d.name == CENTRAL)
            path = checkpoint / latest(checkpoint, d)["trace"]
            with self.subTest(model=d.name), xr.open_dataset(path, group="posterior") as posterior:
                sections = expit(posterior.section_logit) * (1 if d.radial else 100)
                people = {p: sections.sel(section=s.section.tolist()).mean("section")
                          for p, s in self.data.sections.groupby("participant")}
                for p, values in people.items():
                    self.check_hdi(participants.loc[(d.name, p)], values)
                groups = {g: sum(people[p] for p in s.participant.unique()) / s.participant.nunique()
                          for g, s in self.data.sections.groupby("group")}
                difference = groups["Patient"] - groups["Control"]
                row = self.contrasts.loc[d.name]
                self.check_hdi(row, difference)
                direction = difference < 0 if d.radial else difference > 0
                self.assertAlmostEqual(row.probability, float(direction.mean()))
                if d.name == CENTRAL:
                    exported = pd.read_csv(self.root / "central_contrast_draws.csv").set_index(["chain", "draw"])
                    pd.testing.assert_series_equal(exported.patient_minus_control_pp, difference.to_series(),
                                                   check_names=False)

    def test_each_cutoff_and_overlap_bar_against_verified_counts(self):
        fibers = self.data.fibers
        axes = self.figures["prevalence_bars"].axes
        for ax, cutoff in zip(axes, (.75,), strict=True):
            positive = fibers.reason.eq("") & fibers.minimum.lt(cutoff)
            evaluable = positive | (fibers.reason.eq("") & fibers.unresolved.eq(0))
            counts = fibers.assign(positive=positive, n=evaluable).groupby(["participant", "section"]).sum(
                numeric_only=True).reset_index()
            self.check_bars(ax, counts, "positive", "n")
            r = self.contrasts.loc[f"prevalence_{cutoff:g}"]
            notes = [t.get_text() for t in ax.figure.texts]
            annotation = annotation_text(self, ax.figure)
            self.assertIn(f"Δ {r['median']:+.1f} pp", annotation)
            self.assertEqual("*" in annotation, r.low > 0 or r.high < 0)
            self.assertIn(f"[{r.low:+.1f}, {r.high:+.1f}]", annotation)
            self.assertIn(f"pd {max(r.probability, 1-r.probability):.1%}", annotation)
            self.assertTrue(any(f"< {cutoff:.2f}" in s for s in notes))
        ax, = self.figures["overlap_bars"].axes
        self.check_bars(ax, self.data.sections, "internalized", "classified_overlaps")
        self.assertFalse(any("Patient − control" in t.get_text() for t in ax.texts))

    def test_radial_distributions_and_medians_against_verified_fibers(self):
        f = self.data.fibers.loc[self.data.fibers.radial_eligible]
        self.assertEqual(len(f), 53_203)
        self.assertEqual(f.groupby("participant").section.nunique().to_dict(),
                         {"C2": 3, "C3": 2, "P1": 1, "P2": 2, "P3": 2, "P10": 2})
        medians = sorted([*f.groupby("participant").minimum.median(), *f.groupby("section").minimum.median()])
        for style in ("super_violin", "beeswarm"):
            fig = self.figures["radial_" + style]
            ax = fig.axes[0]
            self.assertEqual(ax.get_yscale(), "linear")
            self.assertEqual(ax.get_ylim(), (0, 1))
            notes = [t.get_text() for t in fig.texts]
            self.assertTrue(any("53,203 fibers" in s for s in notes))
            self.assertIn("Δ -0.068 [-0.073, -0.063] pd 100.0%", annotation_text(self, fig))
            self.assertFalse(any("adjusted" in s.lower() for s in notes))
            symbols = [c.get_offsets()[0, 1] for c in ax.collections if c.get_zorder() >= 5 and len(c.get_facecolors())]
            np.testing.assert_array_equal(sorted(symbols), medians)
            if style == "super_violin":
                bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
                self.assertEqual(len(bands), len(self.palette))
                for ident, band in zip(self.palette, bands, strict=True):
                    np.testing.assert_allclose(band.get_facecolor()[0, :3], self.palette[ident])
            else:
                swarms = [c for c in ax.collections if c.get_zorder() < 5]
                for group, swarm in zip(("Control", "Patient"), swarms, strict=True):
                    sections = self.data.sections.loc[self.data.sections.group.eq(group), "section"]
                    self.assertEqual(len(swarm.get_offsets()), f.section.isin(sections).sum())
                    for ident in sections:
                        colored = np.isclose(swarm.get_facecolors()[:, :3], self.palette[ident]).all(axis=1)
                        np.testing.assert_array_equal(np.sort(swarm.get_offsets()[colored, 1]),
                                                      np.sort(f.loc[f.section.eq(ident), "minimum"]))
