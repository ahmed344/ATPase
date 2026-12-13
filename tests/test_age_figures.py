import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from matplotlib import pyplot as plt
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.markers import MarkerStyle
import numpy as np
import pandas as pd

from atpase.config import load_config
from hierarchical_bayes.age_figures import age_figure


class AgeFigureTests(unittest.TestCase):
    colors = {"C3": ["purple", "olive"], "P3": ["green", "pink"], "C2": ["blue", "orange", "gray"],
              "P1": ["red"], "P2": ["brown", "cyan"]}
    shapes = ["^", "s", "D"]

    def setUp(self):
        study = load_config().values
        self.analysis = SimpleNamespace(superplot_colors=study["superplot_colors"], config={"sampling": {"seed": 12}},
                                        effective={"specimens": self.colors})
        self.panels = study["age_comparisons"]
        self.tissue_colors = study["age_tissue_colors"]
        sections, fibers = [], []
        for person, colors in self.colors.items():
            for number in range(1, len(colors) + 1):
                ident = f"{person}__{100 - number}_{number * 10}"
                # Distinct fiber values identify each swarm. Equal medians force the symbols to share a height.
                values = .5 + np.linspace(-.4, .4, 21) / number
                typed = person != "C3" or number != 1
                sections.append(dict(person=person, image_id=ident, radial_n=len(values), type_2=len(values)*typed,
                                     centralization_n=len(values), centralization_positive=number))
                for v in values:
                    fibers.append(dict(person=person, image_id=ident, radial=v, area_um2=100*v, typed=typed))
        self.coverage = pd.DataFrame(sections[::-1])
        self.fibers = pd.DataFrame(fibers)

    def render(self, metric, style, *, typed=False):
        frame = self.fibers.loc[self.fibers.typed] if typed else self.fibers
        unit = {"area_um2": "%", "radial": "ratio", "centralization": "pp"}[metric]
        contrasts = pd.DataFrame([dict(patient=p, control=panel["control"], unit=unit,
                                       estimate=1, low=-1, high=2, pd_pct=80)
                                  for panel in self.panels.values() for p in panel["patients"]])
        with patch("hierarchical_bayes.age_figures.save_figure", return_value=Path("test.png")) as save:
            age_figure(self.analysis, self.panels, dict.fromkeys(self.colors, "test age"), frame, self.coverage,
                       metric, "type_2" if typed else "all", style, contrasts.set_index(["patient", "control"]),
                       {"centralization": .25}, Path("."), tissue_colors=self.tissue_colors)
        fig = save.call_args.args[0]
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        return fig

    def check_shape(self, path, shape):
        marker = MarkerStyle(shape)
        expected = marker.get_path().transformed(marker.get_transform())
        np.testing.assert_array_equal(path.vertices, expected.vertices)
        np.testing.assert_array_equal(path.codes, expected.codes)

    def biopsy_artists(self, fig):
        for ax, roster in zip(fig.axes, self.panels.values(), strict=True):
            for x, person in enumerate([roster["control"], *roster["patients"]]):
                points = [c for c in ax.collections if isinstance(c, PathCollection)
                          and abs(c.get_offsets()[0, 0] - x) < .5]
                legend = [c for c in points if c.get_offset_transform() is ax.get_xaxis_transform()]
                for i, (entry, color) in enumerate(zip(legend, self.colors[person], strict=True)):
                    label, = [t for t in ax.texts if abs(t.get_position()[0] - x) < .5
                              and t.get_position()[1] == entry.get_offsets()[0, 1]]
                    self.assertEqual(label.get_text(), f"Tissue-{i + 1}")
                    self.check_shape(entry.get_paths()[0], self.shapes[i])
                    np.testing.assert_allclose(entry.get_facecolors()[0, :3], to_rgb("tab:" + color))
                yield ax, person, x, legend, [c for c in points if c not in legend]

    def test_bar_values_and_symbols_match_legends(self):
        for _, _, _, legend, dots in self.biopsy_artists(self.render("centralization", "bars")):
            for i, (entry, dot) in enumerate(zip(legend, dots, strict=True)):
                self.assertAlmostEqual(dot.get_offsets()[0, 1], 100 * (i + 1) / 21)
                self.assert_symbol_matches(dot, entry)
                np.testing.assert_array_equal(dot.get_edgecolors(), entry.get_edgecolors())
                np.testing.assert_array_equal(dot.get_linewidths(), entry.get_linewidths())

    def assert_symbol_matches(self, dot, entry):
        np.testing.assert_array_equal(dot.get_paths()[0].vertices, entry.get_paths()[0].vertices)
        np.testing.assert_array_equal(dot.get_facecolors(), entry.get_facecolors())

    def test_bands_fibers_and_medians_match_legends(self):
        for style in ("super_violin", "beeswarm"):
            for ax, person, x, legend, points in self.biopsy_artists(self.render("radial", style)):
                if style == "super_violin":
                    bands = [c for c in ax.collections if isinstance(c, PolyCollection)
                             and abs(c.get_paths()[0].vertices[:, 0].mean() - x) < .5]
                    for band, entry in zip(bands, legend, strict=True):
                        np.testing.assert_array_equal(band.get_facecolors(), entry.get_facecolors())
                else:
                    swarm, = [c for c in points if len(c.get_offsets()) > 1]
                    rgb = swarm.get_facecolors()[:, :3]
                    self.assertEqual(len(rgb), 21 * len(legend))
                    for number, entry in enumerate(legend, 1):
                        indices = np.flatnonzero((rgb == entry.get_facecolors()[0, :3]).all(axis=1))
                        np.testing.assert_allclose(np.sort(swarm.get_offsets()[indices, 1]),
                                                   .5 + np.linspace(-.4, .4, 21) / number)
                        for i in indices:
                            np.testing.assert_array_equal(swarm.get_paths()[i].vertices, entry.get_paths()[0].vertices)

                medians = [c for c in points if len(c.get_offsets()) == 1 and len(c.get_facecolors())]
                circle, = [c for c in medians if np.allclose(c.get_facecolors()[0, :3],
                                                             to_rgb(self.analysis.superplot_colors[person]))]
                self.check_shape(circle.get_paths()[0], "o")
                self.assertAlmostEqual(circle.get_offsets()[0, 1], .5)
                for symbol, entry in zip([c for c in medians if c != circle], legend, strict=True):
                    self.assert_symbol_matches(symbol, entry)
                    self.assertAlmostEqual(symbol.get_offsets()[0, 1], .5)
                    self.assertGreater(symbol.get_linewidths()[0], 0)
                    if style == "beeswarm":
                        self.assertGreater(symbol.get_sizes()[0], swarm.get_sizes()[0])
                    if person == "P1":
                        np.testing.assert_allclose(symbol.get_offsets(), circle.get_offsets())
                        self.assertLess(symbol.get_sizes()[0], circle.get_sizes()[0])
                        self.assertGreater(symbol.get_zorder(), circle.get_zorder())
                    else:
                        centers = ax.transData.transform([circle.get_offsets()[0], symbol.get_offsets()[0]])
                        separation_pt = np.linalg.norm(centers[0] - centers[1]) * 72 / ax.figure.dpi
                        self.assertGreater(separation_pt, (np.sqrt(circle.get_sizes()[0]) +
                                                           np.sqrt(symbol.get_sizes()[0])) / 2)

    def test_filtered_single_remaining_tissue_keeps_its_number(self):
        for style in ("super_violin", "beeswarm"):
            fig = self.render("area_um2", style, typed=True)
            _, person, _, legend, points = next(self.biopsy_artists(fig))
            self.assertEqual(person, "C3")
            symbol, = [c for c in points if c.get_zorder() >= 5 and len(c.get_facecolors())
                       and np.array_equal(c.get_facecolors(), legend[1].get_facecolors())]
            self.assert_symbol_matches(symbol, legend[1])
