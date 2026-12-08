import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from atpase.typing import (CENTROIDS, LocalFit, classify, color_calls, fit_neighborhood,
                          fragment_ids, resolve_fits)


class FastMyoTypingTests(unittest.TestCase):
    def test_gradient_and_opposite_calls_at_identical_intensity(self):
        y, x = np.indices((12, 61)).reshape(2, -1)
        light = (x+y) % 2 == 1
        intensity = 45.0 + x + 24*light
        xy = np.column_stack((x, y)) * 15
        with threadpool_limits(limits=1):
            output = classify(xy, intensity, np.ones(len(x)))
        np.testing.assert_array_equal(output.fiber_type, np.where(light, "type_1", "type_2"))
        target_light = (x == 12) & (y == 1)
        target_dark = (x == 36) & (y == 0)
        self.assertEqual(intensity[target_light].item(), intensity[target_dark].item())
        self.assertLess(output.loc[target_light, "local_threshold_blue_minus_red"].item(),
                        output.loc[target_dark, "local_threshold_blue_minus_red"].item())

    def test_unequal_proportions_and_probability_boundary(self):
        values = np.r_[np.linspace(20, 32, 12), np.linspace(58, 70, 52)]
        with threadpool_limits(limits=1):
            dark = fit_neighborhood(values, 26)
            light = fit_neighborhood(values, 64)
            boundary = fit_neighborhood(values, dark.threshold)
        self.assertTrue(dark.supported)
        self.assertLess(dark.p_light, .1)
        self.assertGreater(light.p_light, .9)
        self.assertAlmostEqual(boundary.p_light, .5)
        self.assertLess(dark.threshold, (26+64)/2)
        self.assertEqual(resolve_fits({64: boundary})[:2], ("unresolved", "borderline_intensity"))

    def test_sparse_fragments_radius_and_excluded_self(self):
        xy = np.column_stack([np.arange(76), np.zeros(76)])
        xy[-1, 0] = 900
        fragments = np.r_[np.ones(32), np.full(44, 2)]
        intensity = np.full(76, 80.)
        intensity[-2] = np.nan
        output = classify(xy, intensity, fragments)
        self.assertEqual(output.loc[0, "n_neighbors_64"], 31)
        self.assertEqual(output.loc[0, "unresolved_reason"], "sparse_neighbors")
        self.assertEqual(output.loc[32, "n_neighbors_64"], 41)
        self.assertEqual(output.loc[32, "unresolved_reason"], "weak_separation")
        self.assertEqual(output.iloc[-2].unresolved_reason, "missing_intensity")
        self.assertEqual(output.iloc[-1].n_neighbors_128, 0)

    def test_conflicting_scales_or_single_supported_scale(self):
        dark = LocalFit(64, 15, 3, 80., .07)
        light = LocalFit(128, 8, 2.2, 60., .72)
        weak = LocalFit(128, 5, 2.2, 60., .98)
        self.assertEqual(resolve_fits({64: dark, 128: light}), ("unresolved", "scale_disagreement", None))
        self.assertEqual(resolve_fits({64: dark, 128: weak}), ("type_2", "", 64))
        self.assertEqual(resolve_fits({64: weak, 128: dark}), ("type_2", "", 128))

    def test_fragments_separated_by_glass_on_anisotropic_grid(self):
        mask = np.zeros((120, 200), np.uint32)
        mask[35:45, 28:38] = 1
        mask[75:85, 68:78] = 2
        mask[35:45, 165:175] = 3
        rgb = np.full((*mask.shape, 3), 235, np.uint8)
        rgb[20:100, 20:90] = 110
        rgb[20:60, 150:190] = 80
        table = pd.DataFrame({"label": [3, 2, 1], "area_um2": [150.]*3})
        scales = (1, 1.5)
        ids = fragment_ids(mask, rgb, scales, table.label.to_numpy(), np.array([[170,40],[73,80],[33,40]]))
        self.assertTrue((ids > 0).all())
        self.assertEqual(ids[1], ids[2])
        self.assertNotEqual(ids[0], ids[1])

    def test_signed_interior_color_and_shuffled_label_order(self):
        mask = np.zeros((80,120), np.uint32)
        rgb = np.full((80,120,3), 225, np.uint8)
        mask[20:40,20:40] = 1
        mask[20:40,60:80] = 2
        rgb[mask > 0] = (120,60,55)
        rgb[22:38,22:38] = (90,60,64)
        rgb[22:38,62:78] = (83,60,90)
        table = pd.DataFrame([[2,70.,30.],[1,30.,30.]], columns=['label',*CENTROIDS])
        result = color_calls(rgb,mask,table,(1.,1.),(1,1))
        self.assertEqual(list(result.interior_blue_minus_red_median), [7,-26])
        self.assertTrue(result.unresolved_reason.eq('sparse_neighbors').all())
        self.assertIn('threshold_blue_minus_red_128',result)
        self.assertNotIn('local_threshold_green',result)

    def test_sparse_labels_and_label_absent_from_registered_grid(self):
        mask = np.zeros((24, 21), np.uint32)
        mask[4:12, 4:12] = 17
        mask[17, 15] = 81
        table = pd.DataFrame([[81, 15.5, 17.5], [17, 8, 8]], columns=["label", *CENTROIDS])
        rgb = np.full((6, 6, 3), (110, 75, 120), np.uint8)
        out = color_calls(rgb, mask[::4, ::4], table, (2, 3), (4, 4))
        self.assertEqual(out.label.tolist(), [81, 17])
        self.assertEqual(out.fiber_type.tolist(), ["unresolved", "unresolved"])
        self.assertEqual(out.unresolved_reason.tolist(), ["absent_on_sampled_grid", "sparse_neighbors"])
        self.assertEqual(out.interior_blue_minus_red_median.iloc[1], 10)
