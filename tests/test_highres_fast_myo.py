import unittest

import cv2
import numpy as np
import pandas as pd

from atpase.measurement import FIBER_COLUMNS
from atpase.segmentation import segment
from experiments.highres_fast_myo import check_geometry, guided_candidates, refine_unclaimed


class NativePilotTests(unittest.TestCase):
    def test_native_retrace_measures_new_pixels_and_respects_outer_layer(self):
        scales = (.25,.25)
        ratio = 4
        rgb = np.full((192,192,3),220,np.uint8)
        cv2.circle(rgb,(96,92),35,(110,48,85),-1)
        old = np.zeros((48,48),np.uint8)
        cv2.circle(old,(23,23),9,1,-1)
        previous = pd.DataFrame({'label':[1]})
        mask = np.zeros(rgb.shape[:2],np.uint32)
        ex = np.zeros_like(mask,dtype=np.uint8)
        candidates = pd.DataFrame(columns=FIBER_COLUMNS)
        table = refine_unclaimed(rgb,scales,ratio,old,previous,mask,ex,candidates)
        self.assertEqual(len(table),1)
        self.assertEqual(table.prior_label.tolist(),[1])
        self.assertFalse(np.array_equal(mask,old.repeat(ratio,0).repeat(ratio,1)))
        check_geometry(mask,ex,table,scales)
        ex[mask>0] = 12
        mask.fill(0)
        table = refine_unclaimed(rgb,scales,ratio,old,previous,mask,ex,candidates)
        self.assertTrue(table.empty)
        self.assertFalse(mask.any())

    def test_parallel_tiles_preserve_a_single_crossing_outline(self):
        image = np.full((220,224,3),228,np.uint8)
        cv2.ellipse(image,(114,110),(56,36),0,0,360,(140,60,106),-1)
        kwargs = dict(color_boundaries=True,reference_pitch=1.,fine_septa=True)
        whole = segment(image,(.5,.5),tile_size=512,**kwargs)
        tiled = segment(image,(.5,.5),tile_size=112,workers=2,**kwargs)
        self.assertGreater(tiled[0][110,100],0)
        self.assertEqual(tiled[0][110,100],tiled[0][110,120])
        for expected,actual in zip(whole,tiled):
            np.testing.assert_array_equal(expected,actual)

    def test_native_merge_across_two_prior_profiles_is_retraced_separately(self):
        scales = (.25,.25)
        old = np.zeros((48,64),np.uint8)
        cv2.circle(old,(20,24),8,1,-1)
        cv2.circle(old,(37,24),8,2,-1)
        rgb = np.full((192,256,3),220,np.uint8)
        for x in (80,148):
            cv2.circle(rgb,(x,96),33,(105,45,75),-1)
        native = (old.repeat(4,0).repeat(4,1)>0).astype(np.uint32)
        ex = np.zeros_like(native,dtype=np.uint8)
        auto = pd.DataFrame([['C1',1,114.,96.,float(native.sum()/16),16.,45.,False]],
                            columns=FIBER_COLUMNS)
        mask,ex,table = guided_candidates(rgb,scales,4,old,pd.DataFrame({'label':[1,2]}),
                                          native,auto,ex)
        self.assertEqual(len(table),2)
        self.assertEqual(table.prior_label.tolist(),[1,2])
        self.assertNotEqual(mask[96,80],mask[96,148])
        check_geometry(mask,ex,table,scales)


if __name__ == '__main__':
    unittest.main()
