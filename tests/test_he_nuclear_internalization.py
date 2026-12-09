import unittest

import numpy as np
import pandas as pd

from atpase.he_nuclear_internalization import analyze, radial_position, summary
from atpase.he_position_review import touched


class PositionGeometry(unittest.TestCase):
    def test_exact_center_threshold_and_axes(self):
        mask = np.ones((7,7),bool)
        center = (3,3)
        for nucleus in ((0,3),(6,3),(3,0),(3,6)):
            dist,radius,*_,ratio,status,reason = radial_position(mask,center,nucleus,(.25,.4),.75)
            self.assertAlmostEqual(dist/radius,.75)
            self.assertEqual((ratio,status,reason),(.75,"internalized",""))
        row = radial_position(mask,center,center,(.2,.3),.75)
        self.assertEqual((row[0],row[4],row[5]),(0,0,"internalized"))
        self.assertTrue(np.isnan(row[1]))

    def test_against_myoquant_ordinary_rays(self):
        # Reference output from MyoQuant HE_analysis.single_cell_analysis on
        # this ellipse, using its unmodified draw_line helpers and unit pitch.
        yy,xx = np.mgrid[:61,:71]
        mask = ((xx-35)**2/34**2+(yy-30)**2/29**2<=1)
        cases = [(38,35,.18578958),(54,41,.66285755),(62,38,.82327260),
                 (46,49,.71080313),(19,12,.77326460),(8,25,.81398151),
                 (25,13,.64605106),(56,21,.67168952),(25,51,.77617645),(58,45,.82492752)]
        for x,y,ref in cases:
            row = radial_position(mask,(35,30),(x,y),(1,1),.75)
            self.assertAlmostEqual(ref,row[4],places=7)
            self.assertEqual(row[5],"internalized" if ref<=.75 else "peripheral")

    def test_concavity_and_invalid_centroids(self):
        mask = np.ones((9,9),bool)
        mask[0:6,4] = False
        call = lambda c,n: radial_position(mask,c,n,(1,1),.75)
        self.assertEqual(call((2,4),(6,4))[-1],"ambiguous first boundary")
        self.assertEqual(call((4,4),(6,4))[-1],"fiber centroid outside mask")
        self.assertEqual(call((2,4),(4,4))[-1],"clipped nuclear centroid outside fiber")


class Overlaps(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((10,26),np.uint16)
        for x,l in ((1,9),(8,24),(18,106)):
            self.mask[1:8,x:x+7]=l
        self.table = pd.DataFrame([(9,49,4.5,4.5),(24,49,11.5,4.5),(106,49,21.5,4.5)],
                                  columns=["label","area_um2","centroid_x_level0_px","centroid_y_level0_px"])
        self.nuc = np.zeros_like(self.mask)
        self.nuc[4,6:10] = 452
        self.nuc[4,4] = 811
        self.nuc[8,20] = 7  # Outside despite being within the detector benchmark's exterior band.

    def measure(self, reasons):
        ex = pd.DataFrame(reasons,columns=["kind","label","reason"])
        return analyze(self.mask,self.nuc,self.table,ex,(1,1),.75)

    def test_preserve_sparse_shared_clipped_overlaps_and_zero(self):
        f,p = self.measure([])
        self.assertEqual(set(p.nucleus_label),{452,811})
        shared = p[p.nucleus_label==452]
        self.assertEqual(shared.fiber_label.tolist(),[9,24])
        self.assertEqual(shared.overlap_pixels.tolist(),[2,2])
        self.assertEqual(shared.nucleus_x_px.tolist(),[7.,9.])
        self.assertEqual(p[p.nucleus_label==811].iloc[0].ratio,0)
        self.assertEqual(f.iloc[-1].status,"negative")
        self.assertEqual(summary(f,p)["zero_retained_nuclei"],1)

    def test_touching_defects_and_overlapping_exclusion_reasons(self):
        defect = np.zeros_like(self.mask)
        defect[4,6] = 1
        self.assertEqual(touched(defect,self.mask),{9})
        self.assertEqual(touched(defect,self.nuc),{452})
        f,p = self.measure([("fiber",9,"defect overlap"),("fiber",9,"signed fiber review"),
                            ("nucleus",452,"defect overlap")])
        self.assertEqual(f.status.tolist(),["excluded","indeterminate","negative"])
        self.assertEqual(summary(f,p)["evaluable"],1)
        self.assertEqual(summary(f,p)["unresolved_overlaps"],1)
        f,p = self.measure([("nucleus",452,"defect overlap"),("nucleus",452,"spurious object")])
        self.assertEqual(f.status.tolist(),["positive","negative","negative"])

    def test_positive_takes_precedence_over_unresolved(self):
        f,p = self.measure([("nucleus",452,"defect overlap")])
        self.assertEqual(f.status.tolist(),["positive","indeterminate","negative"])
        self.assertEqual(summary(f,p)["positive"],1)
