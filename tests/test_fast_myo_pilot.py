from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from atpase.measurement import FIBER_COLUMNS
from experiments.pilot_fast_myo import apply_decisions, color_calls, recover_reviewed_outlines
from experiments.pilot_review import score_reference
from atpase.typing import CENTROIDS, verify_mask


class FastMyoPilotTests(unittest.TestCase):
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

    def test_recovered_outline_contact_and_review_geometry(self):
        old = np.zeros((80,100),np.uint32)
        old[20:40,20:40] = 1
        rgb = np.full((*old.shape,3),230,np.uint8)
        rgb[old>0] = (70,40,52)
        table = pd.DataFrame([['crop',1,120.,120.,400.,20.,40.,False]],columns=FIBER_COLUMNS)
        new = np.zeros_like(old)
        new[20:30,39:49] = 1
        candidates = pd.DataFrame([['crop',1,176.,100.,100.,10.,40.,False]],columns=FIBER_COLUMNS)
        excluded = (old>0).astype(np.uint8)*5
        excluded[new>0] = 0
        mask, ex, measured = recover_reviewed_outlines(rgb,old,table,new,excluded,candidates,(1.,1.),(4,4))
        verify_mask(mask,measured,2,(1.,1.))
        self.assertEqual(measured.area_um2.tolist(), [100.,390.])
        self.assertTrue((ex[mask>0]==0).all())
        decision = measured.iloc[[0]].assign(exclusion_code=11)
        retained, rejected, final = apply_decisions(mask,ex,measured,decision)
        self.assertEqual(final.automatic_label.tolist(),[2])
        self.assertTrue((rejected[mask==1]==11).all())
        verify_mask(retained,final,1,(1.,1.))
        with self.assertRaisesRegex(ValueError,'geometry'):
            apply_decisions(mask,ex,measured,decision.assign(area_um2=99.))

    def test_held_out_matching_with_splits_merges_missing_and_guard(self):
        mask = np.zeros((32,32),np.uint32)
        marks = [['type_1',[5,5],[6,5]], ['type_2',[8,5],[9,5]],
                 ['ambiguous',[6,12]], ['type_2',[8,12]], ['type_2',[10,12]],
                 ['type_1',[12,12],[13,12]], ['type_2',[2,10],[4,10]],
                 ['ineligible',[18,18]]]
        mask[5,5:7] = 1
        mask[5,8:10] = [2,3]
        mask[12,6:9] = 4
        mask[12,12] = 5
        mask[10,2:7] = 6
        mask[18,18] = 7
        table = pd.DataFrame([[1,5,5,'type_1'],[2,8,5,'type_2'],[3,9,5,'type_2'],
                              [4,7,12,'unresolved'],[5,12,12,'type_1'],[6,4,10,'type_2'],
                              [7,18,18,'type_1']],columns=['label',*CENTROIDS,'fiber_type'])
        ref = dict(scoring_box=[3,3,23,23],fields={'A':dict(origin=[0,0],marks=marks)})
        with TemporaryDirectory() as tmp:
            totals, detail = score_reference(ref,{'Pilot':(mask,table)},(1,1),Path(tmp))
            row = totals.iloc[0]
            self.assertEqual([row[k] for k in ('reference_fibers','single','split','merged_objects',
                                               'merged_profiles','missed','partial','extra')],[6,1,1,1,2,1,1,1])
            self.assertEqual(sum(detail.outcome=='correct'),1)


if __name__ == '__main__':
    unittest.main()
