import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from atpase.measurement import apply_decisions
from atpase.color_review import GEOMETRY
from atpase.native import Settings, match_regions, populate, write_json
from native_myo_cohort import projected_calls
from atpase.native_review import NATIVE_REVIEW_CODES
from experiments.native_review import score_outlines
from experiments.search_native_fast_myo import NAMES, active_seconds, design


class NativeSearchTests(unittest.TestCase):
    def test_initial_design_covers_every_cross_parameter_pair(self):
        plan,_=design()
        self.assertEqual(len(plan),77)
        self.assertEqual(len(set(plan)),77)
        for i,k in enumerate(NAMES):
            for j in range(i):
                self.assertEqual(len({(getattr(s,k),getattr(s,NAMES[j])) for s in plan[13:]}),9)
        self.assertTrue(all(sum(getattr(s,k)!=getattr(Settings(),k) for k in NAMES)==1 for s in plan[1:13]))

    def test_elapsed_overlap_counts_parallel_trials_once_and_excludes_idle_gaps(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            (path/'baseline').mkdir()
            write_json(path/'start.json',{'started_epoch':1000})
            write_json(path/'baseline'/'benchmark.json',{'seconds':40})
            board=pd.DataFrame({'finished_epoch':[1060,1070,1120], 'elapsed_seconds':[30,20,20]})
            self.assertEqual(active_seconds(path,board),90)

    def test_extended_settings_replay_and_share_only_unchanged_stages(self):
        normal=Settings()
        guided=Settings(prior_coverage=.35)
        hue=Settings(hue_threshold=3.5)
        recovery=Settings(recovery_solidity=.90,recovery_contrast=45.)
        agreement=Settings(recovery_solidity=.85,recovery_contrast=35.,recovery_agreement=.97)
        for settings in (normal,guided,hue,recovery,agreement,Settings(green_offset=-8,prior_coverage=.4)):
            self.assertEqual(Settings(*map(float,settings.key().split('_'))),settings)
        upstream=('seed_prominence','septum_threshold','merge_support')
        self.assertEqual(guided.key(upstream),normal.key(upstream))
        self.assertEqual(recovery.key(upstream),normal.key(upstream))
        self.assertNotEqual(guided.key(),normal.key())
        self.assertNotEqual(hue.key(upstream),normal.key(upstream))
        self.assertEqual(normal.key(),'4.5_29_0.66_0.74_0.65_18')

    def test_published_cache_survives_an_interrupted_build(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'cached'
            with self.assertRaises(RuntimeError):
                with populate(path) as stage:
                    (stage/'out').write_text('partial')
                    raise RuntimeError()
            self.assertFalse(path.exists())
            with populate(path) as stage:(stage/'out').write_text('complete')
            with populate(path) as stage:self.assertIsNone(stage)
            self.assertEqual((path/'out').read_text(),'complete')

    def test_overlap_transfer_uses_full_prior_and_current_areas(self):
        mask=np.zeros((20,20),np.uint32)
        mask[4:12,4:12]=1
        table=pd.DataFrame([[1,0.,0.,64.,8.]],columns=['label',*GEOMETRY])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write_json(root/'regions.json',[dict(number=0,x=2,y=2,ratio=2,code=11,source='prior')])
            np.savez_compressed(root/'0.npz',pixels=np.ones((4,4),bool))
            self.assertEqual(match_regions(mask,table,root,{'prior'}).iloc[0].iou,1)
            mask[12:16,4:12]=1
            self.assertAlmostEqual(match_regions(mask,table,root,{'prior'}).iloc[0].iou,2/3)
            self.assertTrue(match_regions(mask,table,root,{'other'}).empty)

    def test_reviewed_outer_layer_retains_its_native_exclusion_code(self):
        mask=np.array([[1,1,0,2]],np.uint32)
        ex=np.zeros_like(mask,dtype=np.uint8)
        table=pd.DataFrame([[1,1.,.5,2.,1.],[2,3.5,.5,1.,1.]],columns=['label',*GEOMETRY])
        decision=table.iloc[:1].assign(exclusion_code=12)
        accepted,excluded,rows=apply_decisions(mask,ex,table,decision,allowed_codes=NATIVE_REVIEW_CODES)
        np.testing.assert_array_equal(accepted,[[0,0,0,1]])
        np.testing.assert_array_equal(excluded,[[12,12,0,0]])
        self.assertEqual(list(rows.automatic_label),[2])

    def test_unsampled_native_object_remains_in_typing_with_same_label(self):
        rgb=np.full((20,20,3),120,np.uint8)
        mask=np.zeros((20,20),np.uint32)
        mask[5:13,5:13]=1
        table=pd.DataFrame(dict(label=[1,2],centroid_x_level0_px=[34.,62.],centroid_y_level0_px=[34.,62.]))
        typed=projected_calls(rgb,mask,table,[.92,.92],[4,4])
        self.assertEqual(list(typed.label),[1,2])
        self.assertEqual(typed.unresolved_reason.iloc[1],'missing_intensity')

    def test_boundary_overlap_penalizes_a_merge_and_an_absent_object(self):
        mask=np.zeros((15,18),np.uint32)
        mask[2:6,2:10]=1
        refs=[dict(field='A',mark=1,xy_native=[[2,2],[5,2],[5,5],[2,5]]),
              dict(field='A',mark=2,xy_native=[[12,7],[14,7],[14,9],[12,9]])]
        np.testing.assert_array_equal(score_outlines(mask,refs).iou,[.5,0.])

