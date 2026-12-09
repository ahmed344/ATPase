from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from atpase.storage import digest, write_json
from experiments.he_nuclei.benchmark import with_eligibility
from experiments.he_nuclei.scoring import assign_fibers, score
from experiments.stardist_optimization.adjudication import ARMS, arm_points, centered_probe, reconcile
from experiments.stardist_optimization.defects import candidates, center_values, native_grid
from experiments.stardist_optimization.detection import grid, rank, refine
from experiments.stardist_optimization.evaluation import category, extra_sightings, results
from experiments.stardist_optimization.fields import overlaps, readable, scoring_pixels


class ReadableStarDistTests(unittest.TestCase):
    def test_clean_glass_uniform_tissue_and_isolated_nuclei(self):
        for intensity in (255,170):
            rgb = np.full((90,100,3),intensity,np.uint8)
            tissue,labels,boxes,_ = candidates(rgb,[1,1])
            self.assertEqual(tissue.any(),intensity==170)
            self.assertFalse(labels.any())
            self.assertEqual(len(boxes),0)
        rgb[30:34,40:44] = 15
        self.assertFalse(candidates(rgb,[1,1])[1].any())

    def test_contiguous_optically_obscured_patch_is_proposed(self):
        rgb = np.full((100,90,3),175,np.uint8)
        rgb[20:53,20:64] = [18,9,25]
        tissue,labels,boxes,stats = candidates(rgb,[1,1])
        self.assertTrue(tissue.all())
        self.assertEqual(len(boxes),1)
        self.assertEqual(labels[40,43],1)
        self.assertEqual(labels[10,12],0)
        self.assertGreater(stats[-1],stats[2])

    def test_same_half_open_pixel_boundary_for_marks_and_predictions(self):
        coarse = np.array([[0,1],[0,0]],dtype=np.uint8)
        mask = native_grid(coarse,(3,5),(3,2)).astype(bool)
        xy = [[12.999,20],[13,20],[14.5,21.99],[14.5,22]]
        np.testing.assert_array_equal(center_values(mask,xy,(10,20)),[False,True,True,False])
        case = dict(defect=mask,bounds=(10,20,5,3))
        frame = pd.DataFrame(xy,columns=["x","y"])
        for pts in (frame,frame.assign(status="D")):
            np.testing.assert_array_equal(readable(pts,case)[["x","y"]],[xy[0],xy[3]])
        with self.assertRaises(ValueError):
            center_values(mask,[[5.0,2]])

    def test_guard_separation_and_native_scoring_area(self):
        self.assertTrue(overlaps((1,1,6,6),(6,2,4,8)))
        self.assertFalse(overlaps((1,1,6,6),(7,2,4,8)))
        fibers = np.zeros((9,12),np.uint16)
        fibers[2:4,3:5]=77
        fibers[2:5,8:10]=25
        widths={77:3.5}
        pitch=[.8,1.3]
        yy,xx=np.indices(fibers.shape)
        assigned=assign_fibers(np.column_stack((xx.ravel()+.5,yy.ravel()+.5)),fibers,widths,pitch,2)
        np.testing.assert_array_equal(scoring_pixels(fibers,widths,pitch,2).ravel(),assigned.region!="outside")

    def test_blind_target_stays_centered_at_section_edge(self):
        source = np.zeros((5,7,3),np.uint8)
        source[4,0] = [41,20,60]
        def read(_,box):
            x,y,w,h = box
            return source[y:y+h,x:x+w]
        with patch("experiments.stardist_optimization.adjudication.window",side_effect=read):
            origin,probe = centered_probe(None,source.shape[:2],[.4,4.6],np.array([3,5]))
        np.testing.assert_array_equal(origin,[-1,2])
        self.assertEqual(probe.shape,(5,3,3))
        np.testing.assert_array_equal(probe[2,1],source[4,0])
        self.assertTrue(np.all(probe[:,0]==127))

    def test_grid_size_current_settings_and_tie_breaks(self):
        with patch("experiments.stardist_optimization.detection.reference",return_value={
                "selected":{"params":{"pitch":.22,"probability":.45,"nms":.35}}}):
            coarse=grid()
        self.assertEqual(len(coarse),225)
        self.assertTrue(all(p not in coarse for p in refine(coarse[64])))
        rows=[dict(mean_f1=f,fp=fp,runtime_seconds=t) for f,fp,t in ((.8,2,5),(.8,2,4),(.8,3,1),(.7,1,1))]
        self.assertIs(min(rows,key=rank),rows[1])

    def test_repeat_probes_duplicate_detection_and_ambiguous_decision(self):
        mask=np.ones((40,40),np.uint8)
        case=dict(mask=mask,mask_origin=(0,0),widths={1:5},pitch=[1,1],field={"id":"sample"},
                  ref=pd.DataFrame({"x":[10.],"y":[10.],"status":["D"]}))
        def item(key,xy):
            return key,dict(xy=xy,origin=[0,0],reasons=[])
        items=[item("matched",(10.,10.)),item("duplicate",(11.,10.)),item("ambiguous",(22.,21.))]
        calls={"matched":dict(call="nucleus",center=[10.2,10.]),"duplicate":dict(call="nucleus",center=[10.,10.]),
               "ambiguous":dict(call="unresolved")}
        ref,audit=reconcile(case,items,calls)
        self.assertCountEqual(ref.status.tolist(),["D","U"])
        old=np.array([[10.,10.]])
        self.assertEqual(category(audit[1],"FP",old,old,[1,1],3),"duplicate detection")
        self.assertEqual(category(audit[2],"FN",old,old,[1,1],3),"unresolved")
        row=dict(audit[1],x=25.,read_x=25.)
        self.assertEqual(category(row,"FP",old,old,[1,1],3),"overlooked reference nucleus")
        self.assertEqual(category(dict(row,call="absent"),"FP",old,old,[1,1],3),"spurious object")
        for kind in ("FP","FN"):
            self.assertEqual(category(dict(row,x=10.),kind,old,old,[1,1],3),"localization error")

    def test_multiple_extra_predictions_at_one_new_reference(self):
        centers = [[15., 20.], [22., 21.]]
        reads = [dict(id="a",x=14.,y=20.,read_x=15.,read_y=20.),
                 dict(id="b",x=16.5,y=20.,read_x=15.4,read_y=20.),
                 dict(id="c",x=21.5,y=21.,read_x=22.,read_y=21.)]
        self.assertEqual(extra_sightings(reads,centers,[1,1]),{"b"})
        self.assertEqual(category(dict(reads[1],call="nucleus"),"FP",[],[],[1,1],3,repeat_fp=True),
                         "duplicate detection")

    def test_three_arm_replay_shares_adjudication_and_area(self):
        case = dict(mask=np.ones((18,25),np.uint8),mask_origin=(0,0),widths={1:5},pitch=[1,1],
                    field={"id":"field"},ident="section",person="P",bounds=(0,0,25,18),core=(0,0,25,18),
                    defect=np.zeros((18,25),bool),area_mm2=.00045,readable_mm2=.000396)
        case["defect"][:,:3] = True
        ref = [(1.5,4.5),(7.5,4.5),(11.5,13.5),(14.5,15.5)]
        def table(points):
            return with_eligibility(pd.DataFrame(points,columns=["x","y"]),case)
        case["ref"] = table(ref).assign(status=["D","D","D","U"])
        extra = (20.5,6.5)
        pred = {"current":table([ref[0],ref[1],ref[3],extra]),"optimized":table([ref[1],ref[2],extra])}
        reasons = defaultdict(list)
        for arm in ARMS:
            marks,det = arm_points(case,pred,arm)
            for tol in (2,3,4):
                for e in score(marks,det,[1,1],tol,case["core"]):
                    if e["outcome"] in ("FP","FN"):
                        reasons[e["x"],e["y"]].append([arm,tol,e["outcome"]])
        items,calls = {},{}
        for i,(xy,why) in enumerate(reasons.items()):
            items[str(i)] = dict(field="field",xy=xy,origin=[0,0],reasons=why)
            calls[str(i)] = dict(call="nucleus",center=list(xy))
        with TemporaryDirectory() as temp:
            base = Path(temp)
            manifest = base/"rereads/manifest.json"
            decisions = base/"adjudication/decisions.json"
            write_json(manifest,dict(binding="frozen",items=items))
            write_json(decisions,calls)
            write_json(base/"adjudication/lock.json",dict(manifest=digest(manifest),decisions=digest(decisions)))
            with patch("experiments.stardist_optimization.evaluation.root",return_value=base), \
                    patch("experiments.stardist_optimization.evaluation.review_binding",return_value="frozen"), \
                    patch("experiments.stardist_optimization.evaluation.evaluation_cases",return_value=[("fresh",case,pred)]):
                output = results({},[],[])
        totals = output["summary"].query("tolerance_um == 3").set_index("arm")
        self.assertEqual(totals.at["current_original","tp"],3)
        self.assertEqual(totals.at["current_readable","tp"],2)
        self.assertEqual(totals.at["optimized_readable","f1"],1)
        self.assertEqual(totals.at["optimized_readable","excluded_ref"],1)
        self.assertEqual(totals.at["optimized_readable","area_mm2"],totals.at["current_readable","area_mm2"])
        audit = output["error_audit"]
        self.assertEqual(set(audit.loc[audit.apparent=="FP","finding"]),{"overlooked reference nucleus"})

