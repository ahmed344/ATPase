import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import tifffile

from atpase.measurement import FIBER_COLUMNS
from atpase.analysis import image_id, mask_digest
from color_fast_myo import run
from atpase.color_review import GEOMETRY, match_exclusions, review_candidates


class CohortColorTests(unittest.TestCase):
    def test_match_by_old_footprint_with_renumbering_and_a_split(self):
        old = np.zeros((80,100),np.uint8)
        old[10:20,10:20] = 9
        old[10:20,50:60] = 9
        new = np.zeros_like(old)
        new[10:20,10:20] = 3
        new[10:20,50:55] = 1
        new[10:20,55:60] = 2
        old_rows = pd.DataFrame([[32,9,15,15,100,10],[999,9,55,15,100,10]],
                                columns=["label","exclusion_code",*GEOMETRY])
        candidates = pd.DataFrame([[1,52.5,15,50,5],[2,57.5,15,50,5],[3,15,15,100,10]],
                                  columns=["label",*GEOMETRY])
        matches = match_exclusions(old_rows,None,old,new,candidates,(1,1),(1,1),"test")
        rows = review_candidates(matches,candidates).set_index("label")
        self.assertEqual(rows.prior_label.tolist(),[999,999,32])
        self.assertEqual(rows.carry_exclusion.tolist(),[False,False,True])
        self.assertEqual(rows.iou.tolist(),[.5,.5,1.])

    def test_complete_blank_section_and_published_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            crop = root/"Processed"/"Fast Myo"/"C1 sample"/"0_0.ome.tiff"
            crop.parent.mkdir(parents=True)
            rgb = np.full((120,120,3),235,np.uint8)
            tifffile.imwrite(crop,rgb,ome=True,photometric="rgb",
                             metadata={"axes":"YXS","PhysicalSizeX":1,"PhysicalSizeY":1})
            ident = image_id(crop)
            baseline = root/"results/main/Fast_Myo_analysis_v2"
            folder = baseline/"images"/ident
            folder.mkdir(parents=True)
            info = dict(image_id=ident,stain="Fast Myo",level=0,pixel_size_xy_um=[1,1],
                        shape_yx=[120,120],downsample_xy=[1,1],review_windows_xy_size=[[20,20,50]])
            (folder/"section.json").write_text(json.dumps(info))
            for name in ("fibers","exclusions"):
                tifffile.imwrite(folder/(name+".ome.tif"),np.zeros((120,120),np.uint8))
            pd.DataFrame(columns=FIBER_COLUMNS).to_csv(folder/"measurements.csv",index=False)
            pd.DataFrame([dict(image_id=ident,n_fibers=0,mask_digest=mask_digest(folder,info),
                               status="reviewed",review_notes="Blank")]).to_csv(baseline/"sections.csv",index=False)
            pd.DataFrame(columns=["image_id","label","exclusion_code",*GEOMETRY]).to_csv(
                baseline/"adjudications.csv",index=False)
            previous = root/"results/main/Fast_Myo_typing"
            previous.mkdir()
            pd.DataFrame(dict(image_id=ident,fiber_type=["type_1","type_2","unresolved"],n=0)).to_csv(
                previous/"image_type_summary.csv",index=False)
            output, reviews = root/"cohort",root/"review"
            run(root,output,reviews,prepare=True)
            self.assertTrue(pd.read_csv(reviews/"proposals/review_candidates.csv").empty)
            run(root,output,reviews)
            self.assertTrue((output/"report.html").is_file())
            table = pd.read_csv(output/"typed_fibers.csv")
            self.assertTrue(table.empty)
            self.assertIn("interior_blue_minus_red_median",table)
            self.assertEqual(pd.read_csv(output/"image_type_summary.csv").n.tolist(),[0,0,0])
            self.assertTrue(pd.read_csv(output/"section_comparison.csv").unresolved_pct.isna().all())
            self.assertEqual(json.loads((output/"images"/ident/"section.json").read_text())["typing_signal"],
                             "blue_minus_red")


if __name__ == "__main__":
    unittest.main()
