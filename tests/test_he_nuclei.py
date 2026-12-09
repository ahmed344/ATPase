from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from atpase.sam import stitch_tiles
from experiments.he_nuclei.reference import run_worker
from experiments.he_nuclei.scoring import assign_fibers, match, score


class NuclearBenchmarkTests(unittest.TestCase):
    def test_concurrent_stardist_loads_use_one_cache_writer(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            script = path/"stardist_worker.py"
            script.write_text(
                "import json, sys, time\n"
                "from pathlib import Path\n"
                "ready = Path(json.loads(Path(sys.argv[1]).read_text())['identity'])\n"
                "writer = ready.parent/'extracting'\n"
                "writer.touch(exist_ok=False)\n"
                "time.sleep(.2)\n"
                "writer.unlink()\n"
                "ready.write_text('{}')\n"
            )
            def start(i):
                job = path/f"job{i}.json"
                job.write_text(json.dumps({"identity":str(path/f"ready{i}.json")}))
                run_worker([sys.executable,script,job],path/"worker.log")
            with patch("experiments.he_nuclei.reference.root",return_value=path):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(start,range(2)))
            self.assertEqual(len(list(path.glob("ready*.json"))),2)

    def test_cardinality_precedes_distance_in_crowd(self):
        ref = [[0,0],[2,0]]
        pred = [[.2,0],[-1.95,0]]
        pairs = match(ref,pred,2)
        self.assertEqual([(i,j) for i,j,_ in pairs],[(0,1),(1,0)])
        self.assertEqual([(i,j) for i,j,_ in match(ref,[[1.5,0],[.5,0]],3)],[(0,1),(1,0)])
        self.assertEqual(match([],pred,2),[])
        self.assertEqual(match(ref,[],2),[])

    def test_sparse_labels_and_overlapping_exterior_bands(self):
        labels = np.zeros((7,13),np.uint16)
        labels[:,1:4],labels[:,7:10],labels[:,11] = 9,41,17
        result = assign_fibers([[2.5,2.5],[5.5,2.5],[10.5,2.5],[12.5,2.5]],labels,
                               {9:12.,41:32.},(1.,.5),2)
        self.assertEqual(result.region.tolist(),["inside","exterior","exterior","outside"])
        self.assertEqual(result.fiber_label.iloc[0],9)
        self.assertTrue(pd.isna(result.fiber_label.iloc[1]))
        self.assertEqual(result.fiber_label.iloc[2],41)
        self.assertTrue(pd.isna(result.fiber_label.iloc[3]))

    def test_guard_and_single_uncertain_exemption(self):
        def points(xs):
            return pd.DataFrame(dict(x=xs,y=1.,region="inside",fiber_label=4,min_feret_um=30.))
        ref = points([-.1,4,8]).assign(status=["D","D","U"])
        pred = points([.1,4.1,7.8,8.2])
        rows = score(ref,pred,[1.,1.],1,[0,0,10,10])
        self.assertCountEqual([r["outcome"] for r in rows],["TP","exempt","FP","uncertain"])
        empty = ref.iloc[:0]
        self.assertEqual(score(empty,pred.iloc[:0],[1.,1.],1,[0,0,10,10]),[])
        self.assertEqual(len(score(empty,pred,[1.,1.],1,[0,0,10,10])),4)

    def test_seam_duplicate_has_one_native_identity(self):
        a,b = np.zeros((8,7),np.uint16),np.zeros((8,7),np.uint16)
        a[2:6,3:7],b[2:6,0:4] = 17,3
        audit = []
        mask = stitch_tiles((8,10),[(0,0,5,8,0,0,a),(5,0,10,8,3,0,b)],.35,audit)
        self.assertEqual(len(audit),1)
        label, old_x, old_y, new_x, new_y = audit[0]
        self.assertEqual(mask[old_y,old_x],label)
        self.assertEqual(mask[new_y,new_x],label)
        self.assertLess(old_x,5)
        self.assertGreaterEqual(new_x,5)
        self.assertEqual(len(np.unique(mask[mask>0])),1)
        self.assertEqual(int((mask>0).sum()),16)
