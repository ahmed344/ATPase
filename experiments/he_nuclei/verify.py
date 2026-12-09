"""Independently reopen published objects, compare registrations, counts and score bindings."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from PIL.JpegImagePlugin import JpegImageFile
import tifffile

from atpase.images import read_mask, read_window, spec
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, verify_links, write_json
from .benchmark import cases, event_frame, field_events
from .detectors import METHODS, measurements
from .evaluation import decide
from .fields import cfg, fingerprint, read_json, root
from .inference import product_dir
from .scoring import XY, assign_fibers, summary
from .search import rank


def verify(data,fields,records):
    lock = read_json(root()/"reference/lock.json")
    supplied = root()/cfg()["visual_marks"]
    if supplied.is_file():
        verify_hash(supplied,lock["annotations_sha256"])
    trials = pd.read_csv(root()/"evaluation/development_search.csv")
    for m, record in records.items():
        published = {p.parent.name for p in (root()/"sections"/m).glob("*/nuclei.ome.tif")}
        if published != set(data):
            raise ValueError(f"Native mask inventory differs for {m}")
        rows = [read_json(root()/"search"/m/record["signature"]/"trials"/k/"score.json") for k in record["scores"]]
        phases = pd.Series([r["phase"] for r in rows]).value_counts()
        if (phases.get("baseline",0)!=1 or phases.get("coarse",0)!=27 or phases.get("refine",0)<18
                or any(set(r["people"])!=set(cfg()["development"]) for r in rows)
                or len({tuple(sorted(r["params"].items())) for r in rows})!=len(rows)
                or min(rows,key=rank)!=record["selected"] or len(rows)!=record["configurations"]):
            raise ValueError(f"Incomplete development search or incompatible winner in {m}")
        exported = trials[trials.method==m]
        if (set(exported.configuration)!=set(record["scores"])
                or set(exported.person)!=set(cfg()["development"])
                or len(exported.drop_duplicates(["configuration","person"]))!=len(rows)*len(cfg()["development"])):
            raise ValueError(f"Development search table differs from the frozen {m} search")
    inputs = read_json(root()/"evaluation/results.json")["sections"]
    events = pd.read_csv(root()/"evaluation/events.csv.gz",float_precision="round_trip",
                         dtype={"fiber_label":"Int64"})
    scores = pd.read_csv(root()/"evaluation/scores.csv",float_precision="round_trip")
    counts, seam_counts = {}, {}
    for ident,section in data.items():
        local = [f for f in fields if f["section"]==ident]
        samples = cases({ident:section},local)
        with tifffile.TiffFile(section["path"]) as tif, section["path"].open("rb") as stream:
            for f in local:
                x,y,w,h,gx,gy = (f[k] for k in ("x","y","w","h","gx","gy"))
                raw = read_window(tif.pages[0],stream,x-gx,y-gy,w+2*gx,h+2*gy)
                with Image.open(root()/"fields/blind"/(f["id"]+".png")) as im:
                    np.testing.assert_array_equal(raw,np.asarray(im))
        fiber_mask = read_mask(section["mask"])
        widths = section["fibers"].set_index("label").min_feret_um.to_dict()
        for m in METHODS:
            for v in ("baseline","tuned"):
                dest = product_dir(m,v,ident)
                verify_hash(dest/"section.json",inputs[f"{m}/{v}/{ident}"])
                meta = read_json(dest/"section.json")
                expected = records[m]["selected"]["params"] if v=="tuned" else cfg()[m]["baseline"]
                code = {n:digest(Path(__file__).with_name(n)) for n in ("inference.py","detectors.py")}
                signature = fingerprint([records[m]["signature"],expected,section["source_hash"],section["mask_hash"],
                                         code,digest(Path(__file__).resolve().parents[2]/"atpase/sam.py")])
                if (meta["signature"] != signature or meta["params"] != expected or meta["source"] != section["source_hash"]
                        or meta["fiber_mask"] != section["mask_hash"] or meta["pitch"] != section["pitch"]
                        or meta["shape"] != list(section["shape"]) or meta["section"] != ident):
                    raise ValueError(f"Section provenance differs: {dest}")
                for name,sha in meta["sha256"].items():
                    verify_hash(dest/name,sha)
                table = pd.read_csv(dest/"nuclei.csv",float_precision="round_trip",dtype={"fiber_label":"Int64"})
                if (not table.section_id.eq(ident).all() or not table.specimen.eq(section["person"]).all()
                        or len(table) != meta["n"] or not table.label.is_unique
                        or not table.label.gt(0).all() or not table.pixels.gt(0).all()):
                    raise ValueError(f"Invalid exported table: {dest}")
                xy = table[["x_level0_px","y_level0_px"]].to_numpy(dtype=float)
                offset = list(map(int,section["path"].name.split(".")[0].split("_")))
                slide_xy = table[["slide_x_level0_px","slide_y_level0_px"]].to_numpy(dtype=float)
                np.testing.assert_allclose(xy+offset,slide_xy,atol=1e-8,rtol=0)
                assignments = assign_fibers(xy,fiber_mask,widths,section["pitch"],cfg()["exterior_um"])
                if (not np.array_equal(assignments.region,table.region)
                        or not assignments.fiber_label.equals(table.fiber_label)):
                    raise ValueError(f"Exterior-band or sparse-label assignment differs: {dest}")
                np.testing.assert_allclose(assignments.min_feret_um.to_numpy(dtype=float),
                                           table.min_feret_um.to_numpy(dtype=float),equal_nan=True)
                xy_table = table.rename(columns={"x_level0_px":"x","y_level0_px":"y"})
                recorded = events[(events.section==ident)&(events.method==m)&(events.variant==v)]
                for tol in (cfg()["match_um"],*cfg()["sensitivity_um"]):
                    rows = []
                    for c in samples:
                        x,y,w,h = c["bounds"]
                        sub = xy_table[xy_table.x.between(x,x+w,inclusive="left") &
                                       xy_table.y.between(y,y+h,inclusive="left")]
                        rows.extend(field_events(c,sub,tol))
                    rebuilt = event_frame(rows)
                    rebuilt["fiber_label"] = rebuilt.fiber_label.astype("Int64")
                    actual = recorded[recorded.tolerance_um==tol][rebuilt.columns].reset_index(drop=True)
                    pd.testing.assert_frame_equal(rebuilt,actual,check_dtype=False,rtol=0,atol=1e-8)
                if v == "baseline":
                    continue
                path = dest/"nuclei.ome.tif"
                if spec(path) != (section["shape"],section["pitch"]):
                    raise ValueError(f"Native nuclear mask calibration differs: {path}")
                mask = read_mask(path)
                measured = measurements(mask)
                np.testing.assert_array_equal(measured.label,table.label)
                np.testing.assert_array_equal(measured.pixels,table.pixels)
                np.testing.assert_allclose(measured[XY].to_numpy(dtype=float),xy,rtol=0,atol=1e-7)
                np.testing.assert_allclose(table.pixels.to_numpy(dtype=float)*np.prod(section["pitch"]),
                                           table.area_um2.to_numpy(dtype=float))
                pairs = pd.read_csv(dest/"seams.csv.gz")
                if len(pairs)!=meta["seam_pairs"] or meta["unreconciled_seam_pairs"]!=0:
                    raise ValueError("Seam audit inventory differs")
                if len(pairs):
                    np.testing.assert_array_equal(mask[pairs.old_y,pairs.old_x],pairs.label)
                    np.testing.assert_array_equal(mask[pairs.new_y,pairs.new_x],pairs.label)
                del mask
                # Read only the header of this hash-verified very large JPEG.
                with tifffile.TiffFile(section["path"]) as tif, JpegImageFile(dest/"overlay.jpg") as im:
                    if im.size != tif.series[0].levels[1].shape[:2][::-1]:
                        raise ValueError(f"Full-extent overlay geometry differs: {dest}")
                counts[f"{m}/{ident}"] = len(table)
                seam_counts[f"{m}/{ident}"] = len(pairs)
        del fiber_mask
        print("Verified",ident,flush=True)
    if len(counts) != 2*len(data):
        raise ValueError("Incomplete paired whole-section publication")
    decisions = read_json(root()/"evaluation/results.json")["decisions"]
    for (v,tol),group in events.groupby(["variant","tolerance_um"]):
        people = {m:{} for m in METHODS}
        for m in METHODS:
            for person in cfg()["evaluation"]:
                stats = summary(group[(group.method==m)&(group.person==person)])
                saved = scores[(scores.variant==v)&(scores.tolerance_um==tol)&(scores.method==m)&
                               (scores.level=="person")&(scores.name==person)].iloc[0]
                for key,val in stats.items():
                    np.testing.assert_allclose(saved[key],np.nan if val is None else val,atol=1e-10,equal_nan=True)
                people[m][person] = stats
        if decide(people) != decisions[f"{v}_{tol}"]:
            raise ValueError("Published participant ranking differs from the native outputs")
    verify_links(root()/"report.html")
    score_paths = [root()/"evaluation"/n for n in
                   ("scores.csv","short_axes.csv","events.csv.gz","development_search.csv","results.json")]
    proof = dict(fields=len(fields),masks=len(counts),nuclei=counts,reconciled_seams=seam_counts,
                 eligible_fibers=sum(len(s["fibers"]) for s in data.values()),
                 source_sha256={i:s["source_hash"] for i,s in data.items()},
                 primary_mask_sha256={i:s["mask_hash"] for i,s in data.items()},
                 development=cfg()["development"],held_out=cfg()["evaluation"],
                 reference_sha256=digest(root()/"reference/lock.json"),report_sha256=digest(root()/"report.html"),
                 score_sha256={p.name:digest(p) for p in score_paths})
    write_json(root()/"verification.json",proof)
    print(f"Verified {proof['masks']} native instance masks and {proof['fields']} registered blinded fields.")
