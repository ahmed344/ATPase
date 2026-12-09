"""Search on whole-inference tiles, then export native masks using one frozen detector."""
from collections import defaultdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from PIL import Image

from atpase.images import read_mask, save_mask
from atpase.sam import stitch_tiles
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, populate, write_json
from experiments.he_nuclei import fields as original
from experiments.he_nuclei.benchmark import with_eligibility
from experiments.he_nuclei.detectors import environment, measurements
from experiments.he_nuclei.inference import tile_boxes
from experiments.he_nuclei.reference import run_worker
from experiments.he_nuclei.scoring import XY, assign_fibers, match
from .defects import center_values, options, root
from .fields import make_case, overlaps, readable, window


def reference():
    return original.read_json(original.root()/"frozen/stardist.json")


def grid():
    cfg = options()["grid"]
    trials = [dict(zip(cfg,v)) for v in product(*cfg.values())]
    if len({original.fingerprint(p) for p in trials})!=225 or dict(normalization="tile",**reference()["selected"]["params"]) not in trials:
        raise ValueError("The fixed 225-configuration grid must include the current detector")
    return trials


def refine(best):
    for k,step in options()["refine_step"].items():
        for sign in (-1,1):
            yield dict(best,**{k:round(best[k]+step*sign,6)})


def binding():
    base = Path(__file__).parent
    dependencies = [root()/"defects/lock.json",root()/"fresh_fields/manifest.json",
                    original.root()/"reference/lock.json",original.root()/"frozen/stardist.json",
                    *[base/n for n in ("detection.py","worker.py","fields.py","defects.py")]]
    from experiments.he_nuclei import scoring, inference
    from atpase import sam
    dependencies.extend(Path(mod.__file__) for mod in (scoring,inference,sam))
    return original.fingerprint([options(),original.cfg(),[digest(p) for p in dependencies]])


def expanded(case, section):
    l,t,w,h = case["bounds"]
    hx,hy = np.ceil(original.cfg()["halo_um"]/np.asarray(case["pitch"])).astype(int)
    return (max(0,l-hx),max(0,t-hy),min(section["shape"][1],l+w+hx),min(section["shape"][0],t+h+hy))


def tiles_for(section, folder, extents=None):
    tiles = []
    folder.mkdir(parents=True,exist_ok=True)
    for i,box in enumerate(tile_boxes(section["shape"],section["pitch"])):
        x,y,r,b,l,t,u,v = box
        if extents is not None and not any(overlaps((x,y,r-x,b-y),(a,c,d-a,e-c)) for a,c,d,e in extents):
            continue
        path = folder/f"{i}.bmp"
        if not path.exists():
            rgb = window(section["path"],(l,t,u-l,v-t))
            if np.all(rgb==255):
                continue
            tmp = path.with_suffix(".partial.bmp")
            Image.fromarray(rgb).save(tmp)
            tmp.replace(path)
        tiles.append(dict(image=str(path),pitch=section["pitch"],box=box,index=i))
    return tiles


def outputs(work, tiles, params, limits, software, deadline, cache=True):
    grouped = defaultdict(list)
    for p in params:
        grouped[p["normalization"],p["pitch"]].append(p)
    for (norm,pitch),group in grouped.items():
        jobs = []
        for tile in tiles:
            key = tile["key"]
            tile_out = [dict(path=str(work/"instances"/original.fingerprint(p)/(key+".png")),
                             probability=p["probability"],nms=p["nms"]) for p in group]
            if all(Path(o["path"]+".time").is_file() for o in tile_out):
                continue
            jobs.append(dict(tile,cache=str(work/"predictions"/norm/str(pitch)/(key+".npz")),outputs=tile_out,
                             bounds=limits[tile["section"]].get(norm)))
        if jobs:
            job = work/"job.json"
            write_json(job,dict(normalization=norm,pitch=pitch,tiles=jobs,cache=cache,
                                floor=original.cfg()["stardist"]["bounds"]["probability"][0],software=software))
            run_worker([original.tool_path("stardist_python"),Path(__file__).with_name("worker.py"),job],
                       root()/"logs/optimization.log",env=environment(),deadline=deadline)


def assemble(extent, tiles, directory):
    left,top,right,bottom = extent
    def patches():
        for tile in tiles:
            x,y,r,b,l,t,u,v = tile["box"]
            x,y,r,b = max(x,left),max(y,top),min(r,right),min(b,bottom)
            if x>=r or y>=b:
                continue
            with Image.open(directory/(tile["key"]+".png")) as im:
                l0,t0 = max(l,left),max(t,top)
                patch = im.crop((l0-l,t0-t,min(u,right)-l,min(v,bottom)-t))
                yield x-left,y-top,r-left,b-top,l0-left,t0-top,np.asarray(patch,dtype=np.int32)
    return stitch_tiles((bottom-top,right-left),patches(),original.cfg()["seam_iou"])


def development_counts(case,det):
    ref = readable(case["ref"],case)
    ref = ref[ref.region!="outside"]
    pred = readable(with_eligibility(det,case),case)
    pred = pred[pred.region!="outside"]
    pitch = case["pitch"]
    definite = ref.loc[ref.status=="D",XY].to_numpy()
    uncertain = ref.loc[ref.status=="U",XY].to_numpy()
    p = pred[XY].to_numpy()
    radius = original.cfg()["match_um"]
    def core(points):
        x,y,w,h = case["core"]
        return ((points >= [x,y]) & (points < [x+w,y+h])).all(axis=1)
    pairs = match(definite*pitch,p*pitch,radius)
    indices = sorted(set(range(len(p)))-{j for _,j,_ in pairs})
    remaining = p[indices]
    exempt = {j for _,j,_ in match(uncertain*pitch,remaining*pitch,radius)}
    tp = sum(core(definite)[i] for i,_,_ in pairs)
    return np.array([tp,sum(ok and j not in exempt for j,ok in enumerate(core(remaining))),sum(core(definite))-tp],dtype=int)


def rank(row):
    return -row["mean_f1"], row["fp"], row["runtime_seconds"]


def tune(data,fields):
    sig = binding()
    dest = root()/"search"/sig
    lock = root()/"detector"
    if lock.is_dir():
        if original.read_json(lock/"freeze.json")["binding"]!=sig:
            raise ValueError("Existing detector freeze differs from the active inputs")
        return
    cases = [make_case(f,data[f["section"]],original.root()/"reference") for f in fields
             if data[f["section"]]["split"]=="development"]
    all_tiles, tiles_by_section, limits = [],{},{}
    for ident,s in data.items():
        if s["split"]!="development":
            continue
        tiles = tiles_for(s,dest/"images"/ident,[expanded(c,s) for c in cases if c["ident"]==ident])
        for tile in tiles:
            tile.update(key=original.fingerprint([ident,tile["index"]]),section=ident)
        tiles_by_section[ident] = tiles
        all_tiles.extend(tiles)
        limits[ident] = original.read_json(root()/"defects"/ident/"decision.json")["bounds"]
    deadline = time.monotonic()+3600*original.cfg()["budget_hours"]
    scores = []
    def evaluate(params,phase):
        for norm,pitch in dict.fromkeys((p["normalization"],p["pitch"]) for p in params):
            group = [p for p in params if (p["normalization"],p["pitch"])==(norm,pitch)]
            outputs(dest,all_tiles,group,limits,reference()["software"],deadline)
            for p in group:
                key = original.fingerprint(p)
                score_path = dest/"scores"/(key+".json")
                if not score_path.exists():
                    directory = dest/"instances"/key
                    totals = defaultdict(lambda:np.zeros(3,dtype=int))
                    for c in cases:
                        ident = c["ident"]
                        extent = expanded(c,data[ident])
                        labels = assemble(extent,tiles_by_section[ident],directory)
                        det = measurements(labels)
                        det[XY] += extent[:2]
                        l,t,w,h = c["bounds"]
                        det = det[det.x.between(l,l+w,inclusive="left") & det.y.between(t,t+h,inclusive="left")]
                        totals[c["person"]] += development_counts(c,det)
                    stats = {k:dict(tp=int(t),fp=int(f),fn=int(n),f1=float(2*t/(2*t+f+n))) for k,(t,f,n) in totals.items()}
                    runtime = sum(float((directory/(tile["key"]+".png.time")).read_text()) for tile in all_tiles)
                    write_json(score_path,dict(phase=phase,params=p,people=stats,mean_f1=float(np.mean([v["f1"] for v in stats.values()])),
                                               fp=sum(v["fp"] for v in stats.values()),runtime_seconds=runtime))
                scores.append(original.read_json(score_path))
            print("Scored",phase,norm,pitch,len(scores),flush=True)
    coarse = grid()
    evaluate(coarse,"grid")
    evaluate([p for p in refine(min(scores,key=rank)["params"]) if p not in coarse],"refinement")
    with populate(lock) as stage:
        if stage:
            write_json(stage/"scores.json",scores)
            write_json(stage/"freeze.json",dict(binding=sig,selected=min(scores,key=rank),grid_count=len(coarse),
                total=len(scores),scores_sha256=digest(stage/"scores.json"),software=reference()["software"]))


def infer(data):
    lock = root()/"detector/freeze.json"
    frozen = original.read_json(lock)
    if frozen["binding"] != binding():
        raise ValueError("Incompatible frozen detector")
    p = frozen["selected"]["params"]
    for ident,s in data.items():
        target = root()/"sections"/ident
        sig = original.fingerprint([digest(lock),s["source_hash"],s["mask_hash"]])
        with populate(target) as stage:
            if stage:
                with TemporaryDirectory(dir=stage) as tmp:
                    work = Path(tmp)
                    tiles = tiles_for(s,work/"images")
                    for tile in tiles:
                        tile.update(key=str(tile["index"]),section=ident)
                    limits = original.read_json(root()/"defects"/ident/"decision.json")["bounds"]
                    outputs(work,tiles,[p],{ident:limits},frozen["software"],None,cache=False)
                    mask = assemble((0,0,*s["shape"][::-1]),tiles,work/"instances"/original.fingerprint(p))
                    table = measurements(mask)
                    save_mask(stage/"nuclei.ome.tif",mask,s["pitch"])
                    del mask
                widths = s["fibers"].set_index("label").min_feret_um.to_dict()
                table = table.join(assign_fibers(table[XY],read_mask(s["mask"]),widths,s["pitch"],original.cfg()["exterior_um"]))
                table["area_um2"] = table.pixels*np.prod(s["pitch"])
                table["section_id"],table["specimen"] = ident,s["person"]
                offset = list(map(int,s["path"].name.split(".")[0].split("_")))
                table[["slide_x_level0_px","slide_y_level0_px"]] = table[XY].to_numpy()+offset
                dark = center_values(read_mask(root()/"defects"/ident/"defect.ome.tif"),table[XY]).astype(bool)
                table["defect_excluded"] = dark
                table["exclusion_reason"] = np.select([dark,table.region=="outside"],["dark defect","outside eligible fibers"],default="")
                table.rename(columns={"x":"x_level0_px","y":"y_level0_px"}).to_csv(stage/"nuclei.csv",index=False)
                write_json(stage/"section.json",dict(binding=sig,source=s["source_hash"],pitch=s["pitch"],shape=s["shape"],
                    objects=len(table),excluded_by_defect=int(dark.sum()),sha256={k:digest(stage/k) for k in ("nuclei.ome.tif","nuclei.csv")}))
        if original.read_json(target/"section.json")["binding"]!=sig:
            raise ValueError(f"Incompatible inference checkpoint {target}")
        print("Published",ident,flush=True)

