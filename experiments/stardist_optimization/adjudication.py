"""Blind every disputed location and reconcile rereads into a shared reference."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from atpase.sam_inputs import verify_hash
from atpase.storage import digest, populate, write_json
from experiments.he_nuclei import fields as original
from experiments.he_nuclei.benchmark import with_eligibility
from experiments.he_nuclei.scoring import XY, score
from .defects import options, root
from .fields import make_case, readable, window


ARMS = ("current_original","current_readable","optimized_readable")


def section_tables(ident):
    result = {}
    for method,folder in (("current",original.root()/"sections/stardist"/ident),("optimized",root()/"sections"/ident)):
        meta = original.read_json(folder/"section.json")
        verify_hash(folder/"nuclei.csv", meta["sha256"]["nuclei.csv"])
        result[method] = pd.read_csv(folder/"nuclei.csv",float_precision="round_trip").rename(
            columns={"x_level0_px":"x","y_level0_px":"y"})
    return result


def evaluation_cases(data, old, fresh, load_tables=section_tables):
    for ident,s in data.items():
        if s["split"]!="evaluation":
            continue
        tables = load_tables(ident)
        for group,fields,refs in (("fresh",fresh,root()/"fresh_reference"),("original",old,original.root()/"reference")):
            for f in fields:
                if f["section"]!=ident:
                    continue
                case = make_case(f,s,refs)
                x,y,w,h = case["bounds"]
                pred = {k:v[v.x.between(x,x+w,inclusive="left") & v.y.between(y,y+h,inclusive="left")]
                        for k,v in tables.items()}
                yield group,case,pred


def arm_points(case, pred, arm):
    if arm=="current_original":
        return case["ref"],pred["current"]
    return readable(case["ref"],case),readable(pred[arm.split("_")[0]],case)


def review_binding(old, fresh):
    files = [root()/"detector/freeze.json",root()/"defects/lock.json",root()/"fresh_reference/lock.json",
             original.root()/"reference/lock.json",Path(__file__)]
    for ident in sorted({f["section"] for f in fresh}):
        files.extend([original.root()/"sections/stardist"/ident/"section.json",root()/"sections"/ident/"section.json"])
    return original.fingerprint([[digest(p) for p in files],options()["seed"],options()["reread_side_um"],
                                  original.cfg()["match_um"],original.cfg()["sensitivity_um"]])


def centered_probe(source,shape,point,wh):
    origin = np.floor(point).astype(int)-wh//2
    start = np.maximum(0,origin)
    stop = np.minimum(shape[::-1],origin+wh)
    pixels = window(source,(*start,*(stop-start)))
    pad = np.column_stack((start-origin,origin+wh-stop))[::-1]
    if pad.any():
        pixels = np.pad(pixels,(*map(tuple,pad),(0,0)),constant_values=127)
    return origin,pixels


def prepare_rereads(data,old,fresh):
    dest = root()/"rereads"
    signature = review_binding(old,fresh)
    with populate(dest) as stage:
        if stage:
            blind = stage/"blind"
            blind.mkdir()
            rng = np.random.default_rng(options()["seed"]+1)
            items = {}
            for group,c,pred in evaluation_cases(data,old,fresh):
                probes = defaultdict(list)
                matched = set()
                for arm in ARMS:
                    ref,pts = arm_points(c,pred,arm)
                    for tol in (original.cfg()["match_um"],*original.cfg()["sensitivity_um"]):
                        for e in score(ref,pts,c["pitch"],tol,c["core"]):
                            xy = (float(e["x"]),float(e["y"]))
                            if e["outcome"] in ("FP","FN"):
                                probes[xy].append([arm,tol,e["outcome"]])
                            elif e["outcome"]=="TP":
                                matched.add(xy)
                n = max(1,int(np.ceil(len(probes)/5)))
                controls = sorted(matched-set(probes))
                for i in rng.permutation(len(controls))[:n]:
                    probes[controls[i]].append(["matched"])
                f = c["field"]
                yy,xx = np.where(c["eligible"][f["gy"]:f["gy"]+f["h"],f["gx"]:f["gx"]+f["w"]])
                for i in rng.permutation(len(yy))[:n]:
                    probes[xx[i]+f["x"]+.5,yy[i]+f["y"]+.5].append(["random"])
                wh = 2*np.ceil(options()["reread_side_um"]/np.array(c["pitch"])/2).astype(int)+1
                source = data[c["ident"]]["path"]
                for xy,reasons in probes.items():
                    origin,rgb = centered_probe(source,data[c["ident"]]["shape"],xy,wh)
                    key = rng.bytes(12).hex()
                    path = blind/(key+".png")
                    Image.fromarray(rgb).save(path)
                    items[key] = dict(field=f["id"],group=group,xy=list(xy),origin=origin.tolist(),
                                      wh=wh.tolist(),sha256=digest(path),reasons=reasons)
            write_json(stage/"manifest.json",dict(binding=signature,items=dict(sorted(items.items()))))
    manifest = original.read_json(dest/"manifest.json")
    if manifest["binding"] != signature:
        raise ValueError("Reread inputs differ")
    return manifest


def lock_rereads(manifest, source):
    items = manifest["items"]
    decisions = original.read_json(source)
    if set(items)!=set(decisions):
        raise ValueError("Each dispute and control requires a blinded decision")
    for key,item in items.items():
        d = decisions[key]
        verify_hash(root()/"rereads/blind"/(key+".png"),item["sha256"])
        if (d["sha256"]!=item["sha256"] or d["call"] not in ("nucleus","absent","unresolved")
                or not d["reason"].strip()):
            raise ValueError(f"Unregistered reread {key}")
        if d["call"]=="nucleus":
            xy = np.asarray(d["center"],dtype=float)
            if xy.shape!=(2,) or not np.isfinite(xy).all() or (xy<0).any() or (xy>=item["wh"]).any():
                raise ValueError(f"Invalid reread center {key}")
    dest = root()/"adjudication"
    sig = digest(root()/"rereads/manifest.json")
    with populate(dest) as stage:
        if stage:
            write_json(stage/"decisions.json",decisions)
            write_json(stage/"lock.json",dict(manifest=sig,decisions=digest(stage/"decisions.json")))
    lock = original.read_json(dest/"lock.json")
    if lock["manifest"]!=sig or decisions!=original.read_json(dest/"decisions.json"):
        raise ValueError("Existing reread decisions differ")
    verify_hash(dest/"decisions.json",lock["decisions"])


def reconcile(case, items, decisions):
    # First replace previously marked locations that were explicitly reread.
    # A speculative neighboring probe cannot erase an independent reference.
    points = {(r.x,r.y):r.status for r in case["ref"].itertuples()}
    additions = []
    audit = []
    for key,item in items:
        d = decisions[key]
        pos = tuple(item["xy"])
        prior = points.pop(pos,None)
        xy = pos
        if d["call"]=="nucleus":
            xy = tuple(np.asarray(d["center"])+item["origin"])
            additions.append((key,xy,"D",prior is not None))
        elif d["call"]=="unresolved":
            additions.append((key,pos,"U",prior is not None))
        audit.append(dict(id=key,x=pos[0],y=pos[1],call=d["call"],read_x=xy[0],read_y=xy[1],prior=prior,
                          field=case["field"]["id"],reasons=item["reasons"]))
    # Anchor existing identities first. Combine repeat sightings only within
    # the configured physical tolerance, preserving distinct confirmed originals.
    anchors = list(points)
    statuses = list(points.values())
    for _,xy,status,prior in sorted(additions,key=lambda row:(not row[3],row[2]!="D",row[0])):
        distances = np.linalg.norm((np.asarray(anchors).reshape(-1,2)-xy)*case["pitch"],axis=1)
        # Two rereads that name the exact same native center describe one nucleus.
        same_center = len(distances) and distances.min()==0
        repeat = not prior and len(distances) and distances.min()<=options()["repeat_center_um"]
        if same_center or repeat:
            i = distances.argmin()
            if status=="D":
                statuses[i]="D"
        else:
            anchors.append(xy)
            statuses.append(status)
    ref = pd.DataFrame(anchors,columns=XY).assign(status=statuses)
    return with_eligibility(ref,case),audit

