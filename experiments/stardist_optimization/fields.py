"""Fresh stratified native fields, guarded scoring regions and blinded reference locks."""
import json

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import tifffile

from atpase.images import read_level, read_window
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, populate, write_json
from experiments.he_nuclei import fields as original
from experiments.he_nuclei.benchmark import with_eligibility
from experiments.he_nuclei.reference import load_marks
from experiments.he_nuclei.scoring import XY
from .defects import center_values, options, root


def window(path, bounds):
    with tifffile.TiffFile(path) as tif, path.open("rb") as stream:
        return read_window(tif.pages[0], stream, *map(int, bounds))


def bounds(f):
    return (f["x"]-f["gx"],f["y"]-f["gy"],f["w"]+2*f["gx"],f["h"]+2*f["gy"])


def overlaps(a,b):
    x,y,w,h = a
    l,t,u,v = b
    return x < l+u and l < x+w and y < t+v and t < y+h


def select(s, old, rng, defect):
    cfg = original.cfg()
    size = np.rint(cfg["field_um"]/np.array(s["pitch"])).astype(int)
    guard = np.ceil(cfg["guard_um"]/np.array(s["pitch"])).astype(int)
    table = s["fibers"]
    origins = np.rint(table[["centroid_x_level0_px","centroid_y_level0_px"]].to_numpy()-size/2).astype(int)
    valid = np.all((origins >= guard) & (origins+size+guard <= s["shape"][::-1]),axis=1)
    xy = origins[valid]
    rgb,_,stride = read_level(s["path"],cfg["sampling_level"])
    w,h = np.maximum(1,np.rint(size/stride).astype(int))
    intensity = [np.median(rgb[y:y+h,x:x+w,1]) for x,y in xy//stride]
    quartile = 4*np.argsort(np.argsort(intensity, kind="stable"),kind="stable")//len(xy)
    area = table.area_um2.to_numpy()[valid]
    large = area >= np.median(area)
    blocked = [bounds(f) for f in old]
    # Include a defect-intersecting core whenever a stratum permits one.
    # An integral image on the registered grid preselects possible intersections.
    stride = original.read_json(root()/"defect_review/manifest.json")["sections"]
    aid = original.read_json(defect.parent/"decision.json")["anonymous_id"]
    sx,sy = stride[aid]["stride"]
    from atpase.images import read_mask
    mask = read_mask(defect)
    coarse = cv2.integral(cv2.resize(mask, ((mask.shape[1]+sx-1)//sx,(mask.shape[0]+sy-1)//sy),
                                      interpolation=cv2.INTER_AREA).astype(np.uint8))
    x,y = (xy//[sx,sy]).T
    r,b = ((xy+size+[sx-1,sy-1])//[sx,sy]).T
    hits = coarse[b,r]-coarse[y,r]-coarse[b,x]+coarse[y,x] > 0
    labels = table.label.to_numpy()[valid]
    result = []
    strata = [(q,high) for q in range(4) for high in (False,True)]
    # Choose the least flexible strata first if a section has few viable anchors.
    for q, high in strata:
        choices = rng.permutation(np.flatnonzero((quartile==q)&(large==high)))
        if not any(f["defect_intersects"] for f in result):
            choices = choices[np.argsort(~hits[choices],kind="stable")]
        for k in choices:
            x,y = xy[k]
            f = dict(x=int(x),y=int(y),w=int(size[0]),h=int(size[1]),gx=int(guard[0]),gy=int(guard[1]),
                     intensity_quartile=q+1,large_anchor=high,anchor_label=int(labels[k]),
                     defect_intersects=bool(mask[y:y+size[1],x:x+size[0]].any()))
            if not any(overlaps(bounds(f),prev) for prev in blocked):
                result.append(f)
                blocked.append(bounds(f))
                break
        else:
            raise ValueError("No unused guarded field in stratum")
    return result


def fresh_fields(data, old):
    target = root()/"fresh_fields"
    signature = original.fingerprint([original.plan_signature(data),digest(root()/"defects/lock.json"),
                                      digest(original.root()/"fields/manifest.json"), options()["seed"]])
    with populate(target) as stage:
        if stage:
            (stage/"blind").mkdir()
            rng = np.random.default_rng(options()["seed"])
            fields = []
            for ident,s in data.items():
                if s["split"] != "evaluation":
                    continue
                chosen = select(s,[f for f in old if f["section"]==ident],rng,root()/"defects"/ident/"defect.ome.tif")
                for f in chosen:
                    fid = rng.bytes(12).hex()
                    path = stage/"blind"/(fid+".png")
                    Image.fromarray(window(s["path"],bounds(f))).save(path)
                    fields.append(dict(f,section=ident,id=fid,sha256=digest(path)))
            write_json(stage/"manifest.json",dict(binding=signature,fields=sorted(fields,key=lambda f:f["id"])))
    manifest = original.read_json(target/"manifest.json")
    fields = manifest["fields"]
    if manifest["binding"] != signature or len(fields)!=64 or len({f["id"] for f in old+fields})!=176:
        raise ValueError("Fresh field selection differs")
    for ident,s in data.items():
        local = [f for f in fields if f["section"]==ident]
        if len(local)!=(8 if s["split"]=="evaluation" else 0) or len({(f["intensity_quartile"],f["large_anchor"]) for f in local})!=len(local):
            raise ValueError("Fresh field strata differ")
        blocked = [bounds(f) for f in old if f["section"]==ident]
        for f in local:
            if any(overlaps(bounds(f),b) for b in blocked):
                raise ValueError("Fresh field overlaps a previous guarded field")
            blocked.append(bounds(f))
            verify_hash(target/"blind"/(f["id"]+".png"),f["sha256"])
    return fields


def lock_fresh(fields, source):
    dest = root()/"fresh_reference"
    records = load_marks(source,fields)
    signature = digest(root()/"fresh_fields/manifest.json")
    with populate(dest) as stage:
        if stage:
            hashes = {}
            for fid,record in records.items():
                path = stage/(fid+".json")
                write_json(path,record)
                hashes[fid] = digest(path)
            write_json(stage/"lock.json",dict(manifest=signature,files=hashes,decisions=digest(source)))
    lock = original.read_json(dest/"lock.json")
    if lock["manifest"] != signature or lock["decisions"] != digest(source):
        raise ValueError("Fresh reference differs from existing decisions")


def scoring_pixels(mask, widths, pitch, radius):
    # At native pixel centers use distance to the closed eligible pixel rectangle,
    # matching the exterior-band rule in assign_fibers.
    rx,ry = np.ceil(radius/np.array(pitch)+.5).astype(int)
    yy,xx = np.mgrid[-ry:ry+1,-rx:rx+1]
    d2 = (np.maximum(abs(xx)-.5,0)*pitch[0])**2 + (np.maximum(abs(yy)-.5,0)*pitch[1])**2
    kernel = (d2<=radius**2).astype(np.uint8)
    return cv2.dilate(np.isin(mask,list(widths)).astype(np.uint8),kernel).astype(bool)


def make_case(f,s,reference):
    l,t,w,h = bounds(f)
    radius = original.cfg()["exterior_um"]
    mx,my = np.ceil(radius/np.array(s["pitch"])).astype(int)+2
    a,b = max(0,l-mx),max(0,t-my)
    u,v = min(s["shape"][1],l+w+mx),min(s["shape"][0],t+h+my)
    mask = window(s["mask"],(a,b,u-a,v-b))
    defect = window(root()/"defects"/f["section"]/"defect.ome.tif",(l,t,w,h)).astype(bool)
    widths = s["fibers"].set_index("label").min_feret_um.to_dict()
    area = scoring_pixels(mask,widths,s["pitch"],radius)[t-b:t-b+h,l-a:l-a+w]
    core = (f["x"],f["y"],f["w"],f["h"])
    cut = np.s_[f["gy"]:f["gy"]+f["h"], f["gx"]:f["gx"]+f["w"]]
    case = dict(field=f, ident=f["section"], person=s["person"], pitch=s["pitch"], mask=mask,
                mask_origin=(a,b), widths=widths, core=core, bounds=(l,t,w,h), defect=defect,
                eligible=area, area_mm2=float(area[cut].sum()*np.prod(s["pitch"])/1e6),
                readable_mm2=float((area[cut]&~defect[cut]).sum()*np.prod(s["pitch"])/1e6))
    marks = original.read_json(reference/(f["id"]+".json"))["marks"]
    pts = pd.DataFrame(marks,columns=["x","y","status"])
    pts[XY] = pts[XY].astype(float)+[l,t]
    case["ref"] = with_eligibility(pts,case)
    return case


def readable(points,case):
    return points.loc[~center_values(case["defect"],points[XY],case["bounds"][:2])].reset_index(drop=True)

