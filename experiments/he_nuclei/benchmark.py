"""Join anonymous marks to native primary fibers only after the reference is locked."""
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from atpase.images import read_window
from .fields import cfg, read_json, root
from .scoring import XY, assign_fibers, score


EVENT_COLUMNS = ["x","y","region","fiber_label","min_feret_um","outcome","error_um","prediction_x",
                 "prediction_y","crowded","field","person","section"]


def cases(data, fields):
    result = []
    for ident, section in data.items():
        local = [f for f in fields if f["section"] == ident]
        if not local:
            continue
        widths = section["fibers"].set_index("label").min_feret_um.to_dict()
        sx,sy = section["pitch"]
        with tifffile.TiffFile(section["mask"]) as tif, section["mask"].open("rb") as stream:
            for f in local:
                x,y,w,h,gx,gy = (f[k] for k in ("x","y","w","h","gx","gy"))
                l,t = x-gx,y-gy
                rw,rh = w+2*gx,h+2*gy
                mx,my = int(np.ceil(cfg()["exterior_um"]/sx))+1,int(np.ceil(cfg()["exterior_um"]/sy))+1
                bx,by = max(0,l-mx),max(0,t-my)
                br,bb = min(section["shape"][1],l+rw+mx), min(section["shape"][0],t+rh+my)
                mask = read_window(tif.pages[0],stream,bx,by,br-bx,bb-by)
                marks = read_json(root()/"reference"/(f["id"]+".json"))["marks"]
                ref = pd.DataFrame(marks,columns=["x","y","status","axis_xy"])
                ref[XY] = ref[XY].astype(float) + [l,t]
                c = dict(field=f, ident=ident, person=section["person"], pitch=section["pitch"],
                         mask=mask, mask_origin=(bx,by), widths=widths, core=(x,y,w,h), bounds=(l,t,rw,rh))
                c["ref"] = with_eligibility(ref,c)
                result.append(c)
    return result


def with_eligibility(points, case):
    assigned = assign_fibers(points[XY],case["mask"],case["widths"],case["pitch"],
                             cfg()["exterior_um"],case["mask_origin"])
    return pd.concat([points.reset_index(drop=True),assigned],axis=1)


def field_events(case, pred, radius):
    rows = score(case["ref"],pred,case["pitch"],radius,case["core"])
    for row in rows:
        row.update(field=case["field"]["id"],person=case["person"],section=case["ident"])
    return rows


def event_frame(rows):
    return pd.DataFrame(rows,columns=EVENT_COLUMNS)
