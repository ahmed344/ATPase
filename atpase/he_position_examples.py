"""Repeatable, score-hidden visual checks and annotated versions of the same fields."""
import math

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from atpase.config import settings
from atpase.he_position_review import outlined, section_inputs, views
from atpase.images import boundaries
from atpase.storage import digest
from experiments.he_nuclei.fields import fingerprint


def make_examples(stage, ident, s, fibers, pairs, threshold):
    seed = int(fingerprint([settings("he_nuclear_internalization")["seed"],ident])[:16],16)
    rng = np.random.default_rng(seed)
    samples = []
    classified = pairs[pairs.ratio.notna()]
    choices = (("internalized", classified[classified.ratio<threshold-.1]),
               ("peripheral", classified[classified.ratio>threshold+.1]),
               ("near threshold", classified[(classified.ratio-threshold).abs()<=.02]))
    for kind, group in choices:
        if len(group):
            r = group.iloc[rng.integers(len(group))]
            samples.append((kind,int(r.fiber_label),r))
    empty = fibers[(fibers.status=="negative")&(fibers.peripheral==0)]
    if len(empty):
        samples.append(("zero nuclei",int(empty.iloc[rng.integers(len(empty))].label),None))
    folder = stage/"examples"
    folder.mkdir()
    info = fibers.set_index("label")
    rows = []
    for kind,label,pair in samples:
        ident_blind = rng.bytes(8).hex()
        f = info.loc[label]
        cx,cy = f.centroid_x_level0_px,f.centroid_y_level0_px
        side = max(96,math.ceil(1.7*math.sqrt(f.area_um2/np.prod(s["pitch"]))))
        h,w = s["shape"]
        while True:
            x,y = max(0,int(cx)-side//2),max(0,int(cy)-side//2)
            right,bottom = min(w,int(cx)+side//2+1),min(h,int(cy)+side//2+1)
            rgb,fmask,nmask = next(views(section_inputs(ident,s),[(x,y,right-x,bottom-y)]))
            mask = fmask==label
            if mask.sum()==round(f.area_um2/np.prod(s["pitch"])):
                break
            if side>=2*max(h,w):
                raise ValueError(f"Incomplete example fiber {label}")
            side *= 2
        overlay = np.array(outlined(rgb,mask,(15,245,210)))
        if pair is not None:
            selected = (nmask==pair.nucleus_label)&mask
            overlay[boundaries(selected).astype(bool)] = (255,195,0)
        else:
            overlay[boundaries(nmask*mask).astype(bool)] = (255,195,0)
        blind = Image.fromarray(overlay)
        raw = Image.fromarray(rgb)
        blind_file = folder/(ident_blind+".jpg")
        # Both views retain the native pixel grid.
        panel = Image.new("RGB",(2*raw.width,raw.height))
        panel.paste(raw,(0,0))
        panel.paste(blind,(raw.width,0))
        panel.save(blind_file,quality=95)
        annotated = blind.copy()
        draw = ImageDraw.Draw(annotated)
        result = "zero nuclei"
        if pair is not None:
            result = pair.position
            center = (cx-x-.5,cy-y-.5)
            nuc = (pair.nucleus_x_px-x-.5,pair.nucleus_y_px-y-.5)
            if np.isfinite(pair.boundary_x_px):
                edge = (pair.boundary_x_px-x-.5,pair.boundary_y_px-y-.5)
                draw.line([center,edge],fill="white",width=2)
            draw.line([center,nuc],fill="yellow",width=2)
            for px,py in (center,nuc):
                draw.ellipse((px-2,py-2,px+2,py+2),fill="yellow")
        annotated.save(folder/(ident_blind+"-ray.jpg"),quality=95)
        rows.append(dict(id=ident_blind,stratum=kind,fiber_label=label,
                         nucleus_label=None if pair is None else int(pair.nucleus_label),position=result,
                         ratio=None if pair is None else pair.ratio,sha256=digest(blind_file)))
    pd.DataFrame(rows,columns=["id","stratum","fiber_label","nucleus_label","position","ratio","sha256"]).to_csv(
        stage/"audit_sample.csv",index=False)
