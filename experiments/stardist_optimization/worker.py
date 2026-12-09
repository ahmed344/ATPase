"""Isolated TF worker. Reuse sparse network outputs across probability/NMS settings."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

from csbdeep.utils import normalize
import numpy as np
from PIL import Image
from stardist.models import StarDist2D


def main(job):
    model = StarDist2D.from_pretrained("2D_versatile_he")
    identity = dict(model="2D_versatile_he",software={k:version(k) for k in job["software"]["software"]},
                    files={k:hashlib.sha256((model.logdir/k).read_bytes()).hexdigest() for k in job["software"]["files"]})
    if any(v != job["software"][k] for k,v in identity.items()):
        raise ValueError("Detector weights or packages differ from the frozen StarDist reference")
    for tile in job["tiles"]:
        outputs = [o for o in tile["outputs"] if not Path(o["path"]+".time").exists()]
        if not outputs:
            continue
        with Image.open(tile["image"]) as source:
            wh = source.size
            size = tuple(max(1,round(n*s/job["pitch"])) for n,s in zip(wh,tile["pitch"]))
            cache = Path(tile["cache"])
            if cache.exists():
                with np.load(cache,allow_pickle=False) as data:
                    prob,dist,points = (data[k] for k in ("prob","dist","points"))
                    seconds = float(data["seconds"])
            else:
                start = time.monotonic()
                rgb = source.convert("RGB")
                if size != wh:
                    rgb = rgb.resize(size,Image.Resampling.BILINEAR)
                img = np.asarray(rgb,dtype=np.float32)/255
                if job["normalization"] == "tile":
                    img = normalize(img,1,99.8)
                else:
                    lo,hi = np.asarray(tile["bounds"],dtype=np.float32)/255
                    img = (img-lo)/(hi-lo+1e-20)
                ntiles = tuple(max(1,int(np.ceil(n/768))) for n in size[::-1])+(1,)
                prob,dist,points = model.predict_sparse(img,prob_thresh=job["floor"],n_tiles=ntiles,show_tile_progress=False)
                seconds = time.monotonic()-start
                if job["cache"]:
                    cache.parent.mkdir(parents=True,exist_ok=True)
                    tmp = cache.with_suffix(".partial.npz")
                    np.savez(tmp,prob=prob,dist=dist,points=points,seconds=seconds)
                    tmp.replace(cache)
        for out in outputs:
            start = time.monotonic()
            valid = prob>out["probability"]
            labels,_ = model._instances_from_prediction(size[::-1],prob[valid],dist[valid],points=points[valid],
                                prob_thresh=out["probability"],nms_thresh=out["nms"])
            if labels.max()>65535:
                raise ValueError("Tile label overflow")
            mask = Image.fromarray(labels.astype(np.uint16))
            if mask.size != wh:
                mask = mask.resize(wh,Image.Resampling.NEAREST)
            path = Path(out["path"])
            path.parent.mkdir(parents=True,exist_ok=True)
            mask.save(path,compress_level=1)
            elapsed = seconds + time.monotonic()-start
            tmp = path.with_suffix(".time.tmp")
            tmp.write_text(str(elapsed))
            tmp.replace(out["path"]+".time")


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()))

