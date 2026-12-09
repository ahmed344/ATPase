"""Run in the isolated StarDist environment. Exchange only JSON and image files."""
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


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    model = StarDist2D.from_pretrained("2D_versatile_he")
    info = {"software": {k:version(k) for k in ("stardist","tensorflow","csbdeep","tf-keras")},
            "model":"2D_versatile_he", "files":{}}
    for name in ("config.json","weights_best.h5","thresholds.json"):
        info["files"][name] = hashlib.sha256((model.logdir/name).read_bytes()).hexdigest()
    Path(job["identity"]).write_text(json.dumps(info))
    p = job["params"]
    if not job["tiles"]:
        return
    for tile in job["tiles"]:
        with Image.open(tile["image"]) as source:
            w, h = source.size
            size = tuple(max(1, round(n*s/p["pitch"])) for n,s in zip((w,h),tile["pitch"])) if p["pitch"] else (w,h)
            cache = Path(tile["cache"]) if tile.get("cache") else None
            if cache and cache.is_file():
                with np.load(cache, allow_pickle=False) as saved:
                    prob, dist, points = (saved[k] for k in ("prob","dist","points"))
                    model_seconds = float(saved["seconds"])
            else:
                start = time.monotonic()
                rgb = source.convert("RGB")
                if size != (w,h):
                    rgb = rgb.resize(size,Image.Resampling.BILINEAR)
                img = normalize(np.asarray(rgb, dtype=np.float32)/255, 1, 99.8)
                # Retain exactly the published sparse candidates at the lowest tested
                # probability, so subsequent probability/NMS combinations reuse them.
                tiles = tuple(max(1, int(np.ceil(n/768))) for n in size[::-1]) + (1,)
                prob, dist, points = model.predict_sparse(img, prob_thresh=job["prob_floor"] if cache else p["probability"],
                                                          n_tiles=tiles, show_tile_progress=False)
                model_seconds = time.monotonic()-start
                if cache:
                    cache.parent.mkdir(parents=True,exist_ok=True)
                    temp = cache.with_suffix(".partial.npz")
                    np.savez(temp,prob=prob,dist=dist,points=points,seconds=model_seconds)
                    temp.replace(cache)
        start = time.monotonic()
        valid = prob > p["probability"]
        labels,_ = model._instances_from_prediction(size[::-1],prob[valid],dist[valid],points=points[valid],
                                                     prob_thresh=p["probability"],nms_thresh=p["nms"])
        if labels.max() > 65535:
            raise ValueError("Too many nuclei in one tile")
        mask = Image.fromarray(labels.astype(np.uint16))
        if mask.size != (w,h):
            mask = mask.resize((w,h),Image.Resampling.NEAREST)
        mask.save(tile["output"])
        Path(tile["output"]+".time").write_text(str(model_seconds+time.monotonic()-start))


if __name__ == "__main__":
    main()
