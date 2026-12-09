"""Publish native whole-section detections and registered full-extent overlays."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from atpase.config import settings
from atpase.images import boundaries, read_level, read_mask, save_mask
from atpase.sam import stitch_tiles
from atpase.storage import digest, populate, write_json
from .detectors import measurements, run
from .fields import cfg, fingerprint, read_json, root
from .scoring import XY, assign_fibers


def tile_boxes(shape, pitch):
    h,w = shape
    cw,ch = np.maximum(1,np.rint(cfg()["core_um"]/np.asarray(pitch)).astype(int))
    hx,hy = np.ceil(cfg()["halo_um"]/np.asarray(pitch)).astype(int)
    for y in range(0,h,ch):
        for x in range(0,w,cw):
            r,b = min(x+cw,w),min(y+ch,h)
            yield tuple(map(int,(x,y,r,b,max(0,x-hx),max(0,y-hy),min(w,r+hx),min(h,b+hy))))


def product_dir(method, variant, ident):
    return root()/("sections" if variant=="tuned" else "baselines")/method/ident


def run_tiles(method, params, tiles, work):
    cores = sorted(os.sched_getaffinity(0))
    # QuPath parallelizes within an image. Give independent tile jobs disjoint
    # cores and heaps, then stitch all outputs in their original raster order.
    jobs = min(max(1, len(tiles)), max(1, len(cores)//3))
    if method != "watershed" or jobs == 1:
        return run(method, params, tiles, work)
    budget = settings("runtime")
    heap = max(1, int(budget["memory_gb"] * len(cores) / budget["cpu_limit"] / jobs * .7))
    previous = os.environ.get("_JAVA_OPTIONS")
    os.environ["_JAVA_OPTIONS"] = f"{previous or ''} -Xmx{heap}g".strip()
    def batch(i):
        os.sched_setaffinity(0, cores[i::jobs])
        run(method, params, tiles[i::jobs], work/str(i))
    start = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(batch, range(jobs)))
    finally:
        if previous is None:
            os.environ.pop("_JAVA_OPTIONS")
        else:
            os.environ["_JAVA_OPTIONS"] = previous
    return time.monotonic() - start


def overlay(path, section, labels):
    rgb,_,stride = read_level(section["path"],1)
    # Downsample edge occupancy rather than sparse integer labels.
    for y in range(0,len(rgb),256):
        top = y*stride[1]
        bottom = min(len(labels),(y+256)*stride[1])
        edge = boundaries(labels[max(0,top-1):bottom])[int(top>0):]
        view = rgb[y:y+256]
        # A partial final block has the same source origin as the pyramid.
        padded = np.pad(edge, ((0,view.shape[0]*stride[1]-edge.shape[0]),
                               (0,view.shape[1]*stride[0]-edge.shape[1])), mode="edge")
        blocks = padded.reshape(view.shape[0],stride[1],view.shape[1],stride[0])
        alpha = blocks.mean(axis=(1,3), dtype=np.float32)
        alpha = np.minimum(.95,1.9*alpha[:,:,None])
        view[:] = view*(1-alpha) + np.array([0,245,200])*alpha
    Image.fromarray(rgb).save(path,quality=92,subsampling=0)
    ratio = min(1, 1000/max(rgb.shape[:2]))
    preview = cv2.resize(rgb, (max(1,round(rgb.shape[1]*ratio)), max(1,round(rgb.shape[0]*ratio))),
                         interpolation=cv2.INTER_AREA)
    Image.fromarray(preview).save(path.with_name("preview.jpg"),quality=90)


def infer_section(method, variant, ident, section, record):
    params = record["selected"]["params"] if variant=="tuned" else cfg()[method]["baseline"]
    dest = product_dir(method,variant,ident)
    signature = fingerprint([record["signature"],params,section["source_hash"],section["mask_hash"],
                             {n:digest(Path(__file__).with_name(n)) for n in ("inference.py","detectors.py")},
                             digest(Path(__file__).resolve().parents[2]/"atpase/sam.py")])
    with populate(dest) as stage:
        if stage:
            with TemporaryDirectory(dir=stage) as tmp:
                work = Path(tmp)
                rgb,pitch,_ = read_level(section["path"],0)
                tiles, boxes = [], []
                for i,box in enumerate(tile_boxes(section["shape"],pitch)):
                    x,y,r,b,l,t,u,v = box
                    patch = rgb[t:v,l:u]
                    if np.all(patch == 255):
                        continue
                    source = work/f"{i}.bmp"
                    Image.fromarray(patch).save(source)
                    tiles.append(dict(image=str(source),output=str(work/f"{i}.labels.png"),pitch=pitch))
                    boxes.append(box)
                del rgb
                elapsed = run_tiles(method,params,tiles,work)
                def patches():
                    for box,tile in zip(boxes,tiles):
                        with Image.open(tile["output"]) as image:
                            yield (*box[:6], np.asarray(image,dtype=np.int32))
                seams = []
                mask = stitch_tiles(section["shape"],patches(),cfg()["seam_iou"],seams)
                nuclei = measurements(mask)
                nuclei["section_id"] = ident
                nuclei["specimen"] = section["person"]
                nuclei["area_um2"] = nuclei.pixels*np.prod(pitch)
                offset = list(map(int,section["path"].name.split(".")[0].split("_")))
                nuclei[["slide_x_level0_px","slide_y_level0_px"]] = nuclei[XY].to_numpy()+offset
                fibers = read_mask(section["mask"])
                widths = section["fibers"].set_index("label").min_feret_um.to_dict()
                assignments = assign_fibers(nuclei[XY],fibers,widths,pitch,cfg()["exterior_um"])
                del fibers
                nuclei = nuclei.join(assignments).rename(columns={"x":"x_level0_px","y":"y_level0_px"})
                nuclei.to_csv(stage/"nuclei.csv",index=False)
                artifacts = ["nuclei.csv"]
                if variant == "tuned":
                    save_mask(stage/"nuclei.ome.tif",mask,pitch)
                    overlay(stage/"overlay.jpg",section,mask)
                    pd.DataFrame(seams, columns=["label","old_x","old_y","new_x","new_y"]).to_csv(
                        stage/"seams.csv.gz",index=False)
                    artifacts += ["nuclei.ome.tif","overlay.jpg","preview.jpg","seams.csv.gz"]
                write_json(stage/"section.json",dict(signature=signature,params=params,section=ident,
                           pitch=pitch,shape=section["shape"],source=section["source_hash"],fiber_mask=section["mask_hash"],
                           n=len(nuclei),tiles=len(tiles),seam_pairs=len(seams),unreconciled_seam_pairs=0,
                           seconds=elapsed,sha256={name:digest(stage/name) for name in artifacts}))
    if read_json(dest/"section.json")["signature"] != signature:
        raise ValueError(f"Incompatible inference checkpoint: {dest}")
    print(method,variant,ident,flush=True)
