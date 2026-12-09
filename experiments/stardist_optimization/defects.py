"""Blind dark-patch screening and registered, section-specific defect decisions."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import tifffile

from atpase.config import settings, study_path
from atpase.images import read_level, read_window, save_mask
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, populate, write_json
from experiments.he_nuclei.fields import fingerprint, read_json


def root():
    return study_path("stardist_optimization")


def options():
    return settings("stardist_optimization")


def candidates(rgb, pitch):
    # Median is order-preserving under the monotone intensity-to-OD transform.
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tissue = luma < options()["glass_luma"]
    kernel = tuple(max(1, round(options()["median_um"] / p / 2) * 2 + 1) for p in pitch)
    if kernel[0] == kernel[1]:
        smooth = cv2.medianBlur(luma, kernel[0])
    else:
        from scipy.ndimage import median_filter
        smooth = median_filter(luma, size=kernel[::-1], mode="nearest")
    od = -np.log((smooth.astype(np.float32) + 1) / 256)
    values = od[tissue]
    dist = np.percentile(values, [0, 25, 50, 75, options()["dark_percentile"], 100]) if values.size else []
    selected = (od >= dist[4]) & (od > np.median(values)) & tissue if values.size else tissue
    n, labels, stats, _ = cv2.connectedComponentsWithStats(selected.astype("uint8"))
    keep = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] * np.prod(pitch) >= options()["min_patch_um2"]) + 1
    lut = np.zeros(n, np.int32)
    lut[keep] = np.arange(1, len(keep)+1)
    return tissue, lut[labels], stats[keep, :4], list(map(float, dist))


def prepare(data):
    dest = root() / "defect_review"
    settings_used = {k:v for k,v in options().items() if k != "repeat_center_um"}
    signature = fingerprint([{i:s["source_hash"] for i,s in data.items()}, settings_used])
    with populate(dest) as stage:
        if stage:
            rng = np.random.default_rng(options()["seed"])
            sections = {}
            for ident in rng.permutation(sorted(data)):
                s = data[ident]
                aid = rng.bytes(8).hex()
                folder = stage / "blind" / aid
                folder.mkdir(parents=True)
                rgb, pitch, stride = read_level(s["path"], options()["defect_level"])
                tissue, labels, boxes, dist = candidates(rgb, pitch)
                np.savez_compressed(stage / (aid+".npz"), labels=labels, tissue=tissue)
                view = Image.fromarray(rgb)
                view.thumbnail((1050, 1050))
                draw = ImageDraw.Draw(view)
                scale = np.array(view.size) / rgb.shape[1::-1]
                records = []
                with tifffile.TiffFile(s["path"]) as tif, s["path"].open("rb") as stream:
                    for idx, (x,y,w,h) in enumerate(boxes, 1):
                        l,t = np.array([x,y]) * stride
                        r,b = np.minimum(np.array([x+w,y+h])*stride, s["shape"][::-1])
                        margin = np.ceil(options()["review_context_um"] / np.array(s["pitch"])).astype(int)
                        left,top = np.maximum(0,(l,t)-margin)
                        right,bottom = np.minimum(s["shape"][::-1],(r,b)+margin)
                        img = read_window(tif.pages[0], stream, left, top, right-left, bottom-top)
                        path = folder / f"{idx:03d}.png"
                        Image.fromarray(img).save(path)
                        records.append(dict(number=idx, xy=[int(left),int(top)], sha256=digest(path)))
                        xy = tuple(np.array([x,y])*scale)
                        draw.rectangle((*xy, *tuple(np.array([x+w,y+h])*scale)),outline="yellow",width=1)
                        draw.text(xy,str(idx),fill="yellow",stroke_width=1,stroke_fill="black")
                view.save(folder/"overview.jpg",quality=92)
                sections[aid] = dict(section=ident, source=s["source_hash"], stride=stride, patches=records,
                    overview=digest(folder/"overview.jpg"), grid=digest(stage/(aid+".npz")), od_quantiles=dist)
            write_json(stage/"manifest.json", dict(binding=signature, sections=sections))
    manifest = read_json(dest/"manifest.json")
    if manifest["binding"] != signature:
        raise ValueError("Defect review inputs changed")
    return manifest


def native_grid(grid, shape, stride):
    # Nearest registered expansion including truncated cells on the last row/column.
    sx, sy = stride
    return grid.repeat(sy, axis=0).repeat(sx, axis=1)[:shape[0], :shape[1]]


def center_values(mask, xy, origin=(0, 0)):
    points = np.floor(np.asarray(xy, dtype=float).reshape(-1, 2) - origin).astype(int)
    if np.any(points < 0) or np.any(points >= mask.shape[::-1]):
        raise ValueError("Center outside registered mask")
    return mask[points[:, 1], points[:, 0]]


def freeze(data, decisions):
    review = root()/"defect_review"
    manifest = read_json(review/"manifest.json")
    records = read_json(decisions)
    if set(records) != set(manifest["sections"]):
        raise ValueError("Require one overview review per anonymous section")
    target = root()/"defects"
    binding = fingerprint([digest(review/"manifest.json"),digest(decisions)])
    with populate(target) as stage:
        if stage:
            locks = {}
            for aid, info in manifest["sections"].items():
                s = data[info["section"]]
                rec = records[aid]
                blind = review/"blind"/aid
                verify_hash(blind/"overview.jpg", info["overview"])
                verify_hash(review/(aid+".npz"), info["grid"])
                if rec["overview_sha256"] != info["overview"] or not rec["overview_note"].strip():
                    raise ValueError(f"Unregistered overview review {aid}")
                with np.load(review/(aid+".npz")) as grid:
                    labels, tissue = grid["labels"], grid["tissue"]
                ids = []
                if set(rec["patches"]) != {str(p["number"]) for p in info["patches"]}:
                    raise ValueError(f"Incomplete candidate review {aid}")
                for p in info["patches"]:
                    n = p["number"]
                    verify_hash(blind/f"{n:03d}.png", p["sha256"])
                    call = rec["patches"][str(n)]
                    if call["sha256"] != p["sha256"] or call["decision"] not in ("exclude","retain") or not call["reason"].strip():
                        raise ValueError(f"Invalid patch decision {aid}/{n}")
                    if call["decision"] == "exclude":
                        ids.append(n)
                defect = np.isin(labels,ids)
                # Additional native polygons permit overview findings or partial patch exclusions.
                mask = native_grid(defect.astype(np.uint8), s["shape"], info["stride"])
                for polygon in rec.get("polygons", []):
                    pts = np.asarray(polygon["xy"])
                    if (pts.ndim != 2 or pts.shape[1] != 2 or len(pts)<3 or not np.issubdtype(pts.dtype,np.integer)
                            or (pts<0).any() or (pts>=s["shape"][::-1]).any() or not polygon["reason"].strip()):
                        raise ValueError("Invalid native defect polygon")
                    cv2.fillPoly(mask,[pts.astype(np.int32)],1)
                folder = stage/info["section"]
                folder.mkdir()
                save_mask(folder/"defect.ome.tif",mask,s["pitch"])
                rgb,_,stride = read_level(s["path"], options()["defect_level"])
                reduced = mask[::stride[1],::stride[0]].astype(bool)
                readable = tissue & ~reduced
                if not readable.any():
                    raise ValueError("No readable tissue for normalization")
                bounds = {k:np.percentile(rgb[readable], [1,99.8], axis=axis).tolist()
                          for k,axis in (("pooled",None),("channel",0))}
                rgb[reduced] = (rgb[reduced]*.45 + np.array([255,200,0])*.55).astype(np.uint8)
                Image.fromarray(rgb).save(folder/"overlay.jpg",quality=92)
                write_json(folder/"decision.json",dict(anonymous_id=aid, review=rec, bounds=bounds,
                    excluded_pixels=int(mask.sum(dtype=np.int64)), pitch=s["pitch"], shape=s["shape"],
                    source=s["source_hash"], od_quantiles=info["od_quantiles"]))
                locks[info["section"]] = {name:digest(folder/name) for name in
                                           ("defect.ome.tif","overlay.jpg","decision.json")}
            write_json(stage/"lock.json",dict(binding=binding, sections=locks))
    if read_json(target/"lock.json")["binding"] != binding:
        raise ValueError("Defect decisions differ from the existing freeze")

