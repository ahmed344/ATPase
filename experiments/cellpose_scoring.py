"""Use the published C1 landmark and rasterized-outline scorers at native coordinates."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd

from atpase.config import pilot_id, settings, study_path
from atpase.measurement import physical_geometry
from experiments.cellpose_fields import digest
from experiments.native_review import score_outlines
from experiments.pilot_review import score_reference


def fast_fields(role):
    search = study_path("search")
    if role == "development":
        ref = json.loads((study_path("pilot") / "review/reference.json").read_text())
        info = json.loads((study_path("native") / "images" / pilot_id() / "section.json").read_text())
        if ref["level"] != info["reference_level"]:
            raise ValueError("Development landmark level differs from published section")
        factor, fy = info["reference_downsample_xy"]
        if factor != fy:
            raise ValueError("Historical C1 landmark grid must be square")
        polys = []
        seen = set()
        for d in ("sampled_development", "development_contours"):
            for p in json.loads((search / d / "outlines.json").read_text())["polygons"]:
                if (p["field"], p["mark"]) not in seen:
                    polys.append(p)
                    seen.add((p["field"], p["mark"]))
    else:
        folder = search / "reserved"
        for name, expected in json.loads((folder / "locked.json").read_text())["sha256"].items():
            if digest(folder / name) != expected:
                raise ValueError(f"Reserved reference differs: {name}")
        ref = json.loads((folder / "reference.json").read_text())
        polys = json.loads((folder / "outlines.json").read_text())
        factor = 1
    fields = []
    for name, f in ref["fields"].items():
        origin = (np.array(f["origin"]) * factor).tolist()
        marks = [[kind, *(np.array(pts) * factor).tolist()] for kind, *pts in f["marks"]]
        fields.append(
            {
                "field": name,
                "image_id": pilot_id(),
                "origin": origin,
                "side": ref["side"] * factor,
                "scoring_box": (np.array(ref["scoring_box"]) * factor).tolist(),
                "marks": marks,
                "polygons": [p for p in polys if p["field"] == name],
                "role": role,
                "stain": "Fast Myo",
                "specimen": "C1",
                "uncertain": [],
            }
        )
    return fields


def blinded_fields():
    folder = study_path("cellpose_pilot")
    for name, expected in json.loads((folder / "annotation_lock.json").read_text())["sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Blinded annotation file differs: {name}")
    fields = json.loads((folder / "annotations.json").read_text())["fields"]
    for f in fields:
        f.update(marks=[], polygons=[], uncertain=[])
        for p in f["profiles"]:
            center = np.array(p["xy_native"])
            local = (center - f["origin"]).tolist()
            if p["decision"] == "uncertain":
                f["uncertain"].append(local)
                continue
            kind = "ambiguous" if p["decision"] == "eligible" else "ineligible"
            pts = [local]
            if "xy_outline_native" in p:
                poly = np.array(p["xy_outline_native"], np.int32)
                # Interior probes in the four cardinal directions expose splits on traced profiles.
                for axis, sign in [(0, 1), (0, -1), (1, 1), (1, -1)]:
                    target = poly[(sign * poly[:, axis]).argmax()]
                    point = ((center + target) // 2).astype(int)
                    if cv2.pointPolygonTest(poly, point.tolist(), False) > 0:
                        pts.append((point - f["origin"]).tolist())
                f["polygons"].append(
                    {"field": f["field"], "mark": len(f["marks"]) + 1, "xy_native": poly.tolist()}
                )
            f["marks"].append([kind, *pts])
    return fields


def field_box(f, shape, scales):
    x, y = f["origin"]
    hx, hy = (round(settings("segmentation")["halo_um"] / p) for p in scales)
    l, t = max(0, x - hx), max(0, y - hy)
    r, b = min(shape[1], x + f["side"] + hx), min(shape[0], y + f["side"] + hy)
    for p in f["polygons"]:
        xx, yy = np.array(p["xy_native"]).T
        l, t, r, b = (
            min(l, int(xx.min())),
            min(t, int(yy.min())),
            max(r, int(xx.max()) + 1),
            max(b, int(yy.max()) + 1),
        )
    return l, t, r - l, b - t


def evaluate_field(f, mask, table, scales, offset, method):
    """Mask window and table centroids share an origin. Full object sizes remain in the table."""
    origin = np.subtract(f["origin"], offset)
    reference = {
        "scoring_box": f["scoring_box"],
        "fields": {f["field"]: {"origin": origin, "marks": f["marks"]}},
    }
    with TemporaryDirectory() as work:
        totals, detail = score_reference(reference, {method: (mask, table)}, 1, Path(work))
        extra = pd.read_csv(Path(work) / "extra_detections.csv")
    row = totals.iloc[0].to_dict()
    uncertain = {int(mask[y + origin[1], x + origin[0]]) for x, y in f["uncertain"]}
    extra_ids = set(extra.label) - uncertain
    involved = set()
    if len(detail):
        for s in detail.loc[detail.detection != "single", "labels"]:
            involved.update(map(int, s.split()))
    row.update(
        extra=len(extra_ids), fp=len(extra_ids | involved), fn=row["reference_fibers"] - row["single"]
    )
    if len(detail):
        detail["x"] += offset[0]
        detail["y"] += offset[1]
    polys = [dict(p, xy_native=(np.array(p["xy_native"]) - offset).tolist()) for p in f["polygons"]]
    sizes = table.set_index("label")
    counts = np.zeros(max(int(mask.max()), int(table.label.max()) if len(table) else 0) + 1, np.int64)
    counts[table.label.to_numpy(int)] = np.rint(table.area_um2 / np.prod(scales)).astype(int)
    overlap = score_outlines(mask, polys, counts)
    measures = []
    owners = {}
    for i, (_, *pts) in enumerate(f["marks"], 1):
        for x, y in pts:
            k = int(mask[y + origin[1], x + origin[0]])
            if k:
                owners.setdefault(k, set()).add(i)
    for p, o in zip(polys, overlap.itertuples()):
        poly = np.array(p["xy_native"], np.int32)
        x, y, w, h = cv2.boundingRect(poly)
        region = np.zeros((h, w), np.uint8)
        cv2.fillPoly(region, [poly - [x, y]], 1)
        area = region.sum() * np.prod(scales)
        feret = physical_geometry(region, *scales)[0]
        # A trace can sit outside the scoring box. Require a unique outline
        # and a center hit for signed morphology errors. All traces enter IoU.
        pair = (
            o.label > 0
            and owners.get(o.label) == {p["mark"]}
            and int((overlap.label == o.label).sum()) == 1
        )
        if pair:
            cx, cy = f["marks"][p["mark"] - 1][1]
            pair = mask[cy + origin[1], cx + origin[0]] == o.label
        a = sizes.at[o.label, "area_um2"] - area if pair else np.nan
        d = sizes.at[o.label, "min_feret_um"] - feret if pair else np.nan
        measures.append(
            {
                "mark": p["mark"],
                "label": o.label,
                "iou": o.iou,
                "reference_area_um2": area,
                "reference_feret_um": feret,
                "area_error_um2": a,
                "feret_error_um": d,
                "abs_area_error_um2": abs(a),
                "abs_feret_error_um": abs(d),
                "paired": int(pair),
            }
        )
    keys = {
        "stain": f["stain"],
        "specimen": f["specimen"],
        "image_id": f["image_id"],
        "role": f["role"],
        "field": f["field"],
        "method": method,
    }
    return (
        {**keys, **row},
        [{**keys, **r} for r in measures],
        [{**keys, **r} for r in detail.to_dict("records")],
    )


def rates(df):
    tp, fp, fn = (df[c].sum() for c in ("single", "fp", "fn"))
    return {
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
    }
