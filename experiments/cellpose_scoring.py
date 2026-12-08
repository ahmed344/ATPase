"""Use the published C1 landmark and rasterized-outline scorers at native coordinates."""

import json

import cv2
import numpy as np
import pandas as pd

from atpase.config import settings, study_path
from atpase.images import image_id, read_level, sections
from atpase.storage import digest
from atpase.measurement import physical_geometry

CENTROIDS = ["centroid_x_level0_px", "centroid_y_level0_px"]


def score_outlines(mask, polygons, counts):
    rows = []
    for polygon in polygons:
        vertices = np.array(polygon["xy_native"], np.int32)
        x, y, w, h = cv2.boundingRect(vertices)
        reference = np.zeros((h, w), np.uint8)
        cv2.fillPoly(reference, [vertices - [x, y]], 1)
        ids, shared = np.unique(mask[y:y+h, x:x+w][reference > 0], return_counts=True)
        shared, ids = shared[ids != 0], ids[ids != 0]
        label, iou = 0, 0.0
        if len(ids):
            overlaps = shared / (reference.sum() + counts[ids] - shared)
            best = overlaps.argmax()
            label, iou = int(ids[best]), float(overlaps[best])
        rows.append(dict(field=polygon["field"], mark=polygon["mark"], label=label, iou=iou))
    return pd.DataFrame(rows)


def score_landmarks(field, origin, mask, table, method):
    """Match interior probes, counting guard profiles when identifying split and merged labels."""
    x, y = origin
    left, top, right, bottom = field["scoring_box"]
    eligible = {"type_1", "type_2", "ambiguous"}
    matches, owners, ineligible_ids = [], {}, set()
    for mark, (kind, *points) in enumerate(field["marks"], 1):
        xx, yy = np.array(points).T
        hits = mask[y + yy, x + xx]
        ids = set(map(int, hits)) - {0}
        matches.append((ids, bool((hits == 0).any())))
        if kind in eligible:
            for label in ids:
                owners.setdefault(label, set()).add(mark)
        else:
            ineligible_ids.update(ids)

    centers = table[CENTROIDS].to_numpy()
    inside = ((centers[:, 0] >= x + left) & (centers[:, 0] < x + right) &
              (centers[:, 1] >= y + top) & (centers[:, 1] < y + bottom))
    extra = set(table.label[inside]).difference(owners)
    merged, details = set(), []
    count = dict(run=method, reference_fibers=0, single=0, missed=0, partial=0, split=0,
                 merged_profiles=0, merged_objects=0)
    for mark, ((kind, (cx, cy), *_), (ids, part_missing)) in enumerate(zip(field["marks"], matches), 1):
        if kind not in eligible or not (left <= cx < right and top <= cy < bottom):
            continue
        count["reference_fibers"] += 1
        shared = {label for label in ids if len(owners[label]) > 1 or label in ineligible_ids}
        merged.update(shared)
        split = len(ids) > 1
        if shared or split:
            count["merged_profiles"] += bool(shared)
            count["split"] += split
            detection = "+".join(name for name, flag in (("split", split), ("merge", shared)) if flag)
        else:
            detection = "missed" if not ids else "partial" if part_missing else "single"
            count[detection] += 1
        details.append(dict(run=method, field=field["field"], mark=mark, x=x+cx, y=y+cy,
                            reference_type=kind, labels=" ".join(map(str, sorted(ids))),
                            detection=detection, call="", outcome=detection))
    count["merged_objects"] = len(merged)
    return count, pd.DataFrame(details), extra


def fast_fields(role):
    search = study_path("fast_myo_outlines")
    dev = json.loads((study_path("fast_myo_marks") / "reference.json").read_text())
    ident = dev["image_id"]
    if role == "development":
        ref = dev
        path = next(p for s, p in sections() if s == "Fast Myo" and image_id(p) == ident)
        _, _, (factor, fy) = read_level(path, ref["level"])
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
                "image_id": ident,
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
    folder = study_path("sam_reference")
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
    hx, hy = (round(settings("cellpose_sam")["halo_um"] / p) for p in scales)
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
    row, detail, extra = score_landmarks(f, origin, mask, table, method)
    uncertain = {int(mask[y + origin[1], x + origin[0]]) for x, y in f["uncertain"]}
    extra_ids = extra - uncertain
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
