"""Reconcile a cleaned H&E publication with its predecessor and locked reference fields."""

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from atpase.config import parse_args, settings
from atpase.he_cleanup import screen_section
from atpase.images import outlined, read_level, read_mask
from atpase.measurement import REASONS
from atpase.sam_analysis import folder, inventory
from atpase.storage import digest
from experiments.cellpose_scoring import CENTROIDS, blinded_fields, evaluate_field, field_box


def compare_fields(fields, before, after, original, kept, scales):
    rows = []
    for field in fields:
        x, y, w, h = field_box(field, before.shape, scales)
        row = dict(image_id=field["image_id"], role=field["role"], field=field["field"])
        detections = {}
        for name, mask, table in (("before", before, original), ("after", after, kept)):
            local = table.copy()
            local[CENTROIDS] -= [x, y]
            counts, _, detail = evaluate_field(field, mask[y:y+h, x:x+w], local, scales, (x, y), name)
            detections[name] = {d["mark"]: d["detection"] for d in detail}
            row.update({name+"_"+k: counts[k] for k in ("extra", "fp", "single", "reference_fibers")})
        if detections["before"] != detections["after"]:
            raise ValueError(f"Detection of a reference fiber changed in {field['field']}")
        rows.append(row)
    return rows


def p1_panel(path, output, removed, before, after, old_excluded, new_excluded):
    rgb, scales, (rx, ry) = read_level(path, settings("he_cleanup")["level"])
    side = round(settings("review")["field_side_um"] / scales[0])
    xy = removed[CENTROIDS].to_numpy() / [rx, ry]
    bins, counts = np.unique((xy // side).astype(int), axis=0, return_counts=True)
    x, y = np.minimum(bins[counts.argmax()] * side, [rgb.shape[1]-side, rgb.shape[0]-side])
    box = np.s_[y:y+side, x:x+side]
    raw = rgb[box]
    views = [raw]
    for mask, excl in ((before, old_excluded), (after, new_excluded)):
        views.append(outlined(raw, mask[::ry, ::rx][box], excl[::ry, ::rx][box]))
    size = 2*side
    panel = Image.new("RGB", (3*size, size+32), "white")
    draw = ImageDraw.Draw(panel)
    for i, (title, view) in enumerate(zip(("P1 · H&E stain", "Before cleanup", "After cleanup · orange = excluded"), views)):
        panel.paste(Image.fromarray(view).resize((size, size), Image.Resampling.NEAREST), (i*size, 32))
        draw.text((i*size+8, 8), title, fill="black")
    panel.save(output, quality=94, subsampling=0)


def compare_publications(before_root, after_root, evidence):
    fields = [f for f in blinded_fields() if f["stain"] == "H&E" and f["role"] in ("reserved", "audit")]
    counts, scores = [], []
    for stain, path in inventory():
        if stain != "H&E":
            continue
        src, dest = (folder(root, stain, path) for root in (before_root, after_root))
        original, kept = (pd.read_csv(d/"measurements.csv", float_precision="round_trip") for d in (src, dest))
        removed = original[~original.label.isin(kept.label)]
        pd.testing.assert_frame_equal(original[~original.label.isin(removed.label)].reset_index(drop=True),
                                      kept, check_exact=True)
        old, new = (pd.read_csv(d/"exclusions.csv").set_index("label") for d in (src, dest))
        pd.testing.assert_frame_equal(old, new.loc[old.index])
        added = new.drop(old.index)
        if (set(removed.label) != set(added.index) or not added.reason.isin([REASONS[13], REASONS[14]]).all()
                or (removed.area_um2 > settings("he_cleanup")["max_area_um2"]).any()):
            raise ValueError(f"Inconsistent H&E exclusion records: {dest}")
        before, after = (read_mask(d/"fibers.ome.tif") for d in (src, dest))
        cleanup = json.loads((dest/"section.json").read_text())["signature"]["he_cleanup"]
        replay = screen_section(path, before, original, cleanup).set_index("label")
        pd.testing.assert_frame_equal(replay.sort_index(), added.sort_index())
        old_excluded, new_excluded = (read_mask(d/"excluded.ome.tif") for d in (src, dest))
        lut = np.zeros(int(before.max())+1, bool)
        lut[removed.label] = True
        for y in range(0, len(before), 256):
            block = before[y:y+256]
            drop = lut[block]
            np.testing.assert_array_equal(after[y:y+256], np.where(drop, 0, block))
            np.testing.assert_array_equal(new_excluded[y:y+256], np.where(drop, block, old_excluded[y:y+256]))
        section = json.loads((src/"section.json").read_text())["signature"]
        scores.extend(compare_fields([f for f in fields if f["image_id"] == src.name], before, after,
                                     original, kept, section["pixel_size_xy_um"]))
        if section["specimen"] == "P1":
            note = json.loads((before_root/"reviewed/inputs/HE"/(src.name+".json")).read_text())
            signed = {int(k) for k, why in note["exclude"].items() if "nucleus or small internal fragment" in why.lower()}
            if len(signed) != 13 or not signed.issubset(removed.label):
                raise ValueError("Expected the 13 signed P1 artifacts to be excluded")
            output = evidence / dest.relative_to(after_root) / "panels" / "cleanup_comparison.jpg"
            output.parent.mkdir(parents=True, exist_ok=True)
            p1_panel(path, output, removed, before, after, old_excluded, new_excluded)
        counts.append(dict(image_id=src.name, before=len(original), after=len(kept), removed=len(removed),
                           nuclear=sum(added.reason == REASONS[13]), debris=sum(added.reason == REASONS[14])))
        del before, after, old_excluded, new_excluded
    scores = pd.DataFrame(scores)
    if len(scores) != len(fields) or scores.after_fp.sum() >= scores.before_fp.sum():
        raise ValueError("Held-out false detections did not decrease")
    pd.DataFrame(counts).to_csv(evidence/"he_cleanup_counts.csv", index=False)
    scores.to_csv(evidence/"he_cleanup_validation.csv", index=False)


def verify(before_root, after_root):
    if before_root.resolve() == after_root.resolve():
        raise ValueError("Expected distinct baseline and cleaned publications")
    with (after_root/".publication.lock").open("a") as lock, TemporaryDirectory(dir=after_root) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evidence = Path(tmp)
        compare_publications(before_root, after_root, evidence)
        marker = after_root / "verification.json"
        proof = json.loads(marker.read_text())["primary_sha256"] if marker.is_file() else None
        for path in evidence.rglob("*"):
            if not path.is_file():
                continue
            key = path.relative_to(evidence)
            target = after_root / key
            if proof is None:
                path.replace(target)
            elif digest(path) != proof[str(key)] or digest(target) != proof[str(key)]:
                raise ValueError(f"Cleanup evidence differs from the verified publication: {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parse_args(parser)
    verify(args.before, args.after)
