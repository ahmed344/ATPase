"""Freeze the H&E small-profile cohort and record blinded native-image decisions."""

import argparse
import json
import shutil

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import tifffile

from atpase.config import config, parse_args, settings, study_path
from atpase.images import boundaries, read_window
from atpase.sam_analysis import folder, inventory
from atpase.sam_inputs import verified_csv, verify_hash
from atpase.storage import digest, populate, write_json


OUTCOMES = {
    "n": ("exclude", "Nuclear staining without a whole-fiber boundary"),
    "d": ("exclude", "Debris without a whole-fiber boundary"),
    "i": ("exclude", "Internal fragment within a larger profile"),
    "f": ("keep", "Distinct whole-fiber boundary"),
    "a": ("keep", "Ambiguous small profile; whole fiber remains possible"),
}
PER_SHEET = 64


def small_review(root):
    return root / "reviewed" / "small_profiles"


def sources():
    return [(path, folder(study_path("sam_before_he_small_review"), stain, path))
            for stain, path in inventory() if stain == "H&E"
            and path.parent.name.split()[0] in config().values.get("extension", {}).get("new", settings("specimens"))]


def freeze(root):
    baseline = study_path("sam_before_he_small_review")
    verification = baseline / "verification.json"
    proof = json.loads(verification.read_text())["primary_sha256"]
    work = small_review(root)
    with populate(work / "frozen") as stage:
        if stage is None:
            manifest = json.loads((work / "frozen/manifest.json").read_text())
            verify_hash(verification, manifest["baseline_sha256"])
            verify_hash(work / "frozen/candidates.csv", manifest["candidates_sha256"])
            return
        tables = []
        total = 0
        for path, src in sources():
            prefix = src.relative_to(baseline)
            verify_hash(src/"section.json", proof[str(prefix/"section.json")])
            record = json.loads((src/"section.json").read_text())
            table = verified_csv(src/"measurements.csv", proof[str(prefix/"measurements.csv")])
            total += len(table)
            candidates = table[table.area_um2 < settings("he_cleanup")["small_area_um2"]].copy()
            mask_hash = proof[str(prefix/"fibers.ome.tif")]
            verify_hash(src/"fibers.ome.tif", mask_hash)
            verify_hash(path, record["signature"]["source_sha256"])
            candidates["mask_sha256"] = mask_hash
            candidates["image_sha256"] = record["signature"]["source_sha256"]
            tables.append(candidates)
        frame = pd.concat(tables, ignore_index=True)
        if "extension" in config().values:
            if [total, len(frame)] != settings("extension")["small_inventory"]:
                raise ValueError("Unexpected extension small-profile inventory")
        elif (total != 93322 or len(frame) != 5323 or frame.image_id.nunique() != 14
              or frame.specimen.eq("P1").sum() != 83):
            raise ValueError("Unexpected original cohort")
        if frame.duplicated(["image_id", "label"]).any():
            raise ValueError("Unexpected baseline or small-profile candidate inventory")
        frame.insert(0, "candidate", np.arange(1, len(frame)+1))
        frame.to_csv(stage/"candidates.csv", index=False)
        write_json(stage/"manifest.json", {"baseline_sha256": digest(verification),
                   "candidates_sha256": digest(stage/"candidates.csv")})


def make_sheets(root):
    freeze(root)
    work = small_review(root)
    with populate(work/"sheets") as stage:
        if stage is None:
            return
        frame = pd.read_csv(work/"frozen/candidates.csv")
        crops = []
        hashes = {}
        for path, src in sources():
            with (tifffile.TiffFile(path) as raw, path.open("rb") as stream,
                  tifffile.TiffFile(src/"fibers.ome.tif") as labels, (src/"fibers.ome.tif").open("rb") as masks):
                page = raw.pages[0]
                for row in frame[frame.image_id == src.name].itertuples():
                    # Preserve every native pixel. Expand the window if the outline approaches its edge.
                    side = 78
                    while True:
                        w, h = min(side, page.imagewidth), min(side, page.imagelength)
                        x = int(np.clip(round(row.centroid_x_level0_px-w/2), 0, page.imagewidth-w))
                        y = int(np.clip(round(row.centroid_y_level0_px-h/2), 0, page.imagelength-h))
                        local = read_window(labels.pages[0], masks, x, y, w, h) == row.label
                        yy, xx = np.where(local)
                        if not len(xx):
                            raise ValueError(f"Missing native profile {src.name} #{row.label}")
                        if ((x == 0 or xx.min() >= 10) and (y == 0 or yy.min() >= 10)
                                and (x+w == page.imagewidth or w-xx.max() > 10)
                                and (y+h == page.imagelength or h-yy.max() > 10)):
                            break
                        side += 24
                    rgb = read_window(page, stream, x, y, w, h)
                    overlay = rgb.copy()
                    overlay[boundaries(local) > 0] = (15, 235, 206)
                    crops.append((row.candidate, Image.fromarray(rgb), Image.fromarray(overlay)))
                    if len(crops) == PER_SHEET or row.candidate == len(frame):
                        cell = max(im.width for _, im, _ in crops)
                        canvas = Image.new("RGB", (8*(2*cell+4), ((len(crops)+7)//8)*(cell+16)), "white")
                        draw = ImageDraw.Draw(canvas)
                        for i, (number, original, outlined) in enumerate(crops):
                            left, top = (i%8)*(2*cell+4), (i//8)*(cell+16)
                            draw.text((left+2, top), str(number), fill="black")
                            canvas.paste(original, (left, top+15))
                            canvas.paste(outlined, (left+original.width, top+15))
                        name = f"{(row.candidate-1)//PER_SHEET+1:03}.png"
                        canvas.save(stage/name)
                        hashes[name] = digest(stage/name)
                        crops.clear()
        write_json(stage/"manifest.json", {"candidates_sha256": digest(work/"frozen/candidates.csv"),
                                         "sha256": hashes})


def sheet_rows(work, number):
    name = f"{number:03}.png"
    manifest = json.loads((work/"sheets/manifest.json").read_text())
    verify_hash(work/"sheets"/name, manifest["sha256"][name])
    table = verified_csv(work/"frozen/candidates.csv", manifest["candidates_sha256"])
    return table[(table.candidate-1)//PER_SHEET+1 == number].copy(), manifest["sha256"][name]


def record_sheet(root, number, codes, reviewer):
    work = small_review(root)
    table, sheet_hash = sheet_rows(work, number)
    codes = "".join(codes.split())
    if not reviewer.strip() or len(codes) != len(table) or set(codes).difference(OUTCOMES):
        raise ValueError(f"Enter one visual decision per image, in order ({len(table)} required)")
    table["visual_code"] = list(codes)
    table["reviewer"] = reviewer
    table["sheet_sha256"] = sheet_hash
    with populate(work/"decisions"/f"{number:03}") as stage:
        path = work/"decisions"/f"{number:03}"/"decisions.csv"
        if stage is None:
            pd.testing.assert_frame_equal(pd.read_csv(path, float_precision="round_trip"), table.reset_index(drop=True))
        else:
            table.to_csv(stage/"decisions.csv", index=False)


def visual_decisions(root):
    work = small_review(root)
    freeze(root)
    sheets = sorted((work/"sheets").glob("*.png"))
    expected = {p.stem for p in sheets}
    recorded = {p.parent.name for p in (work/"decisions").glob("*/decisions.csv")}
    if expected != recorded:
        raise ValueError(f"Visual decision sheets differ: missing {sorted(expected-recorded)}, extra {sorted(recorded-expected)}")
    chunks = []
    for path in sheets:
        number = int(path.stem)
        expected, sha = sheet_rows(work, number)
        signed = pd.read_csv(work/"decisions"/path.stem/"decisions.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(expected.reset_index(drop=True), signed[expected.columns], check_exact=True)
        if (not signed.sheet_sha256.eq(sha).all() or not signed.visual_code.isin(OUTCOMES).all()
                or not signed.reviewer.fillna("").str.strip().ne("").all()):
            raise ValueError(f"Invalid visual decisions for sheet {number}")
        chunks.append(signed)
    decisions = pd.concat(chunks, ignore_index=True)
    frozen = pd.read_csv(work/"frozen/candidates.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(decisions[frozen.columns], frozen, check_exact=True)
    return decisions


def build(root):
    """Rebuild the two publications from the archived masks and completed blind review."""
    import cv2
    from atpase.sam_analysis import infer
    from atpase.sam_panels import previews
    from atpase.sam_publication import finish

    baseline = study_path("sam_before_he_small_review")
    if root.resolve() in (baseline.resolve(), study_path("cellpose_analysis").resolve()):
        raise ValueError("Build the H&E review in a separate staging directory")
    visual_decisions(root)
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    crops = inventory()
    infer(root, crops, baseline)
    previews(root, crops)
    for sub in ("inputs", "images/Fast_Myo"):
        with populate(root/"reviewed"/sub) as temp:
            if temp is not None:
                shutil.copytree(baseline/"reviewed"/sub, temp, dirs_exist_ok=True)
    finish(root, crops, "run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "record", "build"])
    parser.add_argument("--sheet", type=int)
    parser.add_argument("--codes")
    parser.add_argument("--reviewer")
    args = parse_args(parser)
    root = study_path("sam_he_review_stage")
    if args.action == "prepare":
        make_sheets(root)
    elif args.action == "build":
        build(root)
    elif args.sheet and args.codes and args.reviewer:
        record_sheet(root, args.sheet, args.codes, args.reviewer)
    else:
        parser.error("record requires --sheet, --codes and --reviewer")
