"""Anonymous whole-section QC and native-resolution field views for nuclear position."""
from contextlib import ExitStack

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import tifffile

from atpase.config import settings, study_path
from atpase.images import boundaries, read_level, read_mask, read_window, save_mask, spec
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, populate, write_json
from experiments.he_nuclei.fields import fingerprint, read_json


def root():
    return study_path("he_nuclear_internalization")


def detector():
    return study_path("stardist_optimization")


def section_inputs(ident, s):
    return (s["path"], s["mask"], detector() / "sections" / ident / "nuclei.ome.tif")


def views(paths, boxes):
    with ExitStack() as stack:
        sources = [(stack.enter_context(tifffile.TiffFile(p)).pages[0],
                    stack.enter_context(p.open("rb"))) for p in paths]
        for box in boxes:
            yield [read_window(page, stream, *box) for page, stream in sources]


def outlined(rgb, labels, color):
    arr = rgb.copy()
    arr[boundaries(labels).astype(bool)] = color
    return Image.fromarray(arr)


def make_sheet(paths, boxes, dest):
    n = 190
    sheet = Image.new("RGB", (n * len(boxes), 3*n+20), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (rgb, fibers, nuclei) in enumerate(views(paths, boxes)):
        draw.text((i*n+4, 3), str(i+1), fill="black")
        for j, view in enumerate((Image.fromarray(rgb), outlined(rgb, fibers, (0, 245, 220)),
                                  outlined(rgb, nuclei, (255, 195, 0)))):
            sheet.paste(view.resize((n,n), Image.Resampling.LANCZOS), (i*n, 20+j*n))
    sheet.save(dest, quality=94)


def prepare_field(ident, s, folder):
    cfg = settings("he_nuclear_internalization")
    folder.mkdir()
    rgb, _, _ = read_level(s["path"], 4)
    img = Image.fromarray(rgb)
    img.thumbnail((1000,1000), Image.Resampling.LANCZOS)
    img.save(folder/"overview.jpg", quality=94)
    centers = s["fibers"][["centroid_x_level0_px","centroid_y_level0_px"]].to_numpy()
    dims = np.array(s["shape"][::-1])
    side = np.rint(cfg["qc_window_um"] / np.asarray(s["pitch"])).astype(int)
    boxes = []
    for y in (1/6, 1/2, 5/6):
        for x in (1/6, 1/2, 5/6):
            if len(centers):
                center = centers[np.argmin(np.sum((centers/dims-(x,y))**2, axis=1))]
            else:
                center = dims * (x,y)
            xy = np.clip(np.rint(center-side/2).astype(int), 0, dims-side)
            boxes.append([*map(int,xy), *map(int,side)])
    make_sheet(section_inputs(ident,s), boxes, folder/"fields.jpg")
    files = {f.name:digest(f) for f in folder.iterdir()}
    return dict(section=str(ident), overview_wh=list(img.size), boxes=boxes, files=files)


def prepare(data):
    dest = root() / "review_fields"
    cfg = settings("he_nuclear_internalization")
    binding = fingerprint([[(k, s["source_hash"], s["mask_hash"],
                             digest(detector()/"sections"/k/"section.json")) for k,s in sorted(data.items())],
                           cfg["qc_window_um"], cfg["seed"]])
    with populate(dest) as stage:
        if stage:
            rng = np.random.default_rng(cfg["seed"])
            records = {}
            for idx, ident in enumerate(rng.permutation(sorted(data)), 1):
                aid = f"H{idx:02d}"
                records[aid] = prepare_field(ident,data[ident],stage/aid)
            write_json(stage/"manifest.json", dict(binding=binding, sections=records))
    manifest = read_json(dest/"manifest.json")
    if manifest["binding"] != binding:
        raise ValueError("Anonymous QC fields differ from the current inputs")
    return manifest


def touched(mask, labels):
    """Whole-instance exclusion on any pixel, in bounded row blocks."""
    found = set()
    for y in range(0, len(mask), 256):
        flagged = mask[y:y+256].astype(bool)
        if flagged.any():
            found.update(np.unique(labels[y:y+256][flagged]).tolist())
    return found - {0}


def freeze(data,target=None):
    fields = prepare(data)
    review_path = root()/"qc_decisions.json"
    records = read_json(review_path)
    if set(records) != set(fields["sections"]):
        raise ValueError("Require one blinded QC record per section")
    exp = detector()
    reviewed = study_path("cellpose_analysis")/"reviewed"
    published = read_json(exp/"verification.json")
    verify_hash(exp/"detector/freeze.json", published["detector"])
    verify_hash(exp/"evaluation/publication.json", published["publication"])
    audits_file = exp/"evaluation/error_audit.csv"
    verify_hash(audits_file, read_json(exp/"evaluation/publication.json")["sha256"][audits_file.name])
    audits = pd.read_csv(audits_file, float_precision="round_trip")
    audits = audits[(audits.arm=="optimized_readable") & (audits.tolerance_um==settings("he_nuclei")["match_um"])
                    & (audits.apparent=="FP") & audits.finding.isin(["spurious object","duplicate detection"])]
    dark_lock = read_json(exp/"defects/lock.json")["sections"]
    signed = read_json(reviewed/"verification.json")["he_sections_sha256"]
    archive = study_path("sam_before_he_small_review")
    archived_masks = read_json(archive/"verification.json")["primary_sha256"]
    binding = fingerprint([digest(review_path), fields["binding"], dark_lock, signed, published, digest(audits_file)])
    if target is None:
        target = root()/"qc"
    with populate(target) as stage:
        if stage:
            locks = {}
            for aid, field in fields["sections"].items():
                ident = field["section"]
                s, rec = data[ident], records[aid]
                if rec["files"] != field["files"] or not rec["reviewer"].strip() or not rec["note"].strip():
                    raise ValueError(f"Incomplete QC record for {aid}")
                for name, sha in rec["files"].items():
                    verify_hash(root()/"review_fields"/aid/name, sha)
                folder = stage/ident
                folder.mkdir()
                dark = exp/"defects"/ident/"defect.ome.tif"
                verify_hash(dark, dark_lock[ident][dark.name])
                reg = (s["shape"], s["pitch"])
                if spec(dark) != reg:
                    raise ValueError(f"Unregistered dark mask {aid}")
                mask = read_mask(dark)
                if mask.max()>1:
                    raise ValueError("Invalid binary defect mask")
                for polygon in rec["polygons"]:
                    xy = np.asarray(polygon["xy"])
                    if (xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or xy.dtype.kind not in "iu"
                            or (xy<0).any() or (xy>=s["shape"][::-1]).any() or not polygon["reason"].strip()):
                        raise ValueError(f"Invalid native polygon for {aid}")
                    cv2.fillPoly(mask, [xy.astype(np.int32)], 1)
                save_mask(folder/"defect.ome.tif", mask, s["pitch"])
                img, _, stride = read_level(s["path"], 4)
                small = mask[::stride[1],::stride[0]].astype(bool)
                img[small] = (img[small]*.4 + np.array([255,180,0])*.6).astype("uint8")
                overview = Image.fromarray(img)
                overview.thumbnail((1000,1000))
                overview.save(folder/"overview.jpg",quality=94)
                rows = []
                review = reviewed/"images/HE"/ident
                verify_hash(review/"review.json", signed[ident])
                review_meta = read_json(review/"review.json")
                if (review_meta["source_sha256"] not in (s["mask_hash"], archived_masks[f"images/HE/{ident}/fibers.ome.tif"])
                        or review_meta["image_sha256"]!=s["source_hash"]):
                    raise ValueError("Signed review differs from verified mask lineage")
                verify_hash(review/"decisions.csv", review_meta["sha256"]["decisions.csv"])
                decisions = pd.read_csv(review/"decisions.csv", float_precision="round_trip",
                                        dtype={"image_sha256": str, "mask_sha256": str, "sheet_sha256": str})
                eligible = set(s["fibers"].label)
                rejects = decisions[decisions.decision.eq("exclude") & decisions.label.isin(eligible)]
                geometry = ["area_um2","centroid_x_level0_px","centroid_y_level0_px","min_feret_um"]
                np.testing.assert_allclose(rejects[geometry].to_numpy(float),
                                           s["fibers"].set_index("label").loc[rejects.label,geometry].to_numpy(float),
                                           rtol=0, atol=1e-8)
                for row in rejects.itertuples():
                    rows.append(("fiber",row.label,"signed fiber review",row.reason))
                nuclei_dir = exp/"sections"/ident
                meta = read_json(nuclei_dir/"section.json")
                if (meta["binding"]!=fingerprint([published["detector"],s["source_hash"],s["mask_hash"]])
                        or meta["pitch"]!=s["pitch"] or tuple(meta["shape"])!=s["shape"]):
                    raise ValueError("StarDist source binding differs")
                for name, sha in meta["sha256"].items():
                    verify_hash(nuclei_dir/name, sha)
                table = pd.read_csv(nuclei_dir/"nuclei.csv", float_precision="round_trip")
                local = audits[audits.section.eq(ident)]
                if len(local):
                    distance, idx = cKDTree(table[["x_level0_px","y_level0_px"]]).query(local[["x","y"]], k=2)
                    if (distance[:,0]>1e-6).any() or (distance[:,1]<1e-6).any():
                        raise ValueError(f"Adjudicated detection has no unique native label in {aid}")
                    for r, label in zip(local.itertuples(), table.label.to_numpy()[idx[:,0]]):
                        rows.append(("nucleus",int(label),r.finding,r.probe))
                for kind,path in zip(("fiber","nucleus"),section_inputs(ident,s)[1:]):
                    if spec(path)!=reg:
                        raise ValueError(f"Unregistered {kind} raster")
                    labels = read_mask(path)
                    hits = touched(mask, labels)
                    if kind=="fiber":
                        hits &= eligible
                    rows.extend((kind,label,"defect overlap","registered QC mask") for label in sorted(hits))
                    for point in rec["objects"]:
                        if point["kind"] not in ("fiber","nucleus"):
                            raise ValueError(f"Invalid object kind {point}")
                        if kind!=point["kind"]:
                            continue
                        x,y = point["xy"]
                        if not (0<=y<labels.shape[0] and 0<=x<labels.shape[1]):
                            raise ValueError(f"Review point outside {aid}")
                        label = int(labels[y,x])
                        if label==0 or not point["reason"].strip():
                            raise ValueError(f"No {kind} under review point {aid} {(x,y)}")
                        if kind!="fiber" or label in eligible:
                            rows.append((kind,label,"native field review",point["reason"]))
                    del labels
                pd.DataFrame(rows,columns=["kind","label","reason","evidence"]).drop_duplicates().to_csv(
                    folder/"exclusions.csv",index=False)
                write_json(folder/"decision.json",dict(anonymous_id=aid, review=rec, dark_sha256=dark_lock[ident][dark.name],
                    source_sha256=s["source_hash"], fiber_mask_sha256=s["mask_hash"], fiber_table_sha256=s["table_hash"],
                    nuclear_sha256=meta["sha256"], excluded_pixels=int(mask.sum(dtype=np.int64))))
                locks[ident] = {f.name:digest(f) for f in folder.iterdir()}
                print("Frozen QC",aid,flush=True)
            write_json(stage/"lock.json",dict(binding=binding,sections=locks))
    lock = read_json(target/"lock.json")
    if lock["binding"]!=binding:
        raise ValueError("Frozen review differs from the current inputs")
    return lock
