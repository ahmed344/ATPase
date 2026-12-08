"""Select review fields on raw RGB alone and lock native-coordinate annotations."""

import hashlib
import json
import shutil
import time

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageDraw

from atpase.analysis import image_id, read_level
from atpase.config import pilot_id, settings, study_path
from atpase.native import read_window


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sections():
    paths = []
    for path in sorted(study_path("processed").glob("*/*/*.ome.tiff")):
        folder = path.parents[1].name.lower()
        if folder.endswith(("fast myo", " he")):
            paths.append(("Fast Myo" if folder.endswith("fast myo") else "H&E", path))
    return paths


def historical_boxes():
    boxes = []
    info = json.loads((study_path("native") / "images" / pilot_id() / "section.json").read_text())
    for folder, factor in [
        (study_path("pilot") / "review", info["reference_downsample_xy"][0]),
        (study_path("search") / "reserved", 1),
    ]:
        ref = json.loads((folder / "reference.json").read_text())
        for field in ref["fields"].values():
            x, y = field["origin"]
            boxes.append((x * factor, y * factor, ref["side"] * factor))
    return boxes


def choose_fields(path, strata):
    cfg = settings("cellpose_sam")
    rng = np.random.default_rng(
        int(hashlib.sha256(image_id(path).encode()).hexdigest()[:8], 16) + cfg["seed"]
    )
    review = settings("cellpose_review")
    rgb, scales, stride = read_level(path, review["level"])
    side = round(cfg["review_width_um"] / np.mean(scales))
    occupied = historical_boxes() if image_id(path) == pilot_id() else []
    green = rgb[:, :, 1].astype(float)
    stain = (rgb[:, :, 0].astype(float) - green > review["red_green_min"]) & (green < review["green_limit"])
    dy, dx = np.gradient(cv2.GaussianBlur(green, (3, 3), 0))
    candidates = []
    for y in range(side, green.shape[0] - 2 * side, side):
        for x in range(side, green.shape[1] - 2 * side, side):
            tile = np.s_[y : y + side, x : x + side]
            fraction = stain[tile].mean()
            if fraction > review["min_fraction"] and stain[y + side // 2, x + side // 2]:
                a, b, c = (dx[tile] ** 2).mean(), (dy[tile] ** 2).mean(), (dx[tile] * dy[tile]).mean()
                isotropy = 1 - np.hypot(a - b, 2 * c) / (a + b + 1e-8)
                candidates.append((x * stride[0], y * stride[1], fraction, isotropy))
    out = []
    size = int(side * stride[0])
    for role, stratum in strata:
        available = [
            p
            for p in candidates
            if all(
                p[0] + size <= x or x + s <= p[0] or p[1] + size <= y or y + s <= p[1]
                for x, y, s in occupied
            )
        ]
        if stratum == "edge":
            ranked = sorted(available, key=lambda p: abs(p[2] - review["edge_fraction"]))
        elif stratum == "crowded":
            ranked = sorted(available, key=lambda p: -(p[3] * p[2] ** review["coverage_exponent"]))
        else:
            ranked = sorted(available, key=lambda p: -p[2])
        if not ranked:
            raise ValueError(f"{path}: insufficient disjoint raw fields for {role} {stratum}")
        x, y, *_ = ranked[int(rng.integers(max(1, int(len(ranked) * review["ranked_fraction"]))))]
        occupied.append((x, y, size))
        out.append({"origin": [x, y], "side": size, "role": role, "stratum": stratum})
    return out


def raw_window(path, box):
    with tifffile.TiffFile(path) as tif, path.open("rb") as stream:
        return read_window(tif.pages[0], stream, *box)


def prepare():
    dest = study_path("cellpose_pilot")
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / "start.json").exists():
        write_json(dest / "start.json", {"epoch": time.time()})
    raw = dest / "raw_fields"
    raw.mkdir(exist_ok=True)
    cfg = settings("cellpose_sam")
    fields = []
    paths = sorted(sections(), key=lambda s: (s[1].parent.name.split()[0] != "C1", s[0] != "H&E", s[1]))
    for i, (stain, path) in enumerate(paths):
        crop = path.name.split(".")[0]
        specimen = path.parent.name.split()[0]
        strata = []
        if stain == "H&E" and specimen == "C1" and crop in [cfg["he_development"], cfg["he_reserved"]]:
            role = "development" if crop == cfg["he_development"] else "reserved"
            strata = [
                (role, s)
                for s in [
                    "interior",
                    "crowded",
                    "edge",
                    "interior",
                    "crowded",
                    "edge",
                    "interior",
                    "crowded",
                ]
            ]
        strata += [("audit", "interior"), ("audit", "edge" if i % 3 == 2 else "crowded")]
        for f in choose_fields(path, strata):
            number = len(fields) + 1
            f.update(field=f"B{number:02d}", stain=stain, specimen=specimen, image_id=image_id(path))
            margin = round(f["side"] * (1 - cfg["review_inner_fraction"]) / 2)
            f["scoring_box"] = [margin, margin, f["side"] - margin, f["side"] - margin]
            fields.append(f)
    manifest = dest / "fields.json"
    if manifest.exists() and json.loads(manifest.read_text()) != fields:
        raise ValueError("Field selection differs from the saved reference. Use a fresh pilot directory.")
    if not manifest.exists():
        write_json(manifest, fields)
    sources = {(s, image_id(p)): p for s, p in paths}
    for f in fields:
        im = raw_window(sources[f["stain"], f["image_id"]], [*f["origin"], f["side"], f["side"]])
        Image.fromarray(im).save(raw / (f["field"] + ".png"))
    # The paper grid uses percent coordinates for convenient manual entry.
    for start in range(0, len(fields), 6):
        sheet = Image.new("RGB", (900, 640), "white")
        for j, f in enumerate(fields[start : start + 6]):
            im = Image.open(raw / (f["field"] + ".png")).resize((300, 300), Image.Resampling.LANCZOS)
            d = ImageDraw.Draw(im)
            for u in range(10, 100, 10):
                for v in range(10, 100, 10):
                    d.point((3 * u, 3 * v), fill=(0, 140, 130))
                d.text((3 * u, 0), str(u), fill=(0, 65, 65), stroke_width=1, stroke_fill="white")
                d.text((0, 3 * u), str(u), fill=(0, 65, 65), stroke_width=1, stroke_fill="white")
            low, high = (round(300 * f["scoring_box"][k] / f["side"]) for k in (0, 2))
            for x in (low, high):
                for y in (low, high):
                    d.ellipse((x - 2, y - 2, x + 2, y + 2), outline=(0, 140, 130))
            x, y = j % 3 * 300, j // 3 * 320
            sheet.paste(im, (x, y + 20))
            ImageDraw.Draw(sheet).text(
                (x + 4, y + 2), f"{f['field']}  {f['specimen']}  {f['stain']}  {f['stratum']}", fill="black"
            )
        sheet.save(raw / f"sheet_{start // 6 + 1:02d}.jpg", quality=96)
    return fields


def centers():
    dest = study_path("cellpose_pilot")
    fields = {f["field"]: f for f in json.loads((dest / "fields.json").read_text())}
    seen = set()
    for line in (dest / "center_review.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, *tokens = line.split()
        if name in seen:
            raise ValueError(f"Duplicate field {name}")
        seen.add(name)
        f = fields[name]
        f["profiles"] = []
        l, t, r, b = f["scoring_box"]
        for i, token in enumerate(tokens, 1):
            decision = {"?": "uncertain", "!": "ineligible"}.get(token[-1], "eligible")
            xy = [round(float(s) * f["side"] / 100) for s in token.rstrip("?!~").split(",")]
            x, y = xy
            f["profiles"].append(
                {
                    "mark": i,
                    "xy_native": np.add(xy, f["origin"]).tolist(),
                    "decision": decision,
                    "complete": decision == "eligible" and token[-1] != "~",
                    "scored": l <= x < r and t <= y < b,
                    "percent": token.rstrip("?!~"),
                }
            )
        eligible = [p for p in f["profiles"] if p["scored"] and p["complete"]]
        rng = np.random.default_rng(settings("cellpose_sam")["seed"] + int(name[1:]))
        for index in rng.choice(len(eligible), min(4, len(eligible)), replace=False):
            eligible[index]["sampled"] = True
    if seen != set(fields):
        raise ValueError("Incomplete field review")
    return fields


def lock_annotations():
    dest = study_path("cellpose_pilot")
    lock = dest / "annotation_lock.json"
    if lock.exists():
        for name, expected in json.loads(lock.read_text())["sha256"].items():
            if digest(dest / name) != expected:
                raise ValueError(f"Frozen annotation differs: {name}")
        return
    fields = centers()
    polygons = {}
    for line in (dest / "outline_review.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, center, *vertices = line.split()
        f = fields[name]
        key = (name, center)
        if key in polygons or len(vertices) < 3:
            raise ValueError(f"Invalid outline: {key}")
        poly = np.array([[float(s) for s in v.split(",")] for v in vertices])
        polygons[key] = (np.rint(poly * f["side"] / 100).astype(int) + f["origin"]).tolist()
    for f in fields.values():
        for p in f["profiles"]:
            key = (f["field"], p["percent"])
            if p.get("sampled"):
                p["xy_outline_native"] = polygons.pop(key)
                if (
                    cv2.pointPolygonTest(
                        np.array(p["xy_outline_native"], np.int32), tuple(p["xy_native"]), False
                    )
                    < 0
                ):
                    raise ValueError(f"Center outside traced outline: {key}")
    if polygons:
        raise ValueError(f"Unexpected outlines: {list(polygons)}")
    path = dest / "annotations.json"
    payload = {
        "provenance": "Blinded AI-reviewed research annotations on the raw RGB stain",
        "coordinates": "Level-0 crop pixels, x then y. Add filename offsets for slide pixels.",
        "eligibility": "Discrete transverse muscle profile. Exclude exposed outer layer, longitudinal muscle, "
        "glass, vessels and debris. Uncertain profiles are recorded separately.",
        "sampling": "Uniform without replacement among complete eligible profiles centered in the scoring box, "
        "up to four per field, using the configured seed plus field number.",
        "fields": list(fields.values()),
    }
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError("Frozen annotations differ")
    write_json(path, payload)
    hashes = {
        p.name: digest(p)
        for p in [path, dest / "fields.json", dest / "center_review.txt", dest / "outline_review.txt"]
    }
    write_json(lock, {"epoch": time.time(), "sha256": hashes})


def import_references(source):
    """Reuse the original blinded review on a fresh replay of the same raw fields."""
    dest = study_path("cellpose_pilot")
    if not (dest / "fields.json").exists():
        prepare()
    locked = json.loads((source / "annotation_lock.json").read_text())["sha256"]
    names = ("fields.json", "center_review.txt", "outline_review.txt", "annotations.json")
    if any(digest(source / n) != locked[n] for n in names):
        raise ValueError(f"Original blinded references differ from their lock in {source}")
    if json.loads((source / "fields.json").read_text()) != json.loads((dest / "fields.json").read_text()):
        raise ValueError("Selected raw fields differ from the original annotation grid")
    for name in (*names[1:], "annotation_lock.json"):
        if (dest / name).exists():
            if digest(dest / name) != digest(source / name):
                raise ValueError(f"Existing replay reference differs: {name}")
        else:
            shutil.copyfile(source / name, dest / name)
    lock_annotations()
