"""Reproducible C4–C6 extension. All writes are confined to the dated study run."""

import json
import platform
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import openslide
import pandas as pd
import yaml
from PIL import Image, ImageDraw

from atpase.config import (
    DEFAULT_CONFIG,
    activate,
    config,
    load_config,
    settings,
    study_path,
)
from atpase.crops import _read_rgb, _write_crop
from atpase.images import spec
from atpase.sam_analysis import infer
from atpase.storage import digest, write_json

ORIGINAL = load_config()
RUN = ORIGINAL.path("results") / "20261214_C4-C6"
PEOPLE = {"C4": ("P727061", 15), "C5": ("P815021", 15), "C6": ("P726185", 2)}
# Level 5, (left, top, right, bottom) half-open rectangles or traced polygons.
# Neighbouring polygons are rasterized together, with exactly one owner per pixel.
# C4: retain all six HE pieces and the three widely separated Fast Myo groups.
# C5: trace along the folds separating consecutive cuts, including the contact
# at the bottom of the middle Fast Myo section and upper right HE pair.
LAYOUTS = {
    "P727061_fast_myo": [(25, 65, 338, 345), (0, 715, 220, 930), (260, 1150, 495, 1435)],
    "P815021_fast_myo": [
        [
            (280, 105),
            (1220, 105),
            (1220, 905),
            (900, 905),
            (820, 894),
            (740, 923),
            (630, 931),
            (510, 919),
            (280, 914),
        ],
        [
            (280, 914),
            (510, 919),
            (630, 931),
            (740, 923),
            (820, 894),
            (900, 905),
            (1220, 905),
            (1220, 1610),
            (970, 1610),
            (910, 1590),
            (760, 1510),
            (705, 1500),
            (640, 1517),
            (540, 1516),
            (483, 1540),
            (280, 1540),
        ],
        [
            (280, 1540),
            (483, 1540),
            (540, 1516),
            (640, 1517),
            (705, 1500),
            (760, 1510),
            (910, 1590),
            (970, 1610),
            (1220, 1610),
            (1220, 2290),
            (280, 2290),
        ],
    ],
    "P726185_fast_myo": [(170, 35, 940, 585), (90, 835, 950, 1435), (65, 1590, 625, 2240)],
    "P727061_HE": [
        (225, 110, 565, 445),
        (750, 180, 1080, 510),
        (240, 650, 475, 955),
        (765, 651, 1020, 970),
        (755, 1100, 1045, 1415),
        (215, 1130, 450, 1435),
    ],
    "P815021_HE_2": [
        (55, 95, 710, 580),
        [(2210, 300), (2830, 300), (2830, 835), (2230, 835), (2260, 560)],
        [(710, 310), (1340, 310), (1340, 645), (1240, 670), (1110, 747), (980, 786), (920, 730), (710, 584)],
        [(1610, 320), (2210, 320), (2260, 560), (2230, 835), (1610, 835)],
        [(335, 584), (710, 584), (920, 730), (950, 1020), (335, 1020)],
        [(980, 786), (1110, 747), (1240, 670), (1340, 645), (1610, 645), (1610, 1110), (980, 1110)],
        (2255, 836, 2870, 1325),
        (1630, 840, 2240, 1310),
        (450, 1030, 970, 1560),
        (1115, 1210, 1600, 1670),
        (1640, 1315, 2240, 1870),
        (2320, 1380, 2840, 1870),
    ],
    "P726185_HE": [
        [(1030, 5), (1830, 5), (1830, 615), (1140, 615), (1140, 330), (1030, 190)],
        (2890, 55, 3670, 650),
        [(345, 80), (1030, 80), (1030, 190), (1140, 330), (1140, 615), (345, 615)],
        (1825, 90, 2700, 620),
        (1800, 680, 2620, 1485),
        (245, 700, 980, 1350),
        (1010, 720, 1760, 1300),
        (2710, 895, 3460, 1440),
        (680, 1520, 1460, 2300),
        (1715, 1565, 2385, 2130),
        (2530, 1600, 3175, 2150),
        (25, 1635, 675, 2290),
    ],
}


def owner_map(layout, size):
    width, height = size
    owner = np.zeros((height, width), np.uint8)
    for i, shape in enumerate(layout, 1):
        if isinstance(shape, tuple):
            x, y, r, b = shape
            owner[y:b, x:r] = i
        else:
            cv2.fillPoly(owner, [np.array(shape, np.int32)], i)
    boxes = []
    for i in range(1, len(layout) + 1):
        x, y, w, h = cv2.boundingRect((owner == i).astype(np.uint8))
        if not w or not h:
            raise ValueError("Empty tissue region")
        boxes.append((y, x, w, h, i))
    return owner, sorted(boxes)


def verify_scans(paths):
    rows = []
    for path in sorted(paths):
        role = (
            "duplicate"
            if path.parent.name == "Ahmed HE et Fast Myosin ASSC3"
            else "new"
            if path.stem in LAYOUTS
            else "excluded HE_1"
            if path.stem == "P815021_HE_1"
            else "original"
        )
        rows.append({"path": str(path), "role": role, "sha256": digest(path)})
    originals = [r["sha256"] for r in rows if r["role"] != "duplicate"]
    duplicates = [r["sha256"] for r in rows if r["role"] == "duplicate"]
    if len(set(originals)) != 21 or len(originals) != 21 or len(duplicates) != 7 or len(set(duplicates)) != 7:
        raise ValueError("Unexpected duplicate scan inventory")
    for row in rows:
        path = Path(row["path"])
        if row["role"] == "duplicate" and not any(
            Path(r["path"]).name == path.name
            and r["sha256"] == row["sha256"]
            and r["role"] in ("new", "excluded HE_1")
            for r in rows
        ):
            raise ValueError(f"Unmatched duplicate {path}")
    return rows


def prepare():
    RUN.mkdir(exist_ok=True)
    metadata = pd.read_csv(ORIGINAL.path("sample_metadata")).set_index("id")
    for who, (biopsy, age) in PEOPLE.items():
        row = metadata.loc[f"{who} {biopsy}"]
        if row.Age != f"{age} yo" or row.Cond != "Control":
            raise ValueError(who)
    scans = verify_scans(ORIGINAL.path("raw").rglob("*.ndpi"))
    binding = {
        "scans": scans,
        "metadata": digest(ORIGINAL.path("sample_metadata")),
        "config": digest(DEFAULT_CONFIG),
        "layouts": LAYOUTS,
        "layout_level": 5,
        "python": platform.python_version(),
        "versions": {
            p: version(p)
            for p in (
                "cellpose",
                "torch",
                "openslide-python",
                "scikit-learn",
                "numpy",
                "pandas",
                "tifffile",
                "pymc",
            )
        },
    }
    path = RUN / "sources.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(binding)):
        raise ValueError("Inputs or software changed since run creation")
    write_json(path, binding)
    cfg = deepcopy(ORIGINAL.values)
    paths = cfg["paths"]
    paths.update(study=str(ORIGINAL.path("study")), results=str(RUN), crop_output=str(RUN / "Processed"))
    for name in paths["experiments"]:
        paths["experiments"][name] = str(ORIGINAL.path(name))
    paths["main"]["sam_before_he_cleanup"] = str(ORIGINAL.path("sam_before_he_cleanup"))
    for person, color in zip(PEOPLE, ("#227f7d", "#3e6097", "#9c528c")):
        cfg["specimens"][person] = ["Control", color]
        cfg["superplot_colors"][person] = color
    cfg["sam_publication"]["reference_sections"] = {"Fast Myo": 22, "H&E": 44}
    cfg["runtime"]["jobs"] = 6
    cfg["extension"] = {"original": str(ORIGINAL.path("cellpose_analysis")), "new": list(PEOPLE)}
    for key in ("stardist_python", "qupath"):
        cfg["he_nuclei"][key] = str(DEFAULT_CONFIG.parent / cfg["he_nuclei"][key])
    for name, obj in (("config.yaml", cfg), ("bayes.yaml", bayes_config())):
        if not (RUN / name).exists():
            (RUN / name).write_text(yaml.safe_dump(obj, sort_keys=False))
    activate(load_config(RUN / "config.yaml"))


def bayes_config():
    bayes = yaml.safe_load((DEFAULT_CONFIG.parent / "hierarchical_bayes/config.yaml").read_text())
    bayes["study_config"] = "config.yaml"
    bayes["participants"]["controls"].extend(PEOPLE)
    return bayes


def new_crops(stem):
    (src,) = [
        Path(row["path"])
        for row in json.loads((RUN / "sources.json").read_text())["scans"]
        if row["role"] == "new" and Path(row["path"]).stem == stem
    ]
    (who,) = [p for p, (code, _) in PEOPLE.items() if stem.startswith(code)]
    stain = "Fast Myo" if stem.endswith("fast_myo") else "H&E"
    dest = study_path("crop_output") / src.parent.name / f"{who} {stem}"
    dest.mkdir(parents=True, exist_ok=True)
    cfg = settings("cropping")
    with openslide.OpenSlide(src) as slide:
        if slide.level_downsamples[5] != 32:
            raise ValueError("Reviewed layout is specific to the 32× grid")
        size = slide.level_dimensions[5]
        owner, boxes = owner_map(LAYOUTS[stem], size)
        view = Image.fromarray(_read_rgb(slide, (0, 0), 5, size))
        draw = ImageDraw.Draw(view)
        for number, (y, x, w, h, i) in enumerate(boxes, 1):
            region = owner[y : y + h, x : x + w] == i
            contours = cv2.findContours(region.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            for contour in contours:
                draw.polygon([(x + int(a), y + int(b)) for a, b in contour[:, 0]], outline="teal", width=3)
            draw.text((x + 10, y + 10), str(number), fill="black", font_size=32)
            path = dest / f"Tissue-{number}_{x * 32}_{y * 32}.ome.tiff"
            if not path.exists():
                _write_crop(
                    slide,
                    x * 32,
                    y * 32,
                    w * 32,
                    h * 32,
                    path,
                    tuple(cfg["tile_px"]),
                    cfg["pyramid_levels"],
                    cfg["pyramid_downsample"],
                    ownership=region,
                )
            if spec(path) != ((h * 32, w * 32), [float(slide.properties["openslide.mpp-" + k]) for k in "xy"]):
                raise ValueError(path)
            yield stain, path
        view.save(RUN / "layouts" / f"{stem}_reviewed.png")


def segment():
    prepare()
    (RUN / "layouts").mkdir(exist_ok=True)
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    # Save the same pre-small-screen H&E generation as the signed archive.
    pre = deepcopy(config())
    pre.values["he_cleanup"] = {k: v for k, v in settings("he_cleanup").items() if not k.startswith("small_")}
    activate(pre)

    def inputs():
        for stem in LAYOUTS:
            yield from new_crops(stem)

    infer(study_path("sam_before_he_small_review"), inputs())
