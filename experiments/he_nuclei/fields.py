"""Sample calibrated fields and bind them to the published primary fiber masks."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import tifffile

from atpase.config import config, settings, study_path
from atpase.images import image_id, read_level, read_mask, read_window, sections, spec
from atpase.sam_inputs import verify_hash, verified_csv
from atpase.storage import digest, populate, write_json


def cfg():
    return settings("he_nuclei")


def root():
    return study_path("he_nuclei")


def tool_path(key):
    return config().filename.parent / cfg()[key]


def read_json(path):
    return json.loads(path.read_text())


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def inventory(deep=False):
    primary = study_path("cellpose_analysis")
    proof = read_json(primary / "verification.json")["primary_sha256"]
    development, evaluation = map(set, (cfg()["development"], cfg()["evaluation"]))
    if development & evaluation or development | evaluation != set(settings("specimens")):
        raise ValueError("Participant split must partition the study roster")
    result = {}
    counts = []
    for stain, path in sections():
        if stain != "H&E":
            continue
        ident = image_id(path)
        rel = Path("images/HE") / ident
        meta_path = primary / rel / "section.json"
        verify_hash(meta_path, proof[str(rel / meta_path.name)])
        meta = read_json(meta_path)
        sig = meta["signature"]
        mask = primary / rel / "fibers.ome.tif"
        table = verified_csv(primary / rel / "measurements.csv", proof[str(rel / "measurements.csv")])
        person = sig["specimen"]
        shape, pitch = spec(path)
        if (stain != sig["stain"] or ident != sig["image_id"] or not table.image_id.eq(ident).all()
                or not table.specimen.eq(person).all() or not table.stain.eq(stain).all()
                or not table.label.is_unique or len(table) != meta["n_fibers"]
                or list(shape) != sig["shape_yx"] or pitch != sig["pixel_size_xy_um"]
                or spec(mask) != (shape, pitch)):
            raise ValueError(f"Unregistered primary fiber input: {ident}")
        if deep:
            verify_hash(path, sig["source_sha256"])
            verify_hash(mask, proof[str(rel / mask.name)])
            labels = read_mask(mask)
            pixels = np.zeros(int(labels.max()) + 1, np.int64)
            for block in range(0, len(labels), 256):
                pixels += np.bincount(labels[block:block+256].ravel(), minlength=len(pixels))
            del labels
            np.testing.assert_array_equal(np.flatnonzero(pixels[1:]) + 1, np.sort(table.label))
            np.testing.assert_allclose(pixels[table.label] * np.prod(pitch), table.area_um2, rtol=1e-10)
        fibers = table.loc[table.area_um2 > cfg()["area_um2"]].copy()
        counts.append((person, len(table), len(fibers)))
        result[ident] = dict(path=path, mask=mask, fibers=fibers, person=person,
                             split="development" if person in development else "evaluation",
                             shape=shape, pitch=pitch, source_hash=sig["source_sha256"],
                             mask_hash=proof[str(rel / mask.name)], table_hash=proof[str(rel / "measurements.csv")])
    if (len(result) != settings("sam_publication")["reference_sections"]["H&E"]
            or {p for p, _, _ in counts} != development | evaluation
            or sum(n for _, n, _ in counts) != settings("sam_publication")["reference_fibers"]["H&E"]
            or sum(n for _, _, n in counts) != cfg()["eligible_count"]
            or sum(n for p, _, n in counts if p == "C3") != cfg()["c3_count"]):
        raise ValueError(f"Unexpected primary H&E inventory: {counts}")
    return result


def bindings(data):
    return {i: {k: s[k] for k in ("person", "split", "pitch", "shape", "mask_hash",
                                    "source_hash", "table_hash")} for i, s in data.items()}


def sample(section, rng):
    pitch = np.asarray(section["pitch"])
    size = np.rint(cfg()["field_um"] / pitch).astype(int)
    guard = np.ceil(cfg()["guard_um"] / pitch).astype(int)
    image_size = np.array(section["shape"][::-1])
    fibers = section["fibers"]
    centers = fibers[["centroid_x_level0_px", "centroid_y_level0_px"]].to_numpy()
    origins = np.rint(centers - size / 2).astype(int)
    valid = np.all((origins >= guard) & (origins + size + guard <= image_size), axis=1)
    small, _, stride = read_level(section["path"], cfg()["sampling_level"])
    locations = np.flatnonzero(valid)
    intensity = []
    for x, y in origins[valid]:
        u, v = (np.array([x, y]) / stride).astype(int)
        w, h = np.maximum(1, np.rint(size / stride).astype(int))
        intensity.append(np.median(small[v:v+h, u:u+w, 1]))
    # Rank breaks equal intensities reproducibly while keeping strata balanced.
    ranks = np.argsort(np.argsort(intensity, kind="stable"), kind="stable")
    quartile = 4 * ranks // len(locations)
    large = fibers.area_um2.to_numpy()[valid] >= np.median(fibers.area_um2.to_numpy()[valid])
    if cfg()["fields_per_section"] != 8:
        raise ValueError("This design requires one field per size/intensity combination")
    selected = []
    for q in range(4):
        for high in (False, True):
            candidates = locations[(quartile == q) & (large == high)]
            for index in rng.permutation(candidates):
                xy = origins[index]
                if all(np.any(np.abs(xy - prev) >= size + 2 * guard) for prev in selected):
                    selected.append(xy)
                    yield dict(x=int(xy[0]), y=int(xy[1]), w=int(size[0]), h=int(size[1]),
                               gx=int(guard[0]), gy=int(guard[1]), intensity_quartile=q+1,
                               anchor_label=int(fibers.iloc[index].label), large_anchor=high)
                    break
            else:
                raise ValueError("Cannot fit nonoverlapping fields in the requested strata")


def plan_signature(data):
    keys = ("seed", "field_um", "guard_um", "area_um2", "fields_per_section", "sampling_level")
    return fingerprint([bindings(data), {k: cfg()[k] for k in keys}])


def prepare(data):
    target = root() / "fields"
    with populate(target) as stage:
        if stage:
            rng = np.random.default_rng(cfg()["seed"])
            (stage / "blind").mkdir()
            fields = []
            for ident, section in data.items():
                with tifffile.TiffFile(section["path"]) as tif, section["path"].open("rb") as stream:
                    for field in sample(section, rng):
                        name = rng.bytes(12).hex()
                        path = stage / "blind" / (name + ".png")
                        x, y, w, h, gx, gy = (field[k] for k in ("x", "y", "w", "h", "gx", "gy"))
                        rgb = read_window(tif.pages[0], stream, x-gx, y-gy, w+2*gx, h+2*gy)
                        Image.fromarray(rgb).save(path)
                        fields.append(dict(field, id=name, section=ident, sha256=digest(path)))
            fields.sort(key=lambda f: f["id"])
            write_json(stage / "manifest.json", dict(binding=plan_signature(data), fields=fields,
                                                       sections=bindings(data)))
    return checked_fields(data)


def checked_fields(data):
    target = root() / "fields"
    manifest = read_json(target / "manifest.json")
    fields = manifest["fields"]
    if (manifest["binding"] != plan_signature(data) or fingerprint(manifest["sections"]) != fingerprint(bindings(data))
            or len(set(f["id"] for f in fields)) != len(data)*cfg()["fields_per_section"]):
        raise ValueError("Field selection or inputs differ from the prepared study")
    for ident, section in data.items():
        local = [f for f in fields if f["section"] == ident]
        if len(local) != cfg()["fields_per_section"]:
            raise ValueError(f"Field count differs: {ident}")
        for i, f in enumerate(local):
            path = target / "blind" / (f["id"]+".png")
            verify_hash(path, f["sha256"])
            x, y, w, h, gx, gy = (f[k] for k in ("x","y","w","h","gx","gy"))
            if (x-gx < 0 or y-gy < 0 or x+w+gx > section["shape"][1] or y+h+gy > section["shape"][0]
                    or f["anchor_label"] not in section["fibers"].label.values):
                raise ValueError(f"Field geometry differs: {path}")
            if any(abs(x-b["x"]) < w+2*gx and abs(y-b["y"]) < h+2*gy for b in local[:i]):
                raise ValueError(f"Overlapping fields: {ident}")
    return fields
