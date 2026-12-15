"""Use the published tile-normalized detector without rerunning the detector search."""

import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from atpase.config import activate, config, load_config, settings, study_path
from atpase.expanded import ORIGINAL, PEOPLE, RUN
from atpase.images import image_id, read_mask, save_mask, sections, spec
from atpase.sam_inputs import verify_hash
from atpase.storage import digest, populate, write_json
from experiments.he_nuclei.fields import fingerprint, read_json
from experiments.stardist_optimization import defects, detection


def setup():
    activate(load_config(RUN / "config.yaml"))
    config().values["paths"]["experiments"]["stardist_optimization"] = "detector"


def new_data():
    data = {}
    for stain, path in sections():
        if stain == "H&E" and path.parent.name.split()[0] in PEOPLE:
            shape, pitch = spec(path)
            data[image_id(path)] = {"path": path, "shape": shape, "pitch": pitch, "source_hash": digest(path)}
    if len(data) != 30:
        raise ValueError("Expected 30 new H&E sections")
    return data


def tissue_tiles(ident, tiles, pitch):
    """Omit reviewed white padding only after checking no SAM label even in the halo."""
    import tifffile
    from PIL import Image

    from atpase.images import read_window

    retained, skipped = [], []
    for tile in tiles:
        image = Path(tile["image"])
        with Image.open(image) as rgb:
            pixels = np.asarray(rgb)
            if np.mean(pixels[::16, ::16] != 255) > 0.04:
                retained.append(tile)
                continue
            size = tuple(max(1, round(n * s / pitch)) for n, s in zip(rgb.size, tile["pitch"]))
            scaled = np.asarray(rgb.resize(size, Image.Resampling.BILINEAR))
        if np.percentile(scaled, 1) != 255:
            retained.append(tile)
            continue
        _, _, _, _, x, y, r, b = tile["box"]
        path = study_path("cellpose_analysis") / "images/HE" / ident / "fibers.ome.tif"
        with tifffile.TiffFile(path) as tif, path.open("rb") as stream:
            if read_window(tif.pages[0], stream, x, y, r - x, b - y).any():
                raise ValueError(f"Zero percentile span near a fiber in {ident} tile {tile['index']}")
        skipped.append(
            {
                "index": tile["index"],
                "box": tile["box"],
                "sha256": digest(image),
                "reason": "White padding with zero percentile span and no fiber in tile or halo",
            }
        )
    return retained, skipped


def detect(item):
    # Tile normalization is independent of defect and fiber eligibility. Those
    # masks are applied during assignment and overlap measurement after review.
    ident, s = item
    root = defects.root()
    frozen = ORIGINAL.path("stardist_optimization") / "detector/freeze.json"
    verify_hash(frozen, read_json(frozen.parents[1] / "verification.json")["detector"])
    record = read_json(frozen)
    params = record["selected"]["params"]
    if params["normalization"] != "tile":
        raise ValueError("Readability masks required before non-tile normalization")
    target = root / "instances" / ident
    binding = fingerprint(
        [
            s["source_hash"],
            digest(frozen),
            settings("he_nuclei")["halo_um"],
            settings("he_nuclei")["core_um"],
            settings("he_nuclei")["seam_iou"],
        ]
    )
    with populate(target) as stage:
        if stage:
            work = root / "work" / binding
            tiles = detection.tiles_for(s, work / "images")
            tiles, padding = tissue_tiles(ident, tiles, params["pitch"])
            for tile in tiles:
                tile.update(key=str(tile["index"]), section=ident)
            detection.outputs(work, tiles, [params], {ident: {}}, record["software"], None, cache=False)
            mask = detection.assemble((0, 0, *s["shape"][::-1]), tiles, work / "instances" / fingerprint(params))
            save_mask(stage / "nuclei.ome.tif", mask, s["pitch"])
            detection.measurements(mask).to_csv(stage / "native.csv", index=False)
            write_json(
                stage / "manifest.json",
                {
                    "binding": binding,
                    "tiles": len(tiles),
                    "padding": padding,
                    "sha256": {k: digest(stage / k) for k in ("native.csv", "nuclei.ome.tif")},
                },
            )
            shutil.rmtree(work)
    if read_json(target / "manifest.json")["binding"] != binding:
        raise ValueError(f"Stale detector output {ident}")
    print("Detected", ident, flush=True)


def isolated_detector():
    # CSBDeep unpacks its files at every model load. Give each parallel
    # inference process a private cache, including the verified weights.
    local = RUN / "detector" / "cache" / str(os.getpid())
    cache = Path(".keras/models/StarDist2D/2D_versatile_he")
    shutil.copytree(Path.home() / cache, local / cache, dirs_exist_ok=True)
    os.environ.update(HOME=str(local), TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="1")
    setup()


def detect_all():
    setup()
    with ProcessPoolExecutor(settings("runtime")["jobs"], initializer=isolated_detector) as pool:
        list(pool.map(detect, reversed(list(new_data().items()))))


def detector_references():
    """Copy the frozen detector evidence and immutable original native instances."""
    source = ORIGINAL.path("stardist_optimization")
    target = defects.root()
    for name in (
        "detector/freeze.json",
        "verification.json",
        "evaluation/error_audit.csv",
        "evaluation/publication.json",
    ):
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(source / name, dest)
        verify_hash(dest, digest(source / name))
    for section in (source / "sections").iterdir():
        if section.is_dir() and (section / "section.json").exists():
            with populate(target / "sections" / section.name) as stage:
                if stage:
                    shutil.copytree(section, stage, dirs_exist_ok=True)
    # This is the archived tuning proof, not an evaluation of the new controls.
    verify_hash(target / "detector/freeze.json", read_json(target / "verification.json")["detector"])


def assign(ident, s):
    from atpase.sam_inputs import verified_csv
    from atpase.tissues import crop_parts
    from experiments.he_nuclei.scoring import XY, assign_fibers

    root = defects.root()
    source = root / "instances" / ident
    target = root / "sections" / ident
    record = read_json(source / "manifest.json")
    frozen = digest(root / "detector/freeze.json")
    expected = fingerprint(
        [
            s["source_hash"],
            frozen,
            settings("he_nuclei")["halo_um"],
            settings("he_nuclei")["core_um"],
            settings("he_nuclei")["seam_iou"],
        ]
    )
    if expected != record["binding"]:
        raise ValueError(f"Different inference parameters for {ident}")
    signature = fingerprint([frozen, s["source_hash"], s["mask_hash"]])
    with populate(target) as stage:
        if stage:
            verify_hash(s["mask"], s["mask_hash"])
            verify_hash(source / "nuclei.ome.tif", record["sha256"]["nuclei.ome.tif"])
            shutil.copyfile(source / "nuclei.ome.tif", stage / "nuclei.ome.tif")
            table = verified_csv(source / "native.csv", record["sha256"]["native.csv"])
            widths = s["fibers"].set_index("label").min_feret_um.to_dict()
            table = table.join(
                assign_fibers(
                    table[XY], read_mask(s["mask"]), widths, s["pitch"], settings("he_nuclei")["exterior_um"]
                )
            )
            table["area_um2"] = table.pixels * np.prod(s["pitch"])
            table["section_id"], table["specimen"] = ident, s["person"]
            _, x, y = crop_parts(s["path"].name.removesuffix(".ome.tiff"))
            table[["slide_x_level0_px", "slide_y_level0_px"]] = table[XY].to_numpy() + [x, y]
            defect = root / "defects" / ident / "defect.ome.tif"
            verify_hash(defect, read_json(root / "defects/lock.json")["sections"][ident][defect.name])
            dark = defects.center_values(read_mask(defect), table[XY]).astype(bool)
            table["defect_excluded"] = dark
            table["exclusion_reason"] = np.select(
                [dark, table.region == "outside"], ["dark defect", "outside eligible fibers"], default=""
            )
            table.rename(columns={"x": "x_level0_px", "y": "y_level0_px"}).to_csv(
                stage / "nuclei.csv", index=False
            )
            write_json(
                stage / "section.json",
                {
                    "binding": signature,
                    "source": s["source_hash"],
                    "pitch": s["pitch"],
                    "shape": s["shape"],
                    "objects": len(table),
                    "excluded_by_defect": int(dark.sum()),
                    "sha256": {k: digest(stage / k) for k in ("nuclei.ome.tif", "nuclei.csv")},
                },
            )
    if read_json(target / "section.json")["binding"] != signature:
        raise ValueError(f"Different assignment {ident}")
    print("Assigned", ident, flush=True)


def ready_data():
    from atpase.sam_inputs import verified_csv

    data = new_data()
    for ident, s in data.items():
        local = study_path("cellpose_analysis") / "images/HE" / ident
        info = read_json(local / "section.json")
        if info["signature"]["source_sha256"] != s["source_hash"]:
            raise ValueError(ident)
        table = verified_csv(local / "measurements.csv", info["sha256"]["measurements.csv"])
        s.update(
            mask=local / "fibers.ome.tif",
            mask_hash=info["sha256"]["fibers.ome.tif"],
            person=ident.split()[0],
            table_hash=info["sha256"]["measurements.csv"],
            split="evaluation",
            fibers=table.loc[table.area_um2 > settings("he_nuclei")["area_um2"]].copy(),
        )
    return data


def prepare_review():
    from atpase.he_position_review import prepare

    setup()
    detector_references()
    data = ready_data()
    for ident, section in data.items():
        assign(ident, section)
    prepare(data)


def preserve_positions():
    """Recheck the original section tables against both native label rasters."""
    from atpase.expanded_review import copied
    from atpase.he_nuclear_internalization import section
    from atpase.he_position_review import root
    from experiments.he_nuclei.fields import inventory
    from hierarchical_bayes.cohort import read_analysis
    from hierarchical_bayes.nuclear_inputs import read_nuclear

    activate(ORIGINAL)
    archived = ORIGINAL.path("he_nuclear_internalization")
    data = inventory()
    bound = read_nuclear(read_analysis(study=ORIGINAL), ORIGINAL)
    qc = read_json(archived / "qc/lock.json")
    setup()
    result = {}
    for ident in data:
        for folder in ("qc", "sections"):
            copied(archived / folder / ident, root() / folder / ident)
        verify_hash(root() / "sections" / ident / "section.json", bound.hashes["sections"][ident])
        result[ident] = section(data, ident, qc, True)
    write_json(
        root() / "original_check.json",
        {"counts": result, "hashes": bound.hashes, "lock": digest(archived / "qc/lock.json")},
    )


def selected_new(data):
    return {i: s for i, s in data.items() if s["person"] in PEOPLE}


def freeze_extension(data):
    from atpase.he_position_review import freeze, root

    archived = ORIGINAL.path("he_nuclear_internalization")
    proof = read_json(root() / "original_check.json")
    verify_hash(archived / "qc/lock.json", proof["lock"])
    old = read_json(archived / "qc/lock.json")
    added = freeze(selected_new(data), root() / "qc_new")
    for ident, files in added["sections"].items():
        with populate(root() / "qc" / ident) as stage:
            if stage:
                shutil.copytree(root() / "qc_new" / ident, stage, dirs_exist_ok=True)
        for k, sha in files.items():
            verify_hash(root() / "qc" / ident / k, sha)
    locks = {**old["sections"], **added["sections"]}
    if locks.keys() != data.keys():
        raise ValueError("Position review does not cover the inventory")
    for ident, s in data.items():
        rec = read_json(root() / "qc" / ident / "decision.json")
        for key, hash_key in [("source", "source"), ("fiber_mask", "mask"), ("fiber_table", "table")]:
            if rec[key + "_sha256"] != s[hash_key + "_hash"]:
                raise ValueError(f"Different {key} {ident}")
    combined = {"binding": fingerprint([proof["lock"], digest(root() / "qc_new/lock.json")]), "sections": locks}
    write_json(root() / "qc/lock.json", combined)
    return combined


def verify_measured(item):
    from atpase.he_nuclear_internalization import section

    ident, s, qc = item
    data = {ident: s}
    section(data, ident, qc)
    return section(data, ident, qc, True)


def measure_new():
    from atpase.config import pool_config
    from atpase.he_position_report import audit
    from atpase.he_position_review import root
    from experiments.he_nuclei.fields import inventory

    setup()
    data = inventory()
    qc = freeze_extension(data)
    items = [(i, s, qc) for i, s in selected_new(data).items()]
    with ProcessPoolExecutor(min(3, settings("runtime")["jobs"]), **pool_config()) as pool:
        counts = dict(zip(selected_new(data), pool.map(verify_measured, items)))
    write_json(
        root() / "new_check.json",
        {"counts": counts, "sections": {i: digest(root() / "sections" / i / "section.json") for i in counts}},
    )
    audit(data, prepare_only=True)


def publish_positions():
    from atpase.he_position_report import publish
    from atpase.he_position_review import root
    from experiments.he_nuclei.fields import inventory

    setup()
    data = inventory()
    old = read_json(root() / "original_check.json")
    new = read_json(root() / "new_check.json")
    rows = {**old["counts"], **new["counts"]}
    for ident, sha in {**old["hashes"]["sections"], **new["sections"]}.items():
        verify_hash(root() / "sections" / ident / "section.json", sha)
    counts = {i: rows[i] for i in data}
    for verify in (False, True):
        publish(data, counts, verify=verify)


def save_readings(path, records):
    """Keep the original file order and hash when replaying signed decisions."""
    if path.exists():
        if read_json(path) != records:
            raise ValueError(f"Different visual decisions already exist at {path}")
    else:
        write_json(path, records)


def record_fields():
    from atpase.he_position_review import root

    fields = read_json(root() / "review_fields/manifest.json")["sections"]
    records = {}
    for line in (RUN / "readings/nuclear.tsv").read_text().splitlines():
        aid, vetoes, blank, note = line.split("\t")
        local = root() / "review_fields" / aid
        field = fields[aid]
        for name, sha in field["files"].items():
            verify_hash(local / name, sha)
        points, polygons = [], []
        for n in vetoes.replace("-", ""):
            x, y, w, h = field["boxes"][int(n) - 1]
            points.append({"kind": "fiber", "xy": [x + w // 2, y + h // 2], "reason": note})
        for n in blank.replace("-", ""):
            x, y, w, h = field["boxes"][int(n) - 1]
            r, b = x + w - 1, y + h - 1
            polygons.append({"xy": [[x, y], [r, y], [r, b], [x, b]], "reason": note})
        for shape in read_json(RUN / "readings/polygons.json").get(aid, []):
            path = study_path("cellpose_analysis") / "images/HE" / field["section"] / "fibers.ome.tif"
            dims = np.array(spec(path)[0][::-1])
            xy = np.rint(np.array(shape) * dims / field["overview_wh"]).astype(int)
            polygons.append({"xy": xy.tolist(), "reason": note})
        if aid in records:
            raise ValueError(f"Repeated nuclear review {aid}")
        records[aid] = {
            "files": field["files"],
            "reviewer": "Codex AI, anonymous overview and paired fields",
            "note": note,
            "polygons": polygons,
            "objects": points,
        }
    if len(records) != 30:
        raise ValueError("Incomplete new nuclear visual review")
    save_readings(root() / "qc_decisions.json", records)


def audit_sample():
    """Present anonymous fields for the new sections without revealing the scores."""
    from atpase.he_position_review import root

    archive = ORIGINAL.path("he_nuclear_internalization")
    old = read_json(archive / "audit/manifest.json")
    current = read_json(root() / "audit/manifest.json")
    for ident, sha in old["images"].items():
        if current["images"].get(ident) != sha:
            raise ValueError(f"Different historical audit image {ident}")
    ids = sorted(set(current["images"]) - set(old["images"]))
    return current, ids


def audit_sheets():
    from PIL import Image, ImageDraw

    from atpase.he_position_review import root

    manifest, ids = audit_sample()
    for start in range(0, len(ids), 20):
        sheet = Image.new("RGB", (4 * 366, 5 * 202), "white")
        draw = ImageDraw.Draw(sheet)
        for k, ident in enumerate(ids[start : start + 20]):
            path = root() / "audit" / (ident + ".jpg")
            verify_hash(path, manifest["images"][ident])
            x, y = (k % 4) * 366, (k // 4) * 202
            draw.text((x + 3, y), str(start + k + 1), font_size=15, fill="black")
            with Image.open(path) as panel:
                scale = min(360 / panel.width, 182 / panel.height)
                sheet.paste(
                    panel.resize(tuple(round(d * scale) for d in panel.size), Image.Resampling.LANCZOS),
                    (x, y + 18),
                )
        sheet.save(RUN / "readings" / f"audit{start // 20 + 1}.png")
    print("New anonymous audit fields", len(ids))


def record_audit():
    from atpase.he_position_review import root

    archive = ORIGINAL.path("he_nuclear_internalization")
    original = read_json(archive / "audit_decisions.json")
    if original["binding"] != read_json(archive / "audit/manifest.json")["binding"]:
        raise ValueError("Archived review differs")
    manifest, ids = audit_sample()
    readings = "".join((RUN / "readings/audit.txt").read_text().split())
    labels = {"i": "internalized", "p": "peripheral", "z": "zero nuclei", "u": "unresolved"}
    calls = {ident: labels[c] for ident, c in zip(ids, readings, strict=True)}
    save_readings(
        root() / "audit_decisions.json",
        {
            "binding": manifest["binding"],
            "reviewer": "Original signed audit preserved. New fields read by Codex AI on score-hidden paired panels.",
            "calls": {**original["calls"], **calls},
        },
    )
