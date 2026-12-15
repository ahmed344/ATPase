"""Stage the extended automatic and visual publications, preserving archived signatures."""

import shutil

import cv2
import pandas as pd
import yaml

from atpase.config import activate, config, load_config, settings, study_path
from atpase.expanded import ORIGINAL, PEOPLE, RUN
from atpase.sam_analysis import (
    FILES,
    check_files,
    clean_checkpoint,
    folder,
    frozen_record,
    inventory,
    signature,
)
from atpase.sam_inputs import verify_hash
from atpase.sam_panels import make_panels
from atpase.sam_review import notes_path, review_section
from atpase.storage import digest, populate, write_json
from experiments.he_nuclei.fields import read_json


def copied(src, dest):
    with populate(dest) as stage:
        if stage:
            shutil.copytree(src, stage, dirs_exist_ok=True)


def original_masks():
    source = ORIGINAL.path("cellpose_analysis")
    target = study_path("cellpose_analysis")
    proof = read_json(source / "verification.json")["primary_sha256"]
    for path, sha in proof.items():
        verify_hash(source / path, sha)
    for sub in (
        "images/HE",
        "images/Fast_Myo",
        "reviewed/images/HE",
        "reviewed/images/Fast_Myo",
        "reviewed/inputs",
        "reviewed/small_profiles",
    ):
        dest = target / sub if sub != "reviewed/small_profiles" else target / "reviewed/original_small_profiles"
        copied(source / sub, dest)
    for name in ("he_cleanup_validation.csv", "he_reference_marks.csv"):
        shutil.copyfile(source / name, target / name)
    for path, sha in proof.items():
        if path.startswith("images/"):
            verify_hash(target / path, sha)


def process(stain, path):
    base = study_path("sam_before_he_small_review")
    target = study_path("cellpose_analysis")
    src, dest = (folder(root, stain, path) for root in (base, target))
    record = read_json(src / "section.json")
    check_files(src, record)
    proof = {str((src / k).relative_to(base)): digest(src / k) for k in (*FILES, "section.json")}
    if stain == "H&E":
        make_panels(src, path, stain)
    with populate(dest) as stage:
        if stage:
            clean_checkpoint(src, stage, signature(stain, path, frozen_record(stain)), proof)
    make_panels(dest, path, stain)
    print("Ready", src.name, flush=True)
    return proof


def stage():
    activate(load_config(RUN / "config.yaml"))
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    original_masks()
    base = study_path("sam_before_he_small_review")
    target = study_path("cellpose_analysis")
    done, proof = set(), {}
    for stain, path in inventory():
        if path.parent.name.split()[0] in PEOPLE:
            proof.update(process(stain, path))
            done.add(path)
    if len(done) != 39:
        raise ValueError("Expected 39 new crops")
    # Sheet signatures bind the bytes of this file, including its original key order.
    marker = base / "verification.json"
    if marker.is_file():
        if read_json(marker)["primary_sha256"] != proof:
            raise ValueError("The pre-review publication changed")
    else:
        write_json(marker, {"primary_sha256": proof})
    all_crops = inventory()
    counts = {}
    for stain, path in all_crops:
        dest = folder(target, stain, path)
        counts[stain] = counts.get(stain, 0) + read_json(dest / "section.json")["n_fibers"]
    settings("sam_publication")["reference_fibers"] = counts
    settings("he_nuclei")["eligible_count"] = sum(
        (pd.read_csv(folder(target, s, p) / "measurements.csv").area_um2 > settings("he_nuclei")["area_um2"])
        .sum()
        .item()
        for s, p in all_crops
        if s == "H&E"
    )
    settings("he_nuclei")["evaluation"] = list(dict.fromkeys([*settings("he_nuclei")["evaluation"], *PEOPLE]))
    before = pd.concat(
        [pd.read_csv(folder(base, s, p) / "measurements.csv") for s, p in all_crops if s == "H&E" and p in done]
    )
    settings("extension")["small_inventory"] = [
        len(before),
        int((before.area_um2 < settings("he_cleanup")["small_area_um2"]).sum()),
    ]
    settings("paths")["experiments"]["stardist_optimization"] = "detector"
    config().filename.write_text(yaml.safe_dump(config().values, sort_keys=False))
    from atpase.he_visual_review import make_sheets

    make_sheets(target)


def record_panels():
    """Import ranked findings only after the paired fields and galleries are read."""
    notes = {}
    for line in (RUN / "readings/panels.tsv").read_text().splitlines():
        coords, large, small, note = line.split("\t")
        if coords in notes:
            raise ValueError(f"Duplicate panel review at {coords}")
        notes[coords] = (large, small, note)
    target = study_path("cellpose_analysis")
    for stain, path in inventory():
        if path.parent.name.split()[0] not in PEOPLE:
            continue
        base = study_path("sam_before_he_small_review") if stain == "H&E" else target
        src = folder(base, stain, path)
        coords = src.name.split("__")[-1]
        if coords not in notes:
            raise ValueError(f"Missing review for {src.name}")
        large, small, text = notes.pop(coords)
        panels = src / "panels"
        meta = read_json(panels / "panels.json")
        for name, sha in meta["sha256"].items():
            verify_hash(panels / name, sha)
        targets = pd.read_csv(panels / "review_targets.csv")
        flags = {}
        for kind, numbers in (("largest", large), ("smallest", small)):
            for rank in numbers.replace("-", ""):
                (row,) = [r for r in targets.itertuples() if f"{kind}_{rank}" in r.selection.split()]
                flags[str(row.label)] = (
                    "No separate intact transverse muscle perimeter on the ranked view. " + text
                    if kind == "largest"
                    else "Small fragment, clear space or internal stain without an intact muscle perimeter."
                )
        signed = {
            "image_id": src.name,
            "stain": stain,
            "reviewer": "Codex AI, visual panel review",
            "panels_sha256": digest(panels / "panels.json"),
            "mask_sha256": digest(src / "fibers.ome.tif"),
            "field_notes": [
                f"Field {i + 1} in joint section assessment. {text}"
                for i in range(len(meta["windows_xywh_level0"]))
            ],
            "largest_notes": f"{text} Excluded ranks {large}.",
            "smallest_notes": f"{text} Excluded ranks {small}.",
            "other_reviewed_decision": "keep",
            "exclude": flags,
        }
        for root in {base, target}:
            name = notes_path(root, stain, path)
            if name.exists() and read_json(name) != signed:
                raise ValueError(f"Different panel review exists {src.name}")
            write_json(name, signed)
        if stain == "H&E" and not (folder(base / "reviewed", stain, path) / "review.json").exists():
            review_section(base, stain, path, verify_only=False)
        print("Recorded panels", src.name, flush=True)
    if notes:
        raise ValueError(f"Unknown sections {notes.keys()}")


def reconcile_extension(root, verify_only):
    from concurrent.futures import ProcessPoolExecutor

    from atpase.config import pool_config
    from atpase.he_review_publication import _reconcile_one, csv, same
    from atpase.he_visual_review import sources, visual_decisions

    original = ORIGINAL.path("cellpose_analysis")
    archive = study_path("sam_before_he_small_review")
    proof = read_json(archive / "verification.json")["primary_sha256"]
    signed = visual_decisions(root)
    trusted = read_json(original / "reviewed/verification.json")
    for name, sha in trusted["small_review_sha256"].items():
        verify_hash(root / "reviewed" / name.replace("small_profiles/", "original_small_profiles/"), sha)
    results = {}
    for stain, path in inventory():
        if stain != "H&E" or path.parent.name.split()[0] in PEOPLE:
            continue
        dest = folder(root / "reviewed", stain, path)
        verify_hash(dest / "review.json", trusted["he_sections_sha256"][dest.name])
        for name, sha in read_json(dest / "review.json")["sha256"].items():
            verify_hash(dest / name, sha)
        verify_hash(notes_path(root, stain, path), digest(notes_path(original, stain, path)))
        results[dest.name] = (
            csv(dest / "measurements.csv"),
            csv(dest / "decisions.csv"),
            read_json(notes_path(root, stain, path)),
        )
    counts = csv(original / "he_cleanup_counts.csv").to_dict("records")
    items = [
        (root, path, src, signed[signed.image_id == src.name], [], proof, verify_only) for path, src in sources()
    ]
    with ProcessPoolExecutor(max_workers=min(3, settings("runtime")["jobs"]), **pool_config()) as pool:
        for (_, _, src, *_), (result, count, _, _) in zip(items, pool.map(_reconcile_one, items)):
            results[src.name] = result
            counts.append(count)
            print("Reconciled", src.name, flush=True)
    counts = pd.DataFrame(counts)
    slides = counts.drop(columns="image_id").groupby("source_slide", sort=False).sum().reset_index()
    for name, table in (("he_cleanup_counts.csv", counts), ("he_cleanup_by_slide.csv", slides)):
        if not verify_only:
            table.to_csv(root / name, index=False)
        same(csv(root / name), table)
    return results


def record_small():
    """Import the paired sheet readings in candidate order, one outcome per image."""
    from atpase.he_visual_review import PER_SHEET, record_sheet

    target = study_path("cellpose_analysis")
    total = settings("extension")["small_inventory"][1]
    codes = ["n"] * total
    # Every field was read. The compact transcript lists exceptions to n (artifact).
    assigned = set()
    readings = read_json(RUN / "readings/small.json")
    if set(readings) != {str(k // 512 + 1) for k in range(0, total, 512)}:
        raise ValueError("Missing or unexpected contact sheet")
    for number, groups in readings.items():
        for code, entries in groups.items():
            for value in entries.split():
                ends = list(map(int, value.split("-")))
                for k in range(ends[0], ends[-1] + 1):
                    if k in assigned or (k - 1) // 512 + 1 != int(number) or not 1 <= k <= total:
                        raise ValueError(f"Check reading {k} on sheet {number}")
                    assigned.add(k)
                    codes[k - 1] = code
    for start in range(0, total, PER_SHEET):
        record_sheet(
            target,
            start // PER_SHEET + 1,
            "".join(codes[start : start + PER_SHEET]),
            "Codex AI, blinded paired contact sheets (reduced views)",
        )
    print(pd.Series(codes).value_counts(), flush=True)


def publish():
    from atpase.sam_publication import finish

    activate(load_config(RUN / "config.yaml"))
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    finish(study_path("cellpose_analysis"), inventory(), "run")
