"""Reconcile the dated study with the original archive, raw slides and saved draws."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openslide
import pandas as pd

from atpase.config import config, pool_config, settings, study_path
from atpase.expanded import LAYOUTS, ORIGINAL, PEOPLE, RUN, owner_map, verify_scans
from atpase.images import image_id, spec
from atpase.revised import archived_metadata
from atpase.sam_analysis import folder, inventory
from atpase.sam_inputs import verified_csv, verify_hash
from atpase.sam_publication import primary_hashes
from atpase.sam_review import notes_path
from atpase.stain_qc import ROOT, paired
from atpase.storage import digest, verify_links, write_json
from atpase.typing import type_section
from experiments.he_nuclei.fields import read_json


def record_check(path, value):
    """Verify an existing publication without replacing its signed records."""
    if (RUN / "verification.json").exists():
        if read_json(path) != value:
            raise ValueError(f"Verification differs from the published archive: {path}")
    else:
        write_json(path, value)


def verify_layouts(crops):
    sources = read_json(RUN / "sources.json")
    verify_hash(archived_metadata(), sources["metadata"])
    if verify_scans(ORIGINAL.path("raw").rglob("*.ndpi")) != sources["scans"]:
        raise ValueError("The NDPI inventory changed")
    new = {p for _, p in crops if p.parent.name.split()[0] in PEOPLE}
    for record in sources["scans"]:
        if record["role"] != "new":
            continue
        path = Path(record["path"])
        with openslide.OpenSlide(path) as slide:
            level = sources["layout_level"]
            if slide.level_downsamples[level] != 32:
                raise ValueError(path)
            dims = slide.level_dimensions[level]
            owner, boxes = owner_map(LAYOUTS[path.stem], dims)
            pitch = [float(slide.properties["openslide.mpp-" + k]) for k in "xy"]
            covered = np.zeros_like(owner)
            for number, (y, x, w, h, i) in enumerate(boxes, 1):
                (crop,) = [
                    p
                    for p in new
                    if p.parent.name.endswith(" " + path.stem)
                    and p.name == f"Tissue-{number}_{x * 32}_{y * 32}.ome.tiff"
                ]
                if spec(crop) != ((h * 32, w * 32), pitch):
                    raise ValueError(crop)
                covered[y : y + h, x : x + w] += owner[y : y + h, x : x + w] == i
                new.remove(crop)
            np.testing.assert_array_equal(covered, owner > 0)
    if new:
        raise ValueError(new)


def verify_color(item):
    path, root, proof = item
    ident = image_id(path)
    name = f"images/Fast_Myo/{ident}/measurements.csv"
    table = verified_csv(root / name, proof[name])
    meta = read_json(ROOT / "sections" / ident / "manifest.json")
    for method in ("primary", "ratio"):
        filename = method + ".csv"
        saved = verified_csv(ROOT / "sections" / ident / filename, meta["sha256"][filename])
        actual, record = type_section((path, root, table, proof), log_ratio=method == "ratio")
        if record != meta["source"]:
            raise ValueError(ident)
        for col in ("unresolved_reason", "typing_reason"):
            saved[col] = saved[col].fillna("")
        pd.testing.assert_frame_equal(actual, saved, check_exact=True, check_dtype=False, check_index_type=False)


def verify_inputs():
    root = study_path("cellpose_analysis")
    crops = inventory()
    verify_layouts(crops)
    print("Verified raw scans, duplicate hashes, exclusive section ownership and calibration.", flush=True)
    proof = read_json(root / "verification.json")["primary_sha256"]
    if len(crops) != 66 or primary_hashes(root, crops) != proof:
        raise ValueError("The verified 66-section publication changed")
    old = ORIGINAL.path("cellpose_analysis")
    prior = read_json(old / "verification.json")["primary_sha256"]
    for k, sha in prior.items():
        verify_hash(old / k, sha)
        if k.startswith("images/") and proof[k] != sha:
            raise ValueError(k)
    frames = [
        verified_csv(base / "fibers.csv", hashes["fibers.csv"]) for base, hashes in ((old, prior), (root, proof))
    ]
    if frames[0].groupby("stain").size().to_dict() != {"Fast Myo": 110870, "H&E": 89591}:
        raise ValueError("Unexpected baseline")
    pd.testing.assert_frame_equal(
        frames[0], frames[1].loc[~frames[1].specimen.isin(PEOPLE)].reset_index(drop=True), check_exact=True
    )
    if not (RUN / "crop_check.json").exists():
        replay_crops()
    rebuilt = read_json(RUN / "crop_check.json")
    verify_hash(RUN / "sources.json", rebuilt["sources"])
    for stain, path in crops:
        dest = folder(root, stain, path)
        sha = read_json(dest / "section.json")["signature"]["source_sha256"]
        verify_hash(path, sha)
        if path.parent.name.split()[0] in PEOPLE and rebuilt["sha256"][image_id(path)] != sha:
            raise ValueError(f"Different crop from the raw tile replay {path}")
    print("Verified the 200,461 original measurements and all automatic mask bindings.", flush=True)
    items = [(p, root, proof) for s, p in crops if s == "Fast Myo"]
    with ProcessPoolExecutor(min(4, settings("runtime")["jobs"]), **pool_config()) as pool:
        list(pool.map(verify_color, items))
    a, b, _ = paired()
    for calls, target in ((a, study_path("sam_typing")), (b, ROOT / "log_ratio")):
        saved = verified_csv(
            target / "typed_fibers.csv", read_json(target / "provenance.json")["typed_fibers_sha256"]
        )
        saved["unresolved_reason"] = saved.unresolved_reason.fillna("")
        pd.testing.assert_frame_equal(calls, saved, check_exact=True)
    print("Recomputed all primary and sensitivity assignments from registered images.", flush=True)
    verify_reviews(root, crops, proof)
    record_check(
        RUN / "input_check.json",
        {
            str(p.relative_to(RUN)): digest(p)
            for p in (
                root / "verification.json",
                root / "reviewed/verification.json",
                RUN / "sources.json",
                RUN / "crop_check.json",
                study_path("sam_typing") / "provenance.json",
                ROOT / "log_ratio/provenance.json",
            )
        },
    )


def verify_reviews(root, crops, proof):
    from tests.verify_study import verify_reviewed_overviews

    old = ORIGINAL.path("cellpose_analysis")
    trusted = read_json(old / "reviewed/verification.json")
    current = read_json(root / "reviewed/verification.json")
    if (
        current["primary_before_sha256"] != proof
        or current["primary_after_sha256"] != proof
        or len(current["he_sections_sha256"]) != 44
    ):
        raise ValueError("Primary and reviewed masks differ in provenance")
    for key, sha in trusted["small_review_sha256"].items():
        verify_hash(RUN / "original_replay/reviewed" / key, sha)
        verify_hash(root / "reviewed" / key.replace("small_profiles/", "original_small_profiles/"), sha)
    for key, sha in current["small_review_sha256"].items():
        verify_hash(root / "reviewed" / key, sha)
    for stain, path in crops:
        dest = folder(root / "reviewed", stain, path)
        if path.parent.name.split()[0] not in PEOPLE:
            original = folder(old / "reviewed", stain, path)
            verify_hash(notes_path(root, stain, path), digest(notes_path(old, stain, path)))
            for key in ("decisions.csv", "measurements.csv", "fibers.ome.tif"):
                verify_hash(dest / key, digest(original / key))
        if stain == "H&E":
            verify_hash(dest / "review.json", current["he_sections_sha256"][dest.name])
        else:
            review_inputs = read_json(dest / "review.json")["inputs"]
            verify_hash(notes_path(root, stain, path), review_inputs["notes_sha256"])
            if (
                review_inputs["automatic_sha256"]
                != read_json(folder(root, stain, path) / "section.json")["sha256"]
            ):
                raise ValueError(dest)
        for name, sha in read_json(dest / "review.json")["sha256"].items():
            verify_hash(dest / name, sha)
    verify_reviewed_overviews(root, crops)
    print("Verified the original decisions, staged replay and extended review hashes.", flush=True)


def verify_age_inputs(analysis_config=RUN / "bayes.yaml"):
    from hierarchical_bayes.age_matched import load_inputs

    archived, prior, panels, ages, output, binding = load_inputs(RUN / "age.yaml", metadata_path=archived_metadata())
    current, nuclear, roster, metadata, destination, _ = load_inputs(analysis_config)
    if (panels, ages, output, binding) != (
        roster,
        metadata,
        destination,
        read_json(output / "effective_config.json"),
    ):
        raise ValueError("Age comparison binding changed")
    for left, right in [
        (archived.fibers, current.fibers),
        (prior.fibers, nuclear.fibers),
        (prior.sections, nuclear.sections),
    ]:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)
    print("Verified unchanged age-matched measurements and the refit binding.")


def verify_morphology(a):
    import arviz as az

    from atpase.tissues import tissue_names
    from hierarchical_bayes.cohort import TYPE_COMPARISONS, select_fibers
    from hierarchical_bayes.contrasts import section_comparisons
    from hierarchical_bayes.figures import annotation
    from hierarchical_bayes.model import prepare
    from hierarchical_bayes.report import selected_attempts, summarize

    rows, pieces, expected = [], [], {}
    names = tissue_names(a.coverage.image_id)
    for (metric, mode), record in selected_attempts(a)[0].items():
        trace = a.output / record["trace"]
        verify_hash(trace, record["trace_sha256"])
        data = az.from_netcdf(trace)
        estimates = summarize(data.posterior, metric, mode, a.people_per_group)
        rows.extend(estimates)
        frame = select_fibers(a.fibers, mode)
        for row in estimates:
            key = row["contrast"]
            n = len(frame)
            if key in TYPE_COMPARISONS:
                group, _ = TYPE_COMPARISONS[key]
                if group:
                    n = frame.group.eq(group).sum()
            elif key in ("type_1", "type_2"):
                n = frame.fiber_type.eq(key).sum()
            expected[metric, key] = (annotation(row), len(frame), n)
        design = prepare(a.fibers, metric, mode, a.config["priors"])
        part = section_comparisons(a, data.posterior, metric, mode, design)
        pieces.append(part)
        for r in part.itertuples():
            key = f"{r.stratum}/{r.person}/{names[r.section_a]}/{names.get(r.section_b, '—')}"
            caption = annotation(r._asdict()) if r.status == "Estimated" else r.status
            n = len(frame) if r.stratum == "all" else frame.fiber_type.eq(r.stratum).sum()
            expected[metric, key] = (caption, n, r.n_a + (0 if pd.isna(r.n_b) else r.n_b))
        data.close()
    for name, computed in (
        ("contrasts", pd.DataFrame(rows)),
        ("section_contrasts", pd.concat(pieces)),
        ("section_coverage", a.coverage),
    ):
        saved = pd.read_csv(a.output / (name + ".csv"), float_precision="round_trip")
        order = ["image_id"] if name == "section_coverage" else ["metric", "mode"]
        if name == "contrasts":
            order.append("contrast")

        def ordered(frame, keys=order):
            return frame.sort_values(keys, kind="stable").reset_index(drop=True)

        nullable = {k: "Int64" for k, v in computed.dtypes.items() if str(v) == "Int64"}
        pd.testing.assert_frame_equal(
            ordered(computed),
            ordered(saved.astype(nullable)),
            check_dtype=False,
            check_names=False,
            atol=1e-10,
            rtol=1e-12,
        )
    plots = pd.read_csv(a.output / "figure_manifest.csv")
    for style in ("super_violin", "super_beeswarm"):
        subset = plots.loc[plots["style"].eq(style)]
        actual = {(r.metric, r.contrast): (r.annotation, r.fibers, r.panel_fibers) for r in subset.itertuples()}
        if len(subset) != len(expected) or actual != expected:
            raise ValueError(f"{style} annotations or denominators differ from posterior draws")
    if plots.png.nunique() != 24 or not all((a.output / p).is_file() for p in plots.png):
        raise ValueError("Incomplete superplot inventory")
    print(f"Verified {len(plots)} annotations and panel counts against the morphology posteriors.")


def verify_nuclei(a, nuclear):
    import arviz as az

    from atpase.nuclear_display import strict_counts
    from hierarchical_bayes import expanded_outcomes as rules
    from hierarchical_bayes.central_prevalence import CENTRAL
    from hierarchical_bayes.nuclear_fitting import checkpoint_directory, latest
    from hierarchical_bayes.nuclear_model import fitted_draws
    from hierarchical_bayes.nuclear_report import interval

    root = nuclear.source
    qc = read_json(root / "qc/lock.json")["sections"]
    verified = {}
    for name in ("original", "new"):
        proof = read_json(root / (name + "_check.json"))
        verified.update(proof.get("hashes", proof)["sections"])
    if verified != nuclear.hashes["sections"] or len(verified) != 44 or qc.keys() != verified.keys():
        raise ValueError("Missing or altered native overlap checks")
    for ident in verified:
        for name, sha in qc[ident].items():
            verify_hash(root / "qc" / ident / name, sha)
        binding = read_json(root / "qc" / ident / "decision.json")
        for name, sha in binding["nuclear_sha256"].items():
            verify_hash(study_path("stardist_optimization") / "sections" / ident / name, sha)
        for name, sha in read_json(root / "sections" / ident / "section.json")["sha256"].items():
            verify_hash(root / "sections" / ident / name, sha)
    nuclear.hashes["outcome_rules"] = digest(Path(rules.__file__))
    results = a.output / "he_nuclear"
    contrasts = pd.read_csv(results / "contrasts.csv", float_precision="round_trip").set_index("model")
    models = rules.expanded_designs(nuclear, a.config["nuclear"]["central_cutoff"])
    if len(contrasts) != len(models) or len(models) != 5:
        raise ValueError("Missing nuclear contrasts")
    for model in models:
        central = model.name == CENTRAL
        path = checkpoint_directory(a, nuclear, create=False, central=central)
        record = latest(path, model)
        trace = az.from_netcdf(path / record["trace"])
        _, draws = fitted_draws(model, trace.posterior)
        row = contrasts.loc[model.name]
        for key, value in interval(draws).items():
            if row[key] != value:
                raise ValueError((model.name, key, value, row[key]))
        if (
            row.fibers != model.cells.n.sum()
            or row.probability != (draws < 0 if model.radial else draws > 0).mean()
        ):
            raise ValueError(model.name)
        if central:
            saved = pd.read_csv(results / "central_contrast_draws.csv", float_precision="round_trip")
            np.testing.assert_array_equal(saved.patient_minus_control_pp, draws.ravel())
        if central or model.cutoff == nuclear.cutoffs[0]:
            saved = pd.read_csv(results / (("central_" if central else "") + "section_counts.csv"))
            observed = strict_counts(nuclear.fibers, model.cutoff)
            observed = observed.reindex(saved.section, fill_value=0)
            np.testing.assert_array_equal(observed[["positive", "n"]], saved[["positive", "evaluable"]])
        trace.close()
    print("Verified registered overlap and exclusion proofs, nuclear contrasts and strict prevalence counts.")


def verify_reports():
    from hierarchical_bayes.cohort import read_analysis
    from hierarchical_bayes.nuclear_inputs import read_nuclear
    from tests.verify_study import verify_tissue_galleries

    for name, sha in read_json(RUN / "input_check.json").items():
        verify_hash(RUN / name, sha)
    a = read_analysis(RUN / "bayes.yaml", study=config())
    nuclear = read_nuclear(a, config())
    if (
        len(a.coverage),
        len(a.fibers),
        a.fibers.fiber_type.ne("unresolved").sum(),
        len(nuclear.sections),
        nuclear.fibers.radial_eligible.sum(),
    ) != (20, 115065, 107486, 42, 68753):
        raise ValueError("Unexpected expanded denominators")
    verify_age_inputs()
    verify_morphology(a)
    verify_nuclei(a, nuclear)
    verify_tissue_galleries(inventory(), a, nuclear)
    for name, sha in read_json(ROOT / "verification.json").items():
        verify_hash(ROOT / name, sha)
    from atpase.expanded_report import comparison, diagnostics

    ratio = read_analysis(RUN / "sensitivity.yaml")
    summaries = {
        "comparison": comparison(a.output),
        "diagnostics": diagnostics(a.output, ratio.output, study_path("age_matched")),
    }
    for key, table in summaries.items():
        pd.testing.assert_frame_equal(
            table, pd.read_csv(RUN / (key + ".csv"), dtype=str).astype(table.dtypes), check_exact=True
        )
    for name, sha in read_json(RUN / "methods.json").items():
        package = "hierarchical_bayes" if name == "expanded_outcomes.py" else "atpase"
        verify_hash(Path(__file__).resolve().parents[1] / package / name, sha)
    pages = sorted(RUN.rglob("*.html"))
    if RUN / "index.html" not in pages:
        raise ValueError("Missing index")
    for page in pages:
        verify_links(page)
    record_check(
        RUN / "verification.json",
        {
            "reports": {str(p.relative_to(RUN)): digest(p) for p in pages},
            "inputs": digest(RUN / "input_check.json"),
            "nuclear": nuclear.hashes,
            "analysis": a.effective["sha256"],
        },
    )
    print(f"Verified the 66-section study, 352 overview images, and all links in {len(pages)} HTML pages.")


def main():
    from atpase.revised import RUN as revised
    if study_path("results") == revised:
        from tests.verify_revised import main as verify_revised
        verify_inputs()
        return verify_revised()
    if study_path("results") != RUN:
        raise ValueError("Use the dated run configuration")
    verify_inputs()
    verify_reports()


def replay_slide(item):
    """Compare every compressed tile, ignoring only output-specific OME headers."""
    import tempfile

    import tifffile

    from atpase.crops import _write_crop

    path, paths = item
    cfg = settings("cropping")
    settings("runtime")["crop_write_workers"] = min(3, settings("runtime")["crop_write_workers"])
    result = {}
    with openslide.OpenSlide(path) as slide, tempfile.TemporaryDirectory() as work:
        owner, boxes = owner_map(LAYOUTS[path.stem], slide.level_dimensions[5])
        for number, (y, x, w, h, i) in enumerate(boxes, 1):
            name = f"Tissue-{number}_{x * 32}_{y * 32}.ome.tiff"
            (actual,) = [crop for crop in paths if crop.name == name]
            temp = Path(work) / name
            _write_crop(
                slide,
                x * 32,
                y * 32,
                w * 32,
                h * 32,
                temp,
                tuple(cfg["tile_px"]),
                cfg["pyramid_levels"],
                cfg["pyramid_downsample"],
                ownership=owner[y : y + h, x : x + w] == i,
            )
            with (
                tifffile.TiffFile(actual) as old,
                tifffile.TiffFile(temp) as new,
                actual.open("rb") as a,
                temp.open("rb") as b,
            ):
                levels = [t.series[0].levels for t in (old, new)]
                if any(len(s) != cfg["pyramid_levels"] for s in levels):
                    raise ValueError(f"Incomplete pyramid {actual}")
                for published, rebuilt in zip(*levels, strict=True):
                    p, q = published.pages[0], rebuilt.pages[0]
                    if p.shape != q.shape or p.databytecounts != q.databytecounts:
                        raise ValueError(f"Different pyramid encoding {actual}")
                    for off, other, count in zip(p.dataoffsets, q.dataoffsets, p.databytecounts, strict=True):
                        a.seek(off)
                        b.seek(other)
                        if a.read(count) != b.read(count):
                            raise ValueError(f"Different image tile {actual} at {off}")
            result[image_id(actual)] = digest(actual)
            print("Reproduced", image_id(actual), flush=True)
    return result


def replay_crops():
    crops = inventory()
    jobs = []
    for row in read_json(RUN / "sources.json")["scans"]:
        if row["role"] == "new":
            slide = Path(row["path"])
            jobs.append((slide, [p for _, p in crops if p.parent.name.endswith(" " + slide.stem)]))
    jobs.sort(key=lambda job: -len(job[1]))
    with ProcessPoolExecutor(min(4, settings("runtime")["jobs"]), **pool_config()) as pool:
        hashes = {k: v for result in pool.map(replay_slide, jobs) for k, v in result.items()}
    if len(hashes) != 39:
        raise ValueError("Incomplete new crop replay")
    record_check(RUN / "crop_check.json", {"sources": digest(RUN / "sources.json"), "sha256": hashes})


if __name__ == "__main__":
    import argparse

    from atpase.config import activate, load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("crops", "inputs", "reports"))
    args = parser.parse_args()
    activate(load_config(RUN / "config.yaml"))
    {"crops": replay_crops, "inputs": verify_inputs, "reports": verify_reports}[args.stage]()
