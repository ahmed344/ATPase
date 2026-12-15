"""Paired interior scores, randomized native context readings and stain QC."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from atpase.config import (
    activate,
    config,
    load_config,
    pool_config,
    settings,
    study_path,
)
from atpase.expanded import ORIGINAL, PEOPLE, RUN
from atpase.images import (
    boundaries,
    image_id,
    read_level,
    read_mask,
    sections,
)
from atpase.sam_analysis import folder
from atpase.sam_inputs import typing_settings, verified_csv, verify_hash
from atpase.storage import digest, populate, write_json
from atpase.typing import type_section
from experiments.he_nuclei.fields import read_json

ROOT = RUN / "stain_qc"
KEY = ["image_id", "label"]


def measure(path):
    primary = study_path("cellpose_analysis")
    dest = folder(primary, "Fast Myo", path)
    output = ROOT / "sections" / dest.name
    with populate(output) as stage:
        if stage:
            meta = read_json(dest / "section.json")
            hashes = {**meta["sha256"], "section.json": digest(dest / "section.json")}
            proof = {str((dest / name).relative_to(primary)): sha for name, sha in hashes.items()}
            table = verified_csv(dest / "measurements.csv", hashes["measurements.csv"])
            for name in ("primary", "ratio"):
                calls, record = type_section((path, primary, table, proof), log_ratio=name == "ratio")
                calls.to_csv(stage / (name + ".csv"), index=False)
            write_json(
                stage / "manifest.json",
                {
                    "source": record,
                    "settings": typing_settings(config().values),
                    "sha256": {k: digest(stage / k) for k in ("primary.csv", "ratio.csv")},
                },
            )


def measure_all():
    activate(load_config(RUN / "config.yaml"))
    paths = [p for stain, p in sections() if stain == "Fast Myo"]
    if len(paths) != settings("sam_publication")["reference_sections"]["Fast Myo"]:
        raise ValueError("Incomplete Fast Myo inventory")
    with ProcessPoolExecutor(max_workers=settings("runtime")["jobs"], **pool_config()) as pool:
        list(pool.map(measure, paths))


def collect(method):
    frames, records = [], {}
    for stain, path in sections():
        if stain != "Fast Myo":
            continue
        ident = image_id(path)
        root = ROOT / "sections" / ident
        meta = read_json(root / "manifest.json")
        if meta["settings"] != typing_settings(config().values):
            raise ValueError(f"Stale stain settings for {ident}")
        records[ident] = meta["source"]
        name = method + ".csv"
        frame = verified_csv(root / name, meta["sha256"][name])
        frame["unresolved_reason"] = frame.unresolved_reason.fillna("")
        if len(frame):
            frames.append(frame)
    if len(records) != 22:
        raise ValueError("Incomplete color inventory")
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated(KEY).any() or not frame.fiber_type.eq("unresolved").equals(frame.unresolved_reason.ne("")):
        raise ValueError("Unbound or unexplained calls")
    return frame, records


def blind():
    calls, _ = collect("primary")
    rng = np.random.default_rng(settings("typing")["random_seed"])
    samples = []
    for ident, local in calls.groupby("image_id"):
        if ident.split()[0] in (*PEOPLE, "C2", "C3"):
            for _, group in local.groupby("fiber_type"):
                samples.extend(
                    group.loc[rng.choice(group.index, min(len(group), 3), replace=False)].to_dict("records")
                )
    rng.shuffle(samples)
    selected = pd.DataFrame(samples)
    selected["id"] = np.arange(1, len(samples) + 1)
    with populate(ROOT / "blind") as stage:
        if stage:
            for stain, path in sections():
                if stain != "Fast Myo":
                    continue
                group = selected.loc[selected.image_id.eq(image_id(path))]
                if group.empty:
                    continue
                rgb, scales, stride = read_level(path, settings("typing")["level"])
                mask = read_mask(folder(study_path("cellpose_analysis"), stain, path) / "fibers.ome.tif")[
                    :: stride[1], :: stride[0]
                ]
                for row in group.itertuples():
                    side = round(220 / scales[0])
                    cx, cy = int(row.centroid_x_level0_px / stride[0]), int(row.centroid_y_level0_px / stride[1])
                    x, y = max(0, cx - side // 2), max(0, cy - side // 2)
                    patch = rgb[y : y + side, x : x + side].copy()
                    hit = mask[y : y + side, x : x + side] == row.label
                    patch[boundaries(hit) > 0] = (0, 245, 223)
                    Image.fromarray(patch).save(stage / f"{row.id:03d}.png")
            selected["sha256"] = [digest(stage / f"{i:03d}.png") for i in selected.id]
            selected[["id", *KEY, "sha256"]].to_csv(stage / "key.csv", index=False)
    print("Blinded fields", len(samples))


def paired():
    a, records = collect("primary")
    b, others = collect("ratio")
    if records != others:
        raise ValueError("Method bindings differ")
    pd.testing.assert_frame_equal(a[[*KEY, "fragment"]], b[[*KEY, "fragment"]], check_exact=True)
    for k in settings("typing")["neighbors"]:
        pd.testing.assert_series_equal(a[f"n_neighbors_{k}"], b[f"n_neighbors_{k}"])
    old = ORIGINAL.path("sam_typing")
    baseline = verified_csv(old / "typed_fibers.csv", read_json(old / "provenance.json")["typed_fibers_sha256"])
    baseline["unresolved_reason"] = baseline.unresolved_reason.fillna("")
    prior = a.loc[~a.specimen.isin(PEOPLE)].reset_index(drop=True)
    pd.testing.assert_frame_equal(baseline, prior, check_exact=True, check_dtype=False)
    return a, b, records


def publish_typing():
    from copy import deepcopy

    import yaml

    from atpase.sam_inputs import fast_myo_tables

    activate(load_config(RUN / "config.yaml"))
    a, b, records = paired()
    manifest, fibers, proof, _ = fast_myo_tables(study_path("cellpose_analysis"), settings("sam_publication"))
    if set(manifest.image_id) != set(records):
        raise ValueError("Unexpected section list")
    for ident, record in records.items():
        for name, sha in record["sha256"].items():
            if sha != proof[f"images/Fast_Myo/{ident}/{name}"]:
                raise ValueError(f"Changed input {ident}/{name}")
    ratio = deepcopy(config())
    ratio.values["extension"]["color_score"] = "log((B+1)/(R+1))"
    ratio.values["paths"]["main"]["sam_typing"] = "stain_qc/log_ratio"
    fit_config = yaml.safe_load((RUN / "bayes.yaml").read_text())
    fit_config.update(study_config="ratio.yaml", output="stain_qc/sensitivity")
    for name, value in (("ratio.yaml", ratio.values), ("sensitivity.yaml", fit_config)):
        (RUN / name).write_text(yaml.safe_dump(value, sort_keys=False))
    for study, table in ((config(), a), (ratio, b)):
        pd.testing.assert_frame_equal(table[fibers.columns], fibers, check_exact=True)
        output = study.path("sam_typing")
        with populate(output) as stage:
            if stage:
                table.to_csv(stage / "typed_fibers.csv", index=False)
                write_json(
                    stage / "provenance.json",
                    {
                        "settings": typing_settings(study.values),
                        "sections": records,
                        "primary_sha256": {k: proof[k] for k in ("fibers.csv", "sections.csv")},
                        "typed_fibers_sha256": digest(stage / "typed_fibers.csv"),
                    },
                )
        saved = verified_csv(
            output / "typed_fibers.csv", read_json(output / "provenance.json")["typed_fibers_sha256"]
        )
        saved["unresolved_reason"] = saved.unresolved_reason.fillna("")
        pd.testing.assert_frame_equal(saved, table, check_exact=True, check_dtype=False)


def fit_morphology():
    import arviz as az

    from hierarchical_bayes.cohort import FITS, read_analysis
    from hierarchical_bayes.fitting import bind_run, run_fits
    from hierarchical_bayes.report import predictive_checks, summarize, tail_mismatch

    for name in ("bayes", "sensitivity"):
        a = read_analysis(RUN / (name + ".yaml"))
        print(a.coverage.groupby("person")[["all", "type_1", "type_2", "unresolved"]].sum(), flush=True)
        a.output.mkdir(exist_ok=True, parents=True)
        bind_run(a, create=True)
        summaries, checks, attempts = [], [], []
        for metric, mode in FITS:
            if name == "sensitivity" and mode != "typed":
                continue
            for confirm in (False, True):
                run_fits(a, [(metric, mode)], confirm_predictive=confirm)
                paths = sorted((a.output / "fits" / f"{metric}_{mode}").glob("attempt_*.json"))
                last = read_json(paths[-1])
                trace = a.output / last["trace"]
                verify_hash(trace, last["trace_sha256"])
                fit = az.from_netcdf(trace)
                rows = pd.DataFrame(predictive_checks(a, fit.posterior, metric, mode))
                rows.to_csv(trace.with_name(trace.stem + "_predictive.csv"), index=False)
                if last["attempt"] == 1 and not last["warnings"] and tail_mismatch(rows):
                    fit.close()
                    continue
                summaries.extend(summarize(fit.posterior, metric, mode, a.people_per_group))
                checks.append(rows)
                attempts.extend(read_json(p) for p in paths)
                fit.close()
                break
        if name == "sensitivity":
            pd.DataFrame(summaries).to_csv(a.output / "contrasts.csv", index=False)
            pd.concat(checks).to_csv(a.output / "predictive.csv", index=False)
            pd.DataFrame(attempts).to_csv(a.output / "attempts.csv", index=False)


def discordant():
    """Inspect direct type reversals, separated from the original visual sample."""
    activate(load_config(RUN / "config.yaml"))
    a, b, _ = paired()
    a["alternative"] = b.fiber_type
    a["ratio_confidence"] = b.model_confidence
    a["brightness"] = b[["interior_r", "interior_g", "interior_b"]].mean(axis=1)
    reversals = a.loc[
        a.fiber_type.ne(b.fiber_type) & a.fiber_type.ne("unresolved") & b.fiber_type.ne("unresolved")
    ]
    selected = pd.concat(
        [
            g.sample(min(len(g), len(g) if p in PEOPLE else 7), random_state=116)
            for p, g in reversals.groupby("specimen")
        ]
    ).reset_index(drop=True)
    with populate(ROOT / "discordant") as stage:
        if stage:
            canvas = Image.new("RGB", (960, 136 * ((len(selected) + 7) // 8)), "white")
            draw = ImageDraw.Draw(canvas)
            for stain, path in sections():
                if stain != "Fast Myo":
                    continue
                group = selected.loc[selected.image_id.eq(image_id(path))]
                if group.empty:
                    continue
                rgb, scales, stride = read_level(path, settings("typing")["level"])
                mask = read_mask(folder(study_path("cellpose_analysis"), stain, path) / "fibers.ome.tif")[
                    :: stride[1], :: stride[0]
                ]
                for row in group.itertuples():
                    side = round(190 / scales[0])
                    cx, cy = int(row.centroid_x_level0_px / stride[0]), int(row.centroid_y_level0_px / stride[1])
                    x, y = max(0, cx - side // 2), max(0, cy - side // 2)
                    patch = rgb[y : y + side, x : x + side].copy()
                    hit = mask[y : y + side, x : x + side] == row.label
                    patch[boundaries(hit) > 0] = (0, 245, 223)
                    px, py = row.Index % 8 * 120, row.Index // 8 * 136
                    canvas.paste(Image.fromarray(patch).resize((119, 119)), (px, py + 16))
                    draw.text(
                        (px, py),
                        f"{row.Index + 1} {row.specimen} {row.fiber_type[-1]} to {row.alternative[-1]}",
                        fill="black",
                    )
            canvas.save(stage / "fields.png")
            selected.to_csv(stage / "key.csv", index_label="index0")
            reversals.to_csv(stage / "all.csv", index=False)


def render_stain():
    from atpase.images import outlined
    from atpase.section_overviews import FAST, color_map
    from atpase.tissues import tissue_names

    activate(load_config(RUN / "config.yaml"))
    a, b, records = paired()
    names = tissue_names(records)
    for stain, path in sections():
        if stain != "Fast Myo":
            continue
        ident = image_id(path)
        root = folder(study_path("cellpose_analysis"), stain, path)
        with populate(ROOT / "plates" / ident) as stage:
            if stage is None:
                continue
            verify_hash(path, records[ident]["source_sha256"])
            rgb, scales, (rx, ry) = read_level(path, settings("typing")["level"])
            mask = read_mask(root / "fibers.ome.tif")[::ry, ::rx].copy()
            excluded = read_mask(root / "excluded.ome.tif")[::ry, ::rx].copy()
            primary, ratio = [t.loc[t.image_id.eq(ident)] for t in (a, b)]
            slide = Image.new("RGB", (1200, 435), "white")
            draw = ImageDraw.Draw(slide)
            for i, (caption, df) in enumerate(
                (("Fast Myo", None), ("B minus R", primary), ("log blue / red", ratio))
            ):
                view = rgb if df is None or df.empty else color_map(rgb, mask, df, df.fiber_type, FAST, True)
                im = Image.fromarray(view)
                im.thumbnail((397, 398), Image.Resampling.LANCZOS)
                slide.paste(im, (i * 400 + (400 - im.width) // 2, 36 + (398 - im.height) // 2))
                draw.text((i * 400 + 12, 6), caption, fill="#183748", font_size=21)
            slide.save(stage / "maps.jpg", quality=95)
            canvas = Image.new("RGB", (1160, 890), "white")
            draw = ImageDraw.Draw(canvas)
            brightness = ratio[["interior_r", "interior_g", "interior_b"]].mean(axis=1).dropna()
            side = round(310 / scales[0])
            if len(brightness):
                points = []
                for q in (0.9, 0.5, 0.1):
                    row = ratio.loc[(brightness - brightness.quantile(q)).abs().idxmin()]
                    points.append((row.centroid_x_level0_px / rx, row.centroid_y_level0_px / ry))
            else:
                gray = rgb[::6, ::6, :].mean(axis=2)
                yy, xx = np.where(gray < 210)
                points = [(6 * xx[i], 6 * yy[i]) for i in np.linspace(0, len(xx) - 1, 3, dtype=int)]
            for j, ((cx, cy), caption) in enumerate(zip(points, ("Pale", "Intermediate", "Dark"))):
                x = int(np.clip(cx - side // 2, 0, max(0, rgb.shape[1] - side)))
                y = int(np.clip(cy - side // 2, 0, max(0, rgb.shape[0] - side)))
                region = np.s_[y : y + side, x : x + side]
                tile = rgb[region]
                auto = outlined(tile, mask[region], excluded[region])
                colored = [
                    color_map(tile, mask[region], df, df.fiber_type, FAST, False) if len(df) else tile
                    for df in (primary, ratio)
                ]
                for col, image in enumerate([tile, auto, *colored]):
                    canvas.paste(Image.fromarray(image).resize((288, 284)), (col * 290, 31 + j * 286))
                label = caption if len(brightness) else "Tissue only"
                draw.rectangle((0, 31 + j * 286, 126, 56 + j * 286), fill="#173443")
                draw.text((5, 32 + j * 286), label, fill="white", font_size=17)
            for col, caption in enumerate(("Registered stain", "SAM and exclusions", "B minus R", "Log ratio")):
                draw.text((col * 290 + 5, 4), caption, fill="#183748", font_size=19)
            canvas.save(stage / "fields.jpg", quality=97, subsampling=0)
            write_json(
                stage / "manifest.json",
                {
                    "section": ident,
                    "tissue": names[ident],
                    "centers_level2_px": np.asarray(points).tolist(),
                    "sha256": {k: digest(stage / k) for k in ("fields.jpg", "maps.jpg")},
                },
            )
            print("Stain overlays", ident, flush=True)


def inspect_c5():
    """Follow up the extreme type 1 contrast, separately from blinded validation."""
    activate(load_config(RUN / "config.yaml"))
    a, b, records = paired()
    from atpase.tissues import tissue_names

    names = tissue_names(records)
    selected = a.loc[a.specimen.eq("C5") & a.fiber_type.eq("type_1")].copy()
    selected["log_call"] = b.loc[selected.index, "fiber_type"]
    selected["tissue"] = selected.image_id.map(names)
    selected["below_100"] = selected.area_um2.lt(100)
    stats = selected.groupby(["tissue", "below_100"]).agg(
        n=("label", "size"),
        median_area=("area_um2", "median"),
        median_feret=("min_feret_um", "median"),
        ratio_type1=("log_call", lambda c: c.eq("type_1").sum()),
    )
    stats.to_csv(ROOT / "c5_sizes.csv")
    print(stats)
    samples = selected[selected.tissue.eq("Tissue-2") & selected.below_100].sample(n=24, random_state=116)
    samples.to_csv(ROOT / "c5_examples.csv", index=False)
    (ident,) = samples.image_id.unique()
    (path,) = [p for stain, p in sections() if stain == "Fast Myo" and image_id(p) == ident]
    rgb, scales, (rx, ry) = read_level(path, settings("typing")["level"])
    mask = read_mask(folder(study_path("cellpose_analysis"), "Fast Myo", path) / "fibers.ome.tif")[::ry, ::rx]
    canvas = Image.new("RGB", (6 * 192, 4 * 211), "white")
    draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(samples.itertuples()):
        w = round(140 / scales[0])
        x = int(np.clip(r.centroid_x_level0_px / rx - w // 2, 0, rgb.shape[1] - w))
        y = int(np.clip(r.centroid_y_level0_px / ry - w // 2, 0, rgb.shape[0] - w))
        sample = np.s_[y : y + w, x : x + w]
        view = rgb[sample].copy()
        view[boundaries(mask[sample] == r.label) > 0] = (0, 245, 223)
        left, top = (i % 6) * 192, (i // 6) * 211
        canvas.paste(Image.fromarray(view).resize((190, 190)), (left, top + 19))
        draw.text((left + 3, top), f"Label {r.label}   {r.area_um2:.1f} um2", font_size=14, fill="#183748")
    canvas.save(ROOT / "c5_examples.png")
