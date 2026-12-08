"""Verify the historical C1 scores, compare paired sections and publish the research report."""

import fcntl
import hashlib
import json
import os
import time
from html import escape
from urllib.parse import quote

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageDraw

from atpase.analysis import image_id
from atpase.config import config, pilot_id, settings, study_path
from atpase.native import populate
from atpase.native_geometry import overlay
from atpase.sam_comparison import COLUMNS
from experiments.cellpose_fields import digest, raw_window, sections, write_json
from experiments.cellpose_sam import slug, spec
from experiments.cellpose_scoring import blinded_fields, evaluate_field, fast_fields, field_box, rates
from experiments.native_review import score_outlines
from experiments.pilot_review import score_reference
from experiments.search_native_fast_myo import COUNTS

METHODS = ["watershed", "cellpose"]
KEYS = ["stain", "specimen", "image_id", "role", "field", "mark"]
TRACE_COLUMNS = KEYS + [
    "method",
    "label",
    "iou",
    "reference_area_um2",
    "reference_feret_um",
    "area_error_um2",
    "feret_error_um",
    "abs_area_error_um2",
    "abs_feret_error_um",
    "paired",
]


def replay_scores():
    pilot = study_path("cellpose_pilot")
    search = study_path("search")
    old = json.loads((search / "selection.json").read_text())
    source = "Frozen finalist" if old["finalist_promoted"] else "Current native"
    published = study_path("native") / "images" / pilot_id()
    mask = tifffile.imread(published / "fibers.ome.tif")
    table = pd.read_csv(published / "measurements.csv")
    dest = pilot / "replayed_scores"
    info = json.loads((published / "section.json").read_text())
    result = {}
    for role, refdir, factor in [
        ("development", study_path("pilot") / "review", info["reference_downsample_xy"][0]),
        ("validation", search / "reserved", 1),
    ]:
        work = dest / role
        work.mkdir(parents=True, exist_ok=True)
        reference = json.loads((refdir / "reference.json").read_text())
        totals, _ = score_reference(
            reference, {"published": (mask[::factor, ::factor], table)}, factor, work
        )
        measured = totals[COUNTS].sum().astype(int).to_dict()
        if measured != old[role][source]:
            raise ValueError(f"Published watershed {role} scores differ: {measured}")
        result[role] = measured
    outlines = json.loads((search / "reserved/outlines.json").read_text())
    overlaps = score_outlines(mask, outlines)
    if len(overlaps) != len(outlines) or not np.isclose(
        overlaps.iou.median(), old["median_iou"][source], atol=1e-12, rtol=0
    ):
        raise ValueError("Published watershed outline score differs")
    overlaps.to_csv(dest / "reserved_outlines.csv", index=False)
    result.update(median_reserved_iou=float(overlaps.iou.median()), reserved_outlines=len(overlaps))
    write_json(dest / "replay.json", result)
    return result


def agreement(masks, tables, scales):
    a, b = masks
    stride = int(b.max()) + 1
    chunks = []
    for y in range(0, len(a), 256):
        aa, bb = a[y : y + 256], b[y : y + 256]
        both = (aa > 0) & (bb > 0)
        if both.any():
            chunks.append(np.unique(aa[both].astype(np.int64) * stride + bb[both], return_counts=True))
    if chunks:
        keys, inv = np.unique(np.concatenate([k for k, _ in chunks]), return_inverse=True)
        n = np.bincount(inv, weights=np.concatenate([c for _, c in chunks]))
    else:
        keys, n = np.array([], np.int64), np.array([], float)
    ids = np.divmod(keys, stride)
    sizes = [t.set_index("label").area_um2 / np.prod(scales) for t in tables]
    unions = sizes[0].reindex(ids[0]).to_numpy() + sizes[1].reindex(ids[1]).to_numpy() - n
    # IoU strictly greater than 0.5 implies unique membership on both sides.
    matched = int(np.sum(n / unions > 0.5))
    union = sum(t.sum() for t in sizes) - n.sum()
    return {
        "watershed_masks": len(tables[0]),
        "cellpose_masks": len(tables[1]),
        "pairs_iou_above_half": matched,
        "foreground_iou": float(n.sum() / union) if union else None,
    }


def panel(path, rgb, local_masks, f):
    side = f["side"]
    display = 390
    xy = lambda p: tuple(np.rint(np.array(p) * display / side).astype(int))
    sheet = Image.new("RGB", (display * 3, display + 24), "white")
    raw = Image.fromarray(rgb).resize((display, display), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(raw)
    for p in f["polygons"]:
        points = [xy(v) for v in np.array(p["xy_native"]) - f["origin"]]
        draw.line(points + points[:1], fill="#ffe255", width=2)
    for kind, pt, *_ in f["marks"]:
        x, y = xy(pt)
        draw.ellipse(
            (x - 2, y - 2, x + 2, y + 2),
            fill="white" if kind == "ineligible" else "#ffb300",
            outline="black",
        )
    for pt in f["uncertain"]:
        x, y = xy(pt)
        draw.line([(x - 2, y - 2), (x + 2, y + 2)], fill="white", width=2)
    imgs = [raw] + [
        Image.fromarray(overlay(rgb, m, width=max(1, round(side / display)))).resize(
            (display, display), Image.Resampling.LANCZOS
        )
        for m in local_masks
    ]
    for i, (name, im) in enumerate(
        zip(["Raw stain and blinded reference", "Watershed", "Cellpose-SAM"], imgs)
    ):
        dr = ImageDraw.Draw(im)
        l, t, r, b = f["scoring_box"]
        dr.rectangle([xy([l, t]), xy([r, b])], outline="#aaaeb1")
        sheet.paste(im, (display * i, 24))
        ImageDraw.Draw(sheet).text((display * i + 8, 5), name, fill="black")
    sheet.save(path, quality=92)


def compare_section(source, folder, fields, stamp):
    signature = dict(reference=stamp, **{m: digest(folder / m / "section.json") for m in METHODS})
    target = folder / "comparison"
    with populate(target) as dest:
        if dest is None:
            if json.loads((target / "signature.json").read_text()) != signature:
                raise ValueError(f"Incompatible comparison checkpoint: {target}")
            return
        shape, scales = spec(source)
        tables = [pd.read_csv(folder / m / "measurements.csv") for m in METHODS]
        masks = [
            tifffile.imread(folder / m / "fibers.ome.tif", maxworkers=settings("runtime")["mask_workers"])
            for m in METHODS
        ]
        if any(m.shape != shape for m in masks):
            raise ValueError(f"Mask size differs for {source}")
        write_json(dest / "agreement.json", agreement(masks, tables, scales))
        totals, outlines, marks = [], [], []
        for f in fields:
            x, y, w, h = field_box(f, shape, scales)
            for m, mask, t in zip(METHODS, masks, tables):
                local = t[COLUMNS].copy()
                local.loc[:, COLUMNS[1:3]] -= np.array([x, y])
                row, traces, detail = evaluate_field(
                    f, mask[y : y + h, x : x + w], local, scales, [x, y], m
                )
                totals.append(row)
                outlines.extend(traces)
                marks.extend(detail)
            x, y = f["origin"]
            s = f["side"]
            panel(
                dest / (f["field"] + ".jpg"),
                raw_window(source, [x, y, s, s]),
                [m[y : y + s, x : x + s] for m in masks],
                f,
            )
        pd.DataFrame(totals).to_csv(dest / "fields.csv", index=False)
        pd.DataFrame(outlines, columns=TRACE_COLUMNS).to_csv(dest / "outlines.csv", index=False)
        pd.DataFrame(
            marks, columns=KEYS + ["method", "x", "y", "reference_type", "labels", "detection"]
        ).to_csv(dest / "landmarks.csv", index=False)
        write_json(dest / "signature.json", signature)


def grouping(df):
    return np.select(
        [df.role.eq("development"), df.role.eq("reserved"), df.specimen.eq("C1")],
        ["C1 development", "C1 reserved", "C1 audit"],
        default="Six other people",
    )


def summaries(fields, outlines, group):
    rows = []
    for key, g in fields.groupby(group, sort=False):
        row = dict(zip(group, key))
        o = outlines
        for k, v in row.items():
            o = o[o[k] == v]
        row.update(
            **g[COUNTS + ["fp", "fn"]].sum().to_dict(),
            **rates(g),
            fields=len(g),
            traces=len(o),
            unique_pairs=int(o.paired.sum()),
            median_iou=o.iou.median(),
            signed_area=o.area_error_um2.median(),
            abs_area=o.abs_area_error_um2.median(),
            signed_feret=o.feret_error_um.median(),
            abs_feret=o.abs_feret_error_um.median(),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def common_summary(outlines, grouping="population"):
    pair = outlines[outlines.paired.eq(1)].copy()
    pair = pair[pair.groupby(KEYS).method.transform("nunique").eq(2)]
    return (
        pair.groupby(["stain", grouping, "method"])
        .agg(
            common_traces=("mark", "size"),
            median_abs_area_um2=("abs_area_error_um2", "median"),
            median_abs_feret_um=("abs_feret_error_um", "median"),
            median_signed_area_um2=("area_error_um2", "median"),
            median_signed_feret_um=("feret_error_um", "median"),
        )
        .reset_index()
    )


def small_summary(outlines, landmarks, grouping="population"):
    small = outlines[outlines.reference_area_um2 < settings("cellpose_sam")["small_area_um2"]]
    small = small.merge(
        landmarks[KEYS + ["method", "detection"]], on=KEYS + ["method"], how="left", validate="one_to_one"
    )
    result = (
        small.groupby(["stain", grouping, "method"])
        .agg(
            traces=("mark", "size"),
            centers_in_box=("detection", "count"),
            singles=("detection", lambda s: int(s.eq("single").sum())),
            median_iou=("iou", "median"),
            unique_pairs=("paired", "sum"),
            median_abs_area_um2=("abs_area_error_um2", "median"),
            median_abs_feret_um=("abs_feret_error_um", "median"),
        )
        .reset_index()
    )
    result["single_fraction"] = result.singles / result.centers_in_box.replace(0, np.nan)
    return result


def table(frame, cols=None):
    selected = (frame[cols] if cols else frame).copy()
    if "method" in selected:
        selected["method"] = selected.method.replace({"cellpose": "Cellpose-SAM", "watershed": "Watershed"})
    labels = {
        "reference_fibers": "Eligible fibers",
        "single": "One-to-one",
        "fp": "FP",
        "fn": "FN",
        "f1": "F1",
        "median_iou": "Median IoU",
        "signed_area": "Area error (µm²)",
        "abs_area": "Absolute area error (µm²)",
        "signed_feret": "Feret error (µm)",
        "abs_feret": "Absolute Feret error (µm)",
    }
    selected.columns = [
        labels.get(c, c.replace("_", " ").replace("um2", "(µm²)").replace(" um", " (µm)").capitalize())
        for c in selected.columns
    ]
    return selected.to_html(index=False, na_rep="—", border=0, float_format=lambda x: f"{x:.3f}")


def link(path, root, text):
    return f'<a href="{quote(os.path.relpath(path, root))}">{escape(text)}</a>'


def paired_plot(root, people, matched):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(12, 6.6), layout="constrained")
    axes = fig.subplots(2, 3)
    colors = {"watershed": "#8c4634", "cellpose": "#126e79"}
    order = list(config().values["specimens"])
    for row, stain in enumerate(["Fast Myo", "H&E"]):
        for col, (metric, title) in enumerate(
            [
                ("f1", "Detection F1"),
                ("median_abs_area_um2", "Absolute area error (µm²)"),
                ("median_abs_feret_um", "Absolute min. Feret error (µm)"),
            ]
        ):
            ax = axes[row, col]
            frame = people if col == 0 else matched
            data = frame[frame.stain == stain].pivot(index="specimen", columns="method", values=metric)
            data = data.reindex(index=order, columns=METHODS)
            for y, (_, vals) in enumerate(data.iterrows()):
                if vals.notna().all():
                    ax.plot(vals.values, [y, y], color="#9dabb1", lw=1.5, zorder=1)
                for m, marker in zip(METHODS, ["o", "D"]):
                    if pd.notna(vals[m]):
                        ax.scatter(vals[m], y, s=29, color=colors[m], marker=marker, zorder=2)
            ax.set_yticks(range(len(order)), labels=order if col == 0 else [])
            ax.set_ylim(len(order) - 0.5, -0.5)
            ax.grid(axis="x", alpha=0.18)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_xlabel(title)
            if col == 0:
                ax.set_xlim(-0.025, 1.025)
                ax.set_ylabel(stain)
            else:
                ax.set_xlim(left=0)
    handles = [
        Line2D([], [], marker=k, color=colors[m], ls="", label=name)
        for m, k, name in [("watershed", "o", "Watershed"), ("cellpose", "D", "Cellpose-SAM")]
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(root / "paired_specimens.png", dpi=160)


def conclusion(stain, summary, common, people):
    rows = summary[(summary.stain == stain) & (summary.population == "Six other people")].set_index(
        "method"
    )
    if len(rows) != 2:
        return "Independent paired audit results are unavailable."
    cp, ws = (rows.loc[m] for m in ("cellpose", "watershed"))
    pairs = (
        people[people.stain.eq(stain) & people.specimen.ne("C1")]
        .pivot(index="specimen", columns="method", values="f1")
        .dropna()
    )
    delta = pairs.cellpose - pairs.watershed
    word = "higher" if cp.f1 > ws.f1 else "lower" if cp.f1 < ws.f1 else "equal"
    out = (
        f"Across the audited fields outside C1, Cellpose-SAM had {word} detection F1 "
        f"({cp.f1:.3f} versus {ws.f1:.3f} for watershed, {int(ws.reference_fibers)} eligible centers). "
        f"Cellpose-SAM detected {int(cp.single)} fibers one-to-one and produced {int(cp.extra)} extra masks. "
        f"Watershed detected {int(ws.single)} one-to-one and produced {int(ws.extra)} extra masks. "
        f"Cellpose-SAM had higher F1 for {(delta > 0).sum()} of {len(pairs)} people. "
    )
    if (delta < 0).any():
        out += f"Watershed had higher F1 for {', '.join(delta.index[delta < 0])}. "
    if (delta == 0).any():
        out += f"The methods tied for {', '.join(delta.index[delta == 0])}. "
    out += f"Median traced-outline IoU was {cp.median_iou:.3f} for Cellpose-SAM and {ws.median_iou:.3f} for watershed. "
    matched = common[(common.stain == stain) & (common.population == "Six other people")].set_index(
        "method"
    )
    if len(matched) == 2:
        a, b = matched.loc["cellpose"], matched.loc["watershed"]
        comp = lambda x, y: "smaller" if x < y else "larger" if x > y else "equal"
        out += (
            f"On the same {int(a.common_traces)} uniquely matched traces, Cellpose-SAM had "
            f"{comp(a.median_abs_area_um2, b.median_abs_area_um2)} median absolute area error "
            f"({a.median_abs_area_um2:.1f} versus {b.median_abs_area_um2:.1f} µm²) and "
            f"{comp(a.median_abs_feret_um, b.median_abs_feret_um)} median absolute minimum Feret error "
            f"({a.median_abs_feret_um:.2f} versus {b.median_abs_feret_um:.2f} µm)."
        )
    else:
        out += "No common unique matches were available for the paired measurement comparison."
    return out


def publish(failure=None):
    root = study_path("cellpose")
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write_report(root, failure)


def write_report(root, failure):
    pilot = study_path("cellpose_pilot")
    outputs = root / "images"
    sources = {(s, image_id(p)): p for s, p in sections()}
    expected = set(sources)
    if (pilot / "fields.json").exists():
        expected.update(
            (f["stain"], f["image_id"]) for f in json.loads((pilot / "fields.json").read_text())
        )
    available, missing, manifest = [], [], []
    listing = []
    for stain, ident in sorted(expected):
        folder = outputs / slug(stain) / ident
        prefix = f"{escape(stain)} · {escape(ident)}"
        links = []
        for m in METHODS:
            dest = folder / m
            done = dest / "section.json"
            if not done.is_file() or (stain, ident) not in sources:
                missing.append({"stain": stain, "image_id": ident, "method": m})
                continue
            meta = json.loads(done.read_text())
            if any(digest(dest / k) != v for k, v in meta["sha256"].items()):
                raise ValueError(f"Published output checksum differs: {dest}")
            manifest.append(
                dict(
                    stain=stain,
                    specimen=ident.split()[0],
                    image_id=ident,
                    method=m,
                    **{k: meta[k] for k in ("n_fibers", "seconds", "verified")},
                    mask_sha256=meta["sha256"]["fibers.ome.tif"],
                    mask=os.path.relpath(dest / "fibers.ome.tif", root),
                    measurements=os.path.relpath(dest / "measurements.csv", root),
                )
            )
            links.append(
                m
                + " "
                + link(dest / "fibers.ome.tif", root, "mask")
                + " · "
                + link(dest / "measurements.csv", root, "measurements")
            )
        if len(links) == 2:
            available.append((ident, stain, folder))
        listing.append(f"<li>{prefix} — {' | '.join(links) or 'pending'}</li>")
    pd.DataFrame(manifest).to_csv(root / "sections.csv", index=False)
    pd.DataFrame(missing, columns=["stain", "image_id", "method"]).to_csv(root / "missing.csv", index=False)
    content = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Cellpose-SAM and watershed | ASCC3 muscle sections</title>',
        "<style>body{font:16px/1.5 system-ui,sans-serif;color:#19303b;background:#fcfcfa;max-width:1180px;margin:2.5rem auto;padding:0 20px}h1,h2{color:#113c4f}h2{margin-top:2rem}table{border-collapse:collapse;font-size:.84rem;margin:1rem 0;display:block;overflow-x:auto}td,th{padding:.32rem .55rem;border-bottom:1px solid #d5dee0;text-align:right}th{background:#e8f0f0}td:first-child,th:first-child{text-align:left}img{max-width:100%;height:auto}a{color:#075974}li{margin:.3rem 0}details{margin:.8rem 0}</style>",
        "<h1>Cellpose-SAM and watershed on ASCC3 muscle sections</h1>",
        (
            f"<p>{len(available)} of {len(expected)} within-section comparisons have two verified masks. "
            f"{len(manifest)} mask and measurement pairs passed native shape, pixel calibration, label, centroid, "
            "area and minimum Feret verification.</p>"
        ),
    ]
    if missing:
        content.append(
            "<h2>Incomplete coverage</h2>"
            + table(pd.DataFrame(missing))
            + "<p>Results below apply to completed within-section pairs.</p>"
        )
    if failure:
        content.append("<p>" + escape(str(failure)) + "</p>")
    if available and (pilot / "annotation_lock.json").is_file():
        # Complete the historical check before interpreting either method.
        replay = replay_scores()
        reviewed = blinded_fields() + fast_fields("development") + fast_fields("reserved")
        stamp = hashlib.sha256(json.dumps(reviewed, sort_keys=True).encode()).hexdigest()
        fields, polys, landmarks, scores = [], [], [], []
        galleries = []
        for ident, stain, folder in available:
            ref = [f for f in reviewed if (f["stain"], f["image_id"]) == (stain, ident)]
            compare_section(sources[stain, ident], folder, ref, stamp)
            comp = folder / "comparison"
            fields.append(pd.read_csv(comp / "fields.csv"))
            polys.append(pd.read_csv(comp / "outlines.csv"))
            landmarks.append(pd.read_csv(comp / "landmarks.csv"))
            scores.append(
                dict(stain=stain, image_id=ident, **json.loads((comp / "agreement.json").read_text()))
            )
            galleries.append(
                "<li>"
                + escape(stain + " · " + ident)
                + " — "
                + " · ".join(link(comp / (f["field"] + ".jpg"), root, f["field"]) for f in ref)
                + "</li>"
            )
        all_fields, all_polys, all_marks = [
            pd.concat(v, ignore_index=True) for v in (fields, polys, landmarks)
        ]
        # The historical scorer indexes marks after omitting uncertain profiles.
        # Retain both its index and the corresponding ID in the frozen annotation.
        refs = {
            f["field"]: [p for p in f["profiles"] if p["decision"] != "uncertain"]
            for f in reviewed
            if "profiles" in f
        }
        for df in (all_polys, all_marks):
            df["reference_mark"] = [
                refs[r.field][r.mark - 1]["mark"] if r.field in refs else r.mark for r in df.itertuples()
            ]
        for df, name in [
            (all_fields, "field_scores"),
            (all_polys, "traced_outlines"),
            (all_marks, "landmarks"),
        ]:
            df["population"] = grouping(df)
            df.to_csv(root / (name + ".csv"), index=False)
        sums = summaries(all_fields, all_polys, ["stain", "population", "method"])
        people = summaries(
            all_fields[all_fields.role == "audit"],
            all_polys[all_polys.role == "audit"],
            ["stain", "specimen", "method"],
        )
        common = common_summary(all_polys)
        common_people = common_summary(all_polys[all_polys.role == "audit"], "specimen")
        small = small_summary(all_polys, all_marks)
        small_people = small_summary(all_polys[all_polys.role == "audit"], all_marks, "specimen")
        agreement_table = pd.DataFrame(scores)
        for df, name in [
            (sums, "populations"),
            (people, "paired_specimens"),
            (common, "common_traces"),
            (small, "small_fibers"),
            (small_people, "small_fibers_by_specimen"),
            (common_people, "common_traces_by_specimen"),
            (agreement_table, "mask_agreement"),
        ]:
            df.to_csv(root / (name + ".csv"), index=False)
        for stain in ["Fast Myo", "H&E"]:
            content.append(
                f"<h2>{escape(stain)}</h2><p>{escape(conclusion(stain, sums, common, people))}</p>"
            )
        content.append(
            "<h2>Detection against raw-stain references</h2><p>Each center in the inner box contributes one reference. "
            "A single requires one unshared label covering all available interior marks. A split touches multiple labels. "
            "A merge shares a label with another marked profile, including guard profiles. A profile can count as both "
            "split and merged. A partial detection covers some interior marks with one unshared label. Extra masks have their centroid "
            "in the scoring box and lack an eligible owner. A label on a profile of uncertain eligibility alone is ignored. "
            "Strict false positives count distinct extra labels and labels implicated in failed one-to-one matches. "
            "False negatives count all reference profiles without a single. Single-center marks have limited sensitivity "
            "to splits. The multi-point historical marks and additional interior probes on new traces can identify them.</p>"
        )
        metrics = [
            "reference_fibers",
            "single",
            "missed",
            "partial",
            "extra",
            "split",
            "merged_profiles",
            "merged_objects",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
        ]
        content.append(table(sums, ["stain", "population", "method", *metrics]))
        content.append(
            "<h2>Measurement accuracy</h2><p>Areas use complete pixel footprints in µm². Minimum Feret is "
            "the smallest support-line width of the calibrated convex hull in µm. IoU uses the best individual mask "
            "for every traced profile, with zero for no overlap. Signed errors equal prediction minus trace. "
            "Errors require a center hit and unique trace-to-label association. The common-trace table uses identical fibers "
            "for both methods. Values below are medians. Profiles missed by a method still contribute to detection and IoU.</p>"
        )
        morph = [
            "traces",
            "unique_pairs",
            "median_iou",
            "signed_area",
            "abs_area",
            "signed_feret",
            "abs_feret",
        ]
        content.append(table(sums, ["stain", "population", "method", *morph]))
        content.append("<h3>Common traces</h3>" + table(common))
        paired_plot(root, people, common_people)
        content.append(
            '<h3>Paired audit results by person</h3><img src="paired_specimens.png" '
            'alt="Within-person comparison of detection F1 and absolute errors on common traces">'
            "<p>Each row is one person. The error plots compare median absolute errors on the same unique trace pairs. "
            "Missing points indicate an undefined score or no common trace. The table includes all uniquely "
            "matched outlines for each method.</p>"
            + table(
                people,
                [
                    "stain",
                    "specimen",
                    "method",
                    "fields",
                    "reference_fibers",
                    "single",
                    "precision",
                    "recall",
                    "f1",
                    *morph,
                ],
            )
        )
        content.append(
            f"<h3>Small fibers</h3><p>Raw reference area below {settings('cellpose_sam')['small_area_um2']} µm². "
            "Only traced fibers have an independent area. A center outside the historical scoring box contributes to "
            "overlap and eligible measurement pairs. It does not enter the single-detection denominator.</p>"
            + table(small)
            + "<details><summary>Small traced fibers by person in the additional audit fields</summary>"
            + table(small_people)
            + "</details>"
        )
        content.append(
            "<h2>Failure examples</h2><p>For each stain and method, the image shows an independent audit field "
            "with the most strict errors. Ties follow section and field order. Gold outlines and dots mark traced "
            "profiles and eligible centers. White dots mark ineligible profiles, and crosses mark uncertain profiles. "
            "The rectangle bounds the center-scoring region. Teal shows the final method outlines.</p>"
        )
        independent = all_fields[(all_fields.role == "audit") & (all_fields.specimen != "C1")].copy()
        independent["errors"] = independent.fp + independent.fn
        selected = independent.sort_values(
            ["errors", "image_id", "field"], ascending=[False, True, True]
        ).drop_duplicates(["stain", "method"])
        for (stain, ident, field), group in selected.groupby(["stain", "image_id", "field"]):
            p = outputs / slug(stain) / ident / "comparison" / (field + ".jpg")
            content.append(f"<h3>{escape(stain)} · {escape(group.specimen.iloc[0])} · {escape(field)}</h3>")
            for r in group.itertuples():
                method = "Cellpose-SAM" if r.method == "cellpose" else "Watershed"
                content.append(
                    f"<p>{method} identified {r.single} of {r.reference_fibers} fibers one-to-one, "
                    f"with {r.missed} missed, {r.partial} partial, {r.extra} extra masks, "
                    f"{r.split} split profiles and {r.merged_objects} merged objects.</p>"
                )
            content.append(
                f'<img loading="lazy" alt="Raw and paired segmentation overlays" src="{quote(os.path.relpath(p, root))}">'
            )
        content.append(
            "<details><summary>All raw and paired overlay fields</summary><ul>"
            + "".join(galleries)
            + "</ul></details>"
        )
        content.append(
            "<h2>Whole-section mask agreement</h2><p>Foreground IoU and the number of unique pairs above 0.5 IoU "
            "describe agreement across the whole section. Accuracy is assessed in the reference fields above.</p>"
            + table(agreement_table)
        )
        content.append(
            "<h2>Historical Fast Myo replay</h2><p>The comparator contains the previously published native masks "
            "and prior visual adjudications. The original C1 scorer reproduced "
            f"{replay['development']['single']}/{replay['development']['reference_fibers']} development singles and "
            f"{replay['validation']['single']}/{replay['validation']['reference_fibers']} reserved singles, all original error counts, "
            f"and median IoU {replay['median_reserved_iou']:.4f} on {replay['reserved_outlines']} reserved outlines.</p>"
        )
    content.append(
        "<h2>Design and interpretation</h2><p>All comparisons use the same stained crop. C1 supplied development "
        "data for threshold selection. C1 reserved fields and its two additional fields per section are reported "
        "separately from audits in the other six people. Raw fields were sampled using stain coverage and texture, "
        "independently of segmentation. Two additional fields per crop were specified. The two C1 H&amp;E crops each "
        "contributed eight further fields. Fields at specimen edges can contain zero eligible fibers.</p>"
        "<p>The new references are blinded AI-reviewed research annotations. The reviewer marked centers, uncertainty "
        "and eligibility on raw RGB, then traced polygons on a seeded sample of up to four complete eligible fibers per "
        "field. A native-coordinate file and checksums preserve these marks. Sparse field sampling, ambiguous borders, "
        "polygon approximation and the absence of an independent expert reader limit the accuracy estimates. "
        "Small-fiber comparisons describe only the traced sample. People are the biological replicates.</p>"
        "<p>The detection target is an intact transverse muscle profile. Longitudinal muscle, exposed outer profiles, "
        "vessels and non-muscle tissue are ineligible. Newly segmented profiles must have an area of at least "
        f"{settings('measurement')['min_area_um2']:g} µm², an aspect ratio of at most "
        f"{settings('measurement')['max_aspect']:g} and solidity of at least {settings('measurement')['min_solidity']:g}. "
        "The same tissue-edge rule applies to both new methods. The published Fast Myo comparator retains its "
        "historical recovery and visual decisions. "
        "Fast Myo is recorded as labeled. No ATPase types or cross-stain fiber matches enter this comparison.</p>"
    )
    settings_record = {
        "configuration": config().values["cellpose_sam"],
        "raw_field_selection": settings("cellpose_review"),
        "measurement": settings("measurement"),
        "segmentation": settings("segmentation"),
        "runtime": settings("runtime"),
        "halo_um": settings("segmentation")["halo_um"],
        "frozen": {},
        "benchmark": {},
    }
    trial_tables = []
    for stain, m in (("Fast Myo", "cellpose"), ("H&E", "cellpose"), ("H&E", "watershed")):
        folder = pilot / "search" / slug(stain) / m
        if (folder / "frozen.json").is_file():
            saved = json.loads((folder / "frozen.json").read_text())
            settings_record["frozen"][stain + " " + m] = saved
            t = pd.read_csv(folder / "trials.csv").assign(stain=stain, method=m)
            trial_tables.append(t)
            content.append(
                f"<p>{escape(stain)} {m} used "
                + escape(", ".join(f"{k} = {v:g}" for k, v in saved["parameters"].items()))
                + f" after {saved['development_trials']} development trials.</p>"
            )
    if trial_tables:
        pd.concat(trial_tables, ignore_index=True).to_csv(root / "trials.csv", index=False)
        content.append(
            "<p>Cellpose-SAM used RGB on CUDA. The adapted H&amp;E watershed uses bright septa and a smoothed "
            "red–green eosin gradient for barriers, distance-peak markers and native marker-controlled flooding. "
            f"Tiles have a {settings('cellpose_sam')['core_um']:g} µm core and "
            f"{settings('segmentation')['halo_um']:g} µm of surrounding tissue on each available side. "
            "Mutual-best overlap reconciles label identities across "
            "seams. Development F1 ranked settings, with median outline IoU and then median absolute area error "
            "breaking ties. " + link(root / "trials.csv", root, "Development trials") + "</p>"
        )
        models = [
            v["signature"]["model"] for k, v in settings_record["frozen"].items() if k.endswith(" cellpose")
        ]
        if models:
            record = models[0]
            content.append(
                f"<p>Cellpose {escape(record['cellpose'])} · {escape(record['model'])} · "
                f"{escape(record['gpu'])}. SHA-256 <code>{escape(record['sha256'])}</code>. "
                '<a href="https://cellpose.readthedocs.io/en/latest/settings.html">Inference settings</a> · '
                '<a href="https://cellpose.readthedocs.io/en/latest/models.html">Model documentation</a></p>'
            )
    if (pilot / "budget.json").exists():
        budget = json.loads((pilot / "budget.json").read_text())
        settings_record["benchmark"] = budget
        start = json.loads((pilot / "start.json").read_text())["epoch"]
        completion = root / "completed.json"
        finished = (
            json.loads(completion.read_text())["finished_epoch"] if completion.exists() else time.time()
        )
        elapsed = (finished - start) / 3600
        content.append(
            f"<p>The C1 benchmarks reserved {budget['reserve_seconds'] / 3600:.2f} hours for cohort computation, "
            f"verification and publication. Elapsed study time was {elapsed:.2f} hours against a "
            f"{settings('cellpose_sam')['budget_hours']:g}-hour wall-clock budget. "
            "The Fast Myo watershed cohort timing measures reuse and verification of published masks.</p>"
            + table(pd.DataFrame(budget["c1_benchmarks"]))
        )
    fresh = pilot / "watershed_replay/baseline/benchmark.json"
    if fresh.exists():
        bench = json.loads(fresh.read_text())
        settings_record["published_watershed_replay"] = bench
        content.append(
            f"<p>Regenerating the original reviewed C1 watershed took {bench['seconds']:.1f} seconds. "
            "Both the fiber and exclusion masks matched the historical native baseline pixel for pixel.</p>"
        )
    write_json(root / "settings.json", settings_record)
    if (pilot / "annotations.json").is_file():
        content.append(
            "<p>"
            + link(pilot / "annotations.json", root, "Blinded native-coordinate references")
            + " · "
            + link(pilot / "annotation_lock.json", root, "Reference checksums")
            + "</p>"
        )
    content.append(
        "<h2>Section files</h2><p>"
        + link(root / "sections.csv", root, "Verified section manifest")
        + " · "
        + link(root / "settings.json", root, "Settings, package version and model SHA-256")
        + "</p><ul>"
        + "".join(listing)
        + "</ul>"
    )
    if manifest:
        fibers = [
            pd.read_csv(root / r["measurements"]).assign(
                stain=r["stain"], specimen=r["specimen"], method=r["method"]
            )
            for r in manifest
        ]
        pd.concat(fibers, ignore_index=True).to_csv(root / "fibers.csv", index=False)
    downloads = [p for p in sorted(root.glob("*.csv")) if p.name not in ("sections.csv", "trials.csv")]
    content.append(
        "<p>" + " · ".join(link(p, root, p.stem.replace("_", " ")) for p in downloads) + "</p></html>"
    )
    tmp = root / "report.tmp"
    tmp.write_text("\n".join(content))
    from native_myo_cohort import verify_links

    verify_links(tmp)
    tmp.replace(root / "report.html")
    if (
        expected
        and not missing
        and not failure
        and (pilot / "annotation_lock.json").exists()
        and not (root / "completed.json").exists()
    ):
        finished = time.time()
        start = json.loads((pilot / "start.json").read_text())["epoch"]
        write_json(
            root / "completed.json",
            {
                "sections": len(available),
                "verified_masks": len(manifest),
                "started_epoch": start,
                "finished_epoch": finished,
                "elapsed_hours": (finished - start) / 3600,
            },
        )
    print(f"{len(available)}/{len(expected)} paired sections: {root / 'report.html'}", flush=True)
