"""Type reviewed Fast Myo profiles from the staining of nearby fibers."""


import argparse
from base64 import b64encode
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import fcntl
from functools import partial
from html import escape
from io import BytesIO
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.special import expit
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
import tifffile

from atpase.config import parse_args, pool_config, settings, study_path
from atpase.measurement import FIBER_COLUMNS, tissue_envelope
from atpase.analysis import (
    METRICS, fast_myo_images, image_id, mask_digest, metric_stats, read_level, short_id,
)
from atpase.segmentation import ellipse
from atpase.figures import (ATLAS, COLORS, COUNT_PLOT, REASON_PLOT, SIZE_PLOT, TITLES,
                              TYPES, result_figures, section_overviews, type_codes, type_outlines)


CENTROIDS = ["centroid_x_level0_px", "centroid_y_level0_px"]
STATS = ("mean", "sd", "median", "q25", "q75")


@dataclass(frozen=True)
class LocalFit:
    n: int
    gain: float = np.nan
    separation: float = np.nan
    threshold: float = np.nan
    p_light: float = np.nan

    @property
    def supported(self):
        return self.gain >= settings("typing")["min_bic_gain"] and self.separation >= settings("typing")["min_separation_sd"]


def fit_neighborhood(values, target):
    """Fit on neighbors alone. A shared variance gives one monotone intensity boundary."""
    n = len(values)
    if n < settings("typing")["min_neighbors"] or np.ptp(values) == 0:
        return LocalFit(n)
    x = values.reshape(-1, 1)
    model = GaussianMixture(n_components=2, covariance_type="tied", random_state=settings("typing")["random_seed"]).fit(x)
    if not model.converged_:
        return LocalFit(n)
    # The single normal has two parameters. sklearn's BIC counts four for the mixture.
    single_var = np.var(values)
    single_bic = n * (1 + np.log(2 * np.pi * single_var)) + 2 * np.log(n)
    gain = single_bic - model.bic(x)
    dark, light = np.argsort(model.means_[:, 0])
    lo, hi = model.means_[[dark, light], 0]
    var = model.covariances_[0, 0]
    if hi <= lo:
        return LocalFit(n, gain, 0)
    threshold = (lo + hi) / 2 + var * np.log(model.weights_[dark] / model.weights_[light]) / (hi - lo)
    p_light = expit((target - threshold) * (hi - lo) / var)
    return LocalFit(n, gain, (hi - lo) / np.sqrt(var), threshold, p_light)


def resolve_fits(fits):
    supported = [(k, f) for k, f in fits.items() if f.supported]
    if not supported:
        sparse = max(f.n for f in fits.values()) < settings("typing")["min_neighbors"]
        return "unresolved", "sparse_neighbors" if sparse else "weak_separation", None
    sides = {np.sign(f.p_light - 0.5) for _, f in supported}
    if -1 in sides and 1 in sides:
        return "unresolved", "scale_disagreement", None
    for k, f in supported:
        if len(sides) == 1 and max(f.p_light, 1 - f.p_light) >= settings("typing")["min_probability"]:
            return ("type_1" if f.p_light > 0.5 else "type_2"), "", k
    best, _ = max(supported, key=lambda pair: abs(pair[1].p_light - 0.5))
    return "unresolved", "borderline_intensity", best


def classify(xy_um, intensity, fragments):
    cfg = settings("typing")
    scales = cfg["neighbors"]
    records = [{} for _ in intensity]
    fit_columns = [f"{name}_{k}" for k in scales for name in
                   ("n_neighbors", "bic_gain", "separation_sd", "threshold_green", "p_type_1")]
    columns = ["fiber_type", "unresolved_reason", "selected_scale", "local_threshold_green",
               "model_confidence", *fit_columns]
    valid = (fragments > 0) & np.isfinite(intensity)
    for i in np.flatnonzero(~valid):
        records[i] = {"fiber_type": "unresolved", "unresolved_reason":
                      "missing_intensity" if not np.isfinite(intensity[i]) else "no_fragment"}
    for fragment in np.unique(fragments[valid]):
        members = np.flatnonzero(valid & (fragments == fragment))
        tree = cKDTree(xy_um[members])
        _, neighbors = tree.query(tree.data, k=max(scales) + 1, distance_upper_bound=cfg["radius_um"])
        for i, (row, nearby) in enumerate(zip(members, neighbors)):
            others = nearby[(nearby < len(members)) & (nearby != i)]
            values = intensity[members[others]]
            fits = {}
            for k in scales:
                # Both scales see identical data on sparsely populated fragments.
                if fits and len(values) <= scales[0]:
                    fits[k] = fits[scales[0]]
                else:
                    fits[k] = fit_neighborhood(values[:k], intensity[row])
            call, reason, scale = resolve_fits(fits)
            record = {"fiber_type": call, "unresolved_reason": reason, "selected_scale": scale}
            if scale is not None:
                f = fits[scale]
                record.update(local_threshold_green=f.threshold, model_confidence=max(f.p_light, 1-f.p_light))
            for k, f in fits.items():
                record.update({f"n_neighbors_{k}": f.n, f"bic_gain_{k}": f.gain,
                               f"separation_sd_{k}": f.separation, f"threshold_green_{k}": f.threshold,
                               f"p_type_1_{k}": f.p_light})
            records[row] = record
    return pd.DataFrame.from_records(records, columns=columns)


def fragment_ids(mask, rgb, scales, labels, centers_px):
    """Assign each mask label to its stained tissue fragment before querying neighbors."""
    pixel_pitch = math.sqrt(np.prod(scales))
    step = max(1, round(settings("measurement")["envelope_sample_um"] / pixel_pitch))
    sampled = mask[::step, ::step]
    envelope = tissue_envelope((sampled > 0).astype(np.uint8), rgb[::step, ::step, 1],
                               step * pixel_pitch)
    _, fragments = cv2.connectedComponents(envelope)
    lookup = np.zeros(len(labels) + 1, dtype=np.int32)
    for start in range(0, len(sampled), 256):
        strip = sampled[start:start+256]
        inside = strip > 0
        lookup[strip[inside]] = fragments[start:start+256][inside]
    result = lookup[labels]
    # Very small fibers can fall between samples on the 2 µm grid.
    missing = result == 0
    x, y = (centers_px[missing] / step).astype(int).T
    result[missing] = fragments[y, x]
    return result


def color_calls(rgb, mask, table, scales, factors):
    """Measure signed blue minus red within an eroded interior of each profile."""
    chroma = rgb[:, :, 2].astype(np.int16) - rgb[:, :, 0]
    kernel = ellipse(max(1, round(settings("measurement")["interior_um"] / np.sqrt(np.prod(scales)))))
    scores = np.full(max(len(table), int(mask.max())) + 1, np.nan)
    for label, box in enumerate(ndi.find_objects(mask), 1):
        if box is None:
            continue
        region = (mask[box] == label).astype(np.uint8)
        core = cv2.erode(region, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        scores[label] = np.median(chroma[box][(core if core.any() else region) > 0])
    labels = table.label.to_numpy(dtype=int)
    centers = table[CENTROIDS].to_numpy(float) / factors
    fragments = fragment_ids(mask, rgb, scales, labels, centers)
    with threadpool_limits(limits=settings("runtime")["model_threads"]):
        calls = classify(centers * scales, scores[labels], fragments)
    calls = calls.rename(columns=lambda c: c.replace('threshold_green', 'threshold_blue_minus_red'))
    calls['interior_blue_minus_red_median'] = scores[labels]
    calls['typing_reason'] = calls.unresolved_reason.where(
        calls.fiber_type == 'unresolved', calls.fiber_type.map({
            'type_1': 'local light population', 'type_2': 'local dark population'}))
    calls['fragment'] = fragments
    return table.reset_index(drop=True).join(calls)


def verify_mask(mask, table, n_expected, scales):
    if len(table) != n_expected or not np.array_equal(np.sort(table.label), np.arange(1, len(table)+1)):
        raise ValueError("Reviewed profile count or label sequence differs from the measurements")
    if mask.dtype.kind not in "ui" or mask.max() > n_expected or mask.min() < 0:
        raise ValueError("Unexpected label value in the reviewed mask")
    counts = np.zeros(n_expected + 1, dtype=np.int64)
    for start in range(0, len(mask), 256):
        counts += np.bincount(mask[start:start+256].ravel(), minlength=len(counts))
    pixels = counts[table.label.to_numpy(dtype=int)]
    areas = table.area_um2.to_numpy(dtype=float)
    if np.any(pixels == 0) or not np.allclose(pixels * np.prod(scales), areas, rtol=1e-10, atol=1e-10):
        raise ValueError("Reviewed mask labels or calibrated areas differ from the measurements")


def summarize(table, section):
    rows = []
    for call in TYPES:
        group = table[table.fiber_type == call]
        row = {k: section[k] for k in ("image_id", "source_slide", "crop", "status", "review_notes")}
        row.update(stain="Fast Myo", fiber_type=call, n_accepted=len(table), n=len(group),
                   percent_of_accepted=100 * len(group) / len(table) if len(table) else np.nan)
        for metric in METRICS:
            stats = metric_stats(group[metric])
            row.update({f"{metric}_{stat}": stats[stat] for stat in STATS})
        rows.append(row)
    if sum(r["n"] for r in rows) != len(table):
        raise ValueError("Type counts do not account for every accepted profile")
    return rows


def review_panel(rgb, mask, table, codes, centers_px, windows, scale_x):
    windows = list(windows)
    side = windows[0][2]
    h, w = mask.shape
    unresolved = table.fiber_type.to_numpy() == "unresolved"
    # Add a populated field with a high unresolved fraction, using centroids
    # so a fiber crossing a window edge cannot be counted twice.
    grid = (centers_px // side).astype(int)
    fields, index = np.unique(grid, axis=0, return_inverse=True)
    totals = np.bincount(index)
    unknown = np.bincount(index, weights=unresolved)
    candidates = []
    for (col, row), total, count in zip(fields, totals, unknown):
        x, y = col * side, row * side
        if total >= settings("review")["unresolved_field_min_profiles"] and count and x+side <= w and y+side <= h:
            if all(abs(x-xx) >= side or abs(y-yy) >= side for xx, yy, _ in windows):
                candidates.append((count/total, count, x, y))
    extra = bool(candidates)
    if extra:
        _, _, x, y = max(candidates)
        windows.append((x, y, side))

    thumb = 320
    canvas = Image.new("RGB", (len(windows)*thumb, 2*thumb+45), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (x, y, side) in enumerate(windows):
        source = rgb[y:y+side, x:x+side]
        labels = mask[y:y+side, x:x+side]
        overlay = type_outlines(source, labels, codes)
        inside = ((centers_px[:, 0] >= x) & (centers_px[:, 0] < x+side) &
                  (centers_px[:, 1] >= y) & (centers_px[:, 1] < y+side))
        title = "High unresolved field" if extra and i == len(windows)-1 else f"Review field {i+1}"
        draw.text((i*thumb+6, 2), f"{title}   ({x}, {y})", fill="black")
        draw.text((i*thumb+6, 22), f"{sum(inside & unresolved)}/{sum(inside)} unresolved", fill="black")
        for j, view in enumerate((source, overlay)):
            patch = Image.fromarray(view).resize((thumb, thumb), Image.Resampling.BILINEAR)
            canvas.paste(patch, (i*thumb, 45+j*thumb))
        xx, yy = i*thumb+10, canvas.height-10
        draw.line((xx, yy, xx+round(50/scale_x*thumb/side), yy), fill="white", width=4)
        draw.text((xx, yy-17), "50 µm", fill="white", stroke_width=1, stroke_fill="black")
    buffer = BytesIO()
    canvas.save(buffer, format="JPEG", quality=94, subsampling=0)
    return b64encode(buffer.getvalue()).decode("ascii"), windows


def process_section(item, analysis, stage):
    section, path, saved = item
    ident = section["image_id"]
    dest = analysis / "images" / ident
    info = json.loads((dest / "section.json").read_text())
    if info["stain"] != "Fast Myo" or info["image_id"] != ident or mask_digest(dest, info) != section["mask_digest"]:
        raise ValueError(f"{ident}: section metadata or reviewed mask digest mismatch")
    # Parse the source geometry at full precision across supported pandas versions.
    table = pd.read_csv(dest / "measurements.csv", converters={k: float for k in (*CENTROIDS, *METRICS)})
    rgb, scales, factors = read_level(path, info["level"])
    mask = tifffile.imread(dest / "fibers.ome.tif", maxworkers=settings("runtime")["mask_workers"])
    if (mask.shape != rgb.shape[:2] or list(mask.shape) != info["shape_yx"]
            or not np.allclose(scales, info["pixel_size_xy_um"]) or factors != info["downsample_xy"]
            or not table.image_id.eq(ident).all()):
        raise ValueError(f"{ident}: source calibration, dimensions, or measurement identifiers differ")
    verify_mask(mask, table, section["n_fibers"], scales)
    centers_px = table[CENTROIDS].to_numpy(dtype=float) / factors
    if (not np.isfinite(centers_px).all() or np.any(centers_px < 0)
            or np.any(centers_px >= mask.shape[::-1])):
        raise ValueError(f"{ident}: invalid centroid coordinates")
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    if saved is None and info.get("typing_signal") == "blue_minus_red":
        table = color_calls(rgb, mask, table, scales, factors)
    elif saved is None:
        fragments = fragment_ids(mask, rgb, scales, table.label.to_numpy(dtype=int), centers_px)
        with threadpool_limits(limits=settings("runtime")["model_threads"]):
            calls = classify(centers_px * scales, table.interior_green_median.to_numpy(float), fragments)
        table = table.join(calls)
    else:
        saved = saved.set_index("label", drop=False).reindex(table.label).reset_index(drop=True)
        pd.testing.assert_frame_equal(table[FIBER_COLUMNS], saved[FIBER_COLUMNS], check_dtype=False, check_exact=True)
        table = saved
    rows = summarize(table, section)
    codes = type_codes(table)
    windows = info["review_windows_xy_size"]
    panel, displayed = review_panel(rgb, mask, table, codes, centers_px, windows, scales[0])
    rejected = tifffile.imread(dest / "exclusions.ome.tif", maxworkers=settings("runtime")["mask_workers"])
    if rejected.shape != mask.shape:
        raise ValueError(f"{ident}: exclusion mask dimensions differ from fiber mask")
    section_overviews(rgb, mask, rejected, codes, displayed, len(windows), ident, stage / "images" / ident)
    print(f"{short_id(ident)}   " + "   ".join(f"{r['fiber_type']} {r['n']:,}" for r in rows), flush=True)
    return table, rows, panel


def model_description(cfg=None):
    if cfg is None:
        cfg = settings("typing")
    neighbors = " and ".join(map(str, cfg["neighbors"]))
    return f"""<p>Each fiber is compared with up to {neighbors} other fibers in the same tissue fragment within {cfg['radius_um']:g} µm.
Each local model needs at least {cfg['min_neighbors']} neighbors, a two-component BIC improvement of at least {cfg['min_bic_gain']:g} and
{cfg['min_separation_sd']:g} standard deviations of separation. A call requires at least {cfg['min_probability']:.0%} model probability and agreement
in direction across supported scales. Unresolved profiles retain their area and diameter.
Probabilities describe model fits. Independent reference labels would be needed to estimate typing accuracy.</p>"""


def write_report(summary, panels, path, *, color=False, comparison=None, native=False, search_report=None, method=None):
    sections = []
    map_label = "Open the stain-level overview" if native else "Open full-resolution fiber outlines"
    for ident, rows in summary.groupby("image_id", sort=False):
        first = rows.iloc[0]
        folder = "images/" + quote(ident, safe="") + "/"
        cells = []
        for r in rows.to_dict("records"):
            call = r["fiber_type"]
            swatch = "#%02x%02x%02x" % COLORS[call]
            percent = f"{r['percent_of_accepted']:.1f}%" if r['n_accepted'] else "—"
            cells.append(f'<tr><th><i style="background:{swatch}"></i>{TITLES[call]}</th>'
                         f'<td>{r["n"]:,}</td><td>{percent}</td>')
            for col in METRICS:
                med, lo, hi = (r[f"{col}_{k}"] for k in ("median", "q25", "q75"))
                value = f"{med:,.1f} [{lo:,.1f}–{hi:,.1f}]" if np.isfinite(med) else "—"
                cells.append(f"<td>{value}</td>")
            cells.append("</tr>")
        native_fields = (f'<p><a href="{folder}native_segmentation_fields.jpg">Compare the original stain, previous outlines and native outlines in fixed fields</a>.</p>'
                         if native else '')
        sections.append(f'<section><h2>{escape(short_id(ident))}</h2><p>{first.n_accepted:,} accepted profiles.'
                        f' Segmentation review <b>{escape(first.status)}</b>. {escape(first.review_notes)}</p>{native_fields}'
                        '<div class="scroll"><table><thead><tr><th>Fiber type</th><th>Count</th><th>Share</th>'
                        '<th>Area (µm²)</th><th>Minimum Feret (µm)</th></tr></thead><tbody>'
                        + "".join(cells) + '</tbody></table></div>'
                        f'<figure class="section-map"><a href="{folder}overview_full.jpg"><img loading="lazy" '
                        f'src="{folder}overview.jpg" alt="Whole-section type map for {escape(short_id(ident))}"></a>'
                        f'<figcaption><a href="{folder}overview_full.jpg">{map_label}</a>. '
                        'Gray marks excluded candidates. Numbered boxes locate the review fields. '
                        'U marks the additional high-unresolved field when present.</figcaption></figure>'
                        f'<figure><img loading="lazy" src="data:image/jpeg;base64,{panels[ident]}" '
                        f'alt="Original stain above corresponding type outlines for {escape(short_id(ident))}">'
                        '<figcaption>Original stain above, type outlines below. Field coordinates are in '
                        'analysis-level pixels. The scale bars measure 50 µm.</figcaption></figure></section>')
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Fast Myo fiber types</title>
<style>body{font:16px/1.5 system-ui,sans-serif;color:#14292f;max-width:1250px;margin:2em auto;padding:0 1em}
a{color:#006d71}h2{margin-bottom:0}section{border-top:1px solid #bbb;margin-top:1.6em}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:.3em .8em;border-bottom:1px solid #ddd}
th:first-child{text-align:left}i{display:inline-block;width:1em;height:.6em;margin-right:.45em;border:1px solid #555}
figure{margin:1em 0}img{width:100%;height:auto}figcaption{font-size:.9em}.scroll{overflow-x:auto}</style>
<h1>Fast Myo fiber types</h1>
<p>Locally light staining indicates type 1 (slow myosin) and locally dark staining indicates type 2
(fast myosin), using the study’s Fast Myo interpretation. Percentages use all accepted profiles
in the section. Morphology values show the median [25th–75th percentile] within each row.</p>
""" + (model_description() if method is None else method) + """
<p><a href="image_type_summary.csv">Per-image counts and morphology</a> ·
<a href="typed_fibers.csv">Individual fiber measurements and local fits</a></p>"""
    if native:
        link = quote(os.path.relpath(search_report or study_path("search")/"report.html", path.parent))
        html += ('<p>Segmentation and morphology use native pixels. Fiber typing uses the established '
                 'stain grid aligned to each native label. Field coordinates and the section '
                 'overview use that same grid. Individual-fiber accuracy was audited on C1. Other sections '
                 f'received targeted visual review. <a href="{link}">'
                 'Open the C1 parameter and validation report</a>.</p>')
    if color:
        html += ("<p>The typing signal is the median signed blue minus red in the eroded fiber interior. "
                 "The lower local color population is called dark type 2 and the higher one light type 1.</p>")
    if comparison is not None:
        view = comparison.copy()
        view["Section"] = view.image_id.map(short_id)
        view = view.rename(columns={"previous_accepted":"Previous profiles","accepted":"Color workflow profiles",
                          "previous_unresolved_pct":"Previously unresolved (%)",
                          "unresolved_pct":"Currently unresolved (%)"})
        columns = ["previous_accepted","previous_unresolved","accepted","type_1","type_2","unresolved"]
        pooled = comparison.groupby("cohort")[columns].sum()
        pooled.loc["All sections"] = pooled.sum()
        for prefix in ("previous_", ""):
            pooled[prefix+"unresolved_pct"] = 100*pooled[prefix+"unresolved"]/pooled[prefix+"accepted"].replace(0,np.nan)
        pooled = pooled.drop(columns="previous_unresolved").rename(columns={
            "previous_accepted":"Previous profiles","accepted":"Current profiles","type_1":"Light type 1",
            "type_2":"Dark type 2","unresolved":"Unresolved","previous_unresolved_pct":"Previously unresolved (%)",
            "unresolved_pct":"Currently unresolved (%)"})
        html += ("<h2>Cohort results</h2><p>Counts pool accepted profiles across the sections in each group. "
                 "The unresolved percentage uses the accepted total from the corresponding run.</p>"
                 + pooled.rename_axis("Group").reset_index().round(1).to_html(index=False,border=0,na_rep="—"))
        html += ("<h2>Comparison with the previous workflow</h2>"
                 "<p>The revised watershed uses persistent color and brightness edges. Traceable, unclaimed "
                 "reviewed outlines can be recovered. Previous exclusions are carried across at an intersection "
                 f"over union of at least {settings('review')['carry_iou']:.2f}. Changed candidates with substantial overlap were reviewed "
                 "against the original stain. C1 uses its pilot decisions. Counts describe accepted profiles. "
                 "The C1 pilot has a separate marked-field audit.</p>"
                 + view[["Section","Previous profiles","Color workflow profiles","Previously unresolved (%)",
                         "Currently unresolved (%)"]].round(1).to_html(index=False,border=0,na_rep="—")
                 + '<p><a href="section_comparison.csv">All section comparisons</a> · '
                 '<a href="sections.csv">Mask provenance and review status</a> · '
                 '<a href="adjudications.csv">Candidate decisions</a></p>')
    for name, title, caption in (
            (ATLAS, "Whole-section type maps", "Color tints show the tissue covered by each classification. Gray marks excluded candidates."),
            (COUNT_PLOT, "Fiber type counts and proportions", "Each row shows one section. Percentages use all accepted profiles."),
            (SIZE_PLOT, "Cross-sectional area and minimum Feret diameter", "Boxes span the middle 50% of profiles. Lines mark medians. Whiskers extend to observations within 1.5 interquartile ranges. Dots show more extreme profiles."),
            (REASON_PLOT, "Reasons for unresolved calls", "Numbers give profile counts. Shading shows the share of unresolved profiles within each section.")):
        html += (f'<figure><a href="{name}"><img loading="lazy" src="{name}" alt="{title}"></a>'
                 f'<figcaption><a href="{name}">{title}</a>. {caption}</figcaption></figure>')
    if native:
        html = html.replace("Color workflow profiles", "Native segmentation profiles")
    path.write_text(html + "\n".join(sections) + "</html>\n", encoding="utf-8")


def run(analysis, processed, output, jobs=1, figures_only=False):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if any(output.resolve().is_relative_to(root.resolve()) for root in (analysis, processed)):
        raise ValueError("Choose a separate output directory for typing")
    manifest = pd.read_csv(analysis / "sections.csv", keep_default_na=False)
    if manifest.empty or manifest.image_id.duplicated().any():
        raise ValueError("Expected one reviewed manifest row per section")
    images = {image_id(p): p for p in fast_myo_images(processed)}
    saved_groups = {}
    method = model_description()
    if figures_only:
        saved_method = output / "typing_settings.json"
        if saved_method.is_file():
            method = model_description(json.loads(saved_method.read_text()))
        else:
            # Pre-YAML runs carry the number of neighbors and diagnostics in the saved table.
            method = "<p>The saved per-fiber table records the neighborhood fits used for each call.</p>"
        saved = pd.read_csv(output / "typed_fibers.csv", converters={k: float for k in (*CENTROIDS, *METRICS)})
        if saved.duplicated(["image_id", "label"]).any() or not saved.image_id.isin(manifest.image_id).all():
            raise ValueError("Saved type labels do not match the reviewed sections")
        for ident, n in zip(manifest.image_id, manifest.n_fibers):
            group = saved[saved.image_id == ident]
            if len(group) != n:
                raise ValueError(f"{ident}: saved typing count differs from reviewed count")
            saved_groups[ident] = group
    items = [(r, images[r["image_id"]], saved_groups.get(r["image_id"])) for r in manifest.to_dict("records")]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        process = partial(process_section, analysis=analysis, stage=stage)
        if jobs == 1:
            results = list(map(process, items))
        else:
            with ProcessPoolExecutor(max_workers=jobs, **pool_config()) as pool:
                results = list(pool.map(process, items))
        tables, rows, panels = zip(*results)
        fibers = pd.concat(tables, ignore_index=True)
        summary = pd.DataFrame([row for group in rows for row in group])
        if figures_only:
            previous = pd.read_csv(output / "image_type_summary.csv", converters={"review_notes": str, "status": str})
            pd.testing.assert_frame_equal(summary, previous, check_dtype=False, rtol=1e-12, atol=1e-12)
        else:
            (stage / "typing_settings.json").write_text(json.dumps(settings("typing"), indent=2) + "\n")
            fibers.to_csv(stage / "typed_fibers.csv", index=False)
            summary.to_csv(stage / "image_type_summary.csv", index=False)
        result_figures(summary, fibers, stage)
        write_report(summary, dict(zip(manifest.image_id, panels)), stage / "report.html",
                     color="interior_blue_minus_red_median" in fibers.columns, method=method)
        # Serialize publication when multiple runs target the same directory.
        directory = os.open(output, os.O_RDONLY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            for source in sorted(stage.rglob("*")):
                if source.is_file() and source.name != "report.html":
                    dest = output / source.relative_to(stage)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(source, dest)
            os.replace(stage / "report.html", output / "report.html")
        finally:
            os.close(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", nargs="?", type=Path, help="reviewed Fast Myo segmentation directory")
    parser.add_argument("output", nargs="?", type=Path, help="separate typing output directory")
    parser.add_argument("--processed", type=Path, help="section crop root (default: configured processed directory)")
    parser.add_argument("--jobs", type=int, help="number of sections to process concurrently")
    parser.add_argument("--figures-only", action="store_true", help="render the saved typing results and refresh the report")
    args = parse_args(parser)
    run(args.analysis or study_path("analysis"), args.processed or study_path("processed"),
        args.output or study_path("typing"), settings("runtime")["jobs"] if args.jobs is None else args.jobs,
        args.figures_only)


if __name__ == "__main__":
    main()
