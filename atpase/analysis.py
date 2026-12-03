"""Segment and measure individual fiber profiles in Fast Myo section crops."""


import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from html import escape
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
from urllib.parse import quote

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from atpase.config import parse_args, pool_config, settings, study_path
from atpase.measurement import REVIEW_REASONS, measure
from atpase.segmentation import segment
import tifffile


METRICS = {"area_um2": "Cross-sectional area (µm²)", "min_feret_um": "Minimum Feret diameter (µm)"}
BOXPLOT_FILES = {"area_um2": "cross_sectional_area_boxplot.png",
                 "min_feret_um": "minimum_feret_diameter_boxplot.png"}
REVIEW_COLUMNS = ["image_id", "mask_digest", "status", "review_notes"]


def fast_myo_images(root):
    folders = [d for d in root.iterdir() if d.is_dir() and d.name.casefold().endswith("fast myo")]
    images = sorted(p for folder in folders for p in folder.glob("*/*.ome.tiff"))
    if not images:
        raise ValueError(f"No Fast Myo section crops found in {root}")
    if len({image_id(path) for path in images}) != len(images):
        raise ValueError("Slide and crop identifiers must be unique across Fast Myo folders")
    return images


def image_id(path):
    return path.parent.name + "__" + path.name.removesuffix(".ome.tiff")


def short_id(image):
    slide, crop = image.rsplit("__", 1)
    return slide.split()[0] + " · " + crop


def read_level(path, level):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        if not 0 <= level < len(series.levels):
            raise ValueError(f"{path}: unavailable pyramid level {level}")
        pixels = ET.fromstring(tif.ome_metadata).find(".//{*}Pixels")
        # Infer the integer sampling stride from the file. Changing the crop writer's
        # settings should not reinterpret previously exported, calibrated pyramids.
        stride = 1
        if level:
            base = series.shape[:2]
            reduced = series.levels[1].shape[:2]
            estimate = max(math.ceil(n / m) for n, m in zip(base, reduced))
            preferred = settings("cropping")["pyramid_downsample"]
            stride = preferred if all(math.ceil(n/preferred) == m for n, m in zip(base, reduced)) else estimate
        scales = []
        factors = []
        for axis, dim in (("X", 1), ("Y", 0)):
            unit = pixels.get(f"PhysicalSize{axis}Unit", "µm")
            convert = {"µm": 1, "um": 1, "nm": 0.001, "mm": 1000}.get(unit)
            if convert is None or pixels.get(f"PhysicalSize{axis}") is None:
                raise ValueError(f"Missing or unsupported {axis} calibration in {path}")
            # The crop writer uses a fixed integer stride, including at the last pixel of odd dimensions.
            factor = stride ** level
            if math.ceil(series.shape[dim] / factor) != series.levels[level].shape[dim]:
                raise ValueError(f"Unexpected pyramid geometry in {path}")
            factors.append(factor)
            scales.append(float(pixels.get(f"PhysicalSize{axis}")) * convert * factor)
        if not np.all(np.isfinite(scales)) or min(scales) <= 0:
            raise ValueError(f"Invalid physical pixel sizes in {path}")
        return series.levels[level].asarray(maxworkers=settings("runtime")["crop_read_workers"]), scales, factors


def boundaries(labels):
    edges = np.zeros(labels.shape, np.uint8)
    edges[1:] |= labels[1:] != labels[:-1]
    edges[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    return edges


def outlined(rgb, labels, rejected):
    view = rgb.copy()
    view[boundaries(rejected) > 0] = [255, 168, 30]
    view[boundaries(labels) > 0] = [15, 235, 206]
    return view


def review_windows(rgb, scales):
    """Fixed, spread-out fields spanning dark, median, pale and mixed tissue."""
    cfg = settings("review")
    h, w = rgb.shape[:2]
    side = min(h, w, max(cfg["field_min_px"], round(cfg["field_side_um"] / math.sqrt(np.prod(scales)))))
    candidates = []
    for y in range(0, h-side+1, max(1, side//2)):
        for x in range(0, w-side+1, max(1, side//2)):
            patch = rgb[y:y+side:cfg["field_sample_px"], x:x+side:cfg["field_sample_px"]].astype(np.int16)
            green = patch[:, :, 1]
            tissue = (green < cfg["field_green_limit"]) & (patch[:, :, 0] - green > cfg["field_red_green"])
            if tissue.mean() > cfg["field_tissue_fraction"]:
                candidates.append((float(np.median(green[tissue])), x, y))
    if not candidates:
        return [(w//2-side//2, h//2-side//2, side)]
    values = np.array([v[0] for v in candidates])
    chosen = []
    for quantile in cfg["field_quantiles"]:
        target = np.quantile(values, quantile)
        for _, x, y in sorted(candidates, key=lambda v: abs(v[0]-target)):
            if all(math.hypot(x-a, y-b) > cfg["field_spacing"]*side for a,b,_ in chosen):
                chosen.append((x, y, side))
                break
    return chosen


def image_views(rgb, labels, rejected, scales, ident, dest):
    windows = review_windows(rgb, scales)
    width = 1050
    h, w = labels.shape
    ratio = min(1, width / max(w, h))
    ow, oh = max(1,round(w*ratio)), max(1,round(h*ratio))
    # Downsample the boundary occupancy separately to keep fine outlines visible.
    small = cv2.resize(rgb, (ow, oh), interpolation=cv2.INTER_AREA)
    edge = cv2.resize(boundaries(labels).astype(np.float32), (ow,oh), interpolation=cv2.INTER_AREA)
    excl = cv2.resize((rejected>0).astype(np.float32), (ow,oh), interpolation=cv2.INTER_AREA)
    for alpha, color in [(0.48*excl, [255,168,30]), (np.minimum(0.9, 2.5*edge), [15,235,206])]:
        small = (small*(1-alpha[:,:,None]) + np.array(color)*alpha[:,:,None]).astype(np.uint8)
    canvas = Image.new("RGB", (max(ow, 600),oh+38), "white")
    canvas.paste(Image.fromarray(small),(0,38))
    draw = ImageDraw.Draw(canvas)
    draw.text((8,5), short_id(ident) + "   |   teal: measured   amber: excluded   boxes: review fields",
              fill="black")
    for i,(x,y,side) in enumerate(windows,1):
        xx, yy = int(x*ratio), int(y*ratio)+38
        draw.rectangle((xx, yy, int((x+side)*ratio), int((y+side)*ratio)+38),outline="white",width=2)
        draw.text((xx+2,yy+1),str(i),fill="black",stroke_width=1,stroke_fill="white")
    canvas.save(dest/"overview.jpg",quality=92)

    full = Image.fromarray(outlined(rgb, labels, rejected))
    header = 62
    canvas = Image.new("RGB", (max(w, 800), h+header), "white")
    canvas.paste(full, (0, header))
    del full
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf"), 24)
    draw.text((10,12), short_id(ident) + "   |   Cyan: measured   Orange: excluded", font=font, fill="black")
    for i,(x,y,side) in enumerate(windows,1):
        draw.rectangle((x,y+header,x+side,y+side+header),outline="white",width=2)
        draw.text((x+3,y+header+2),str(i),font=font,fill="white",stroke_width=1,stroke_fill="black")
    canvas.save(dest/"overview_full.jpg",quality=94,subsampling=0)

    thumb = 330
    canvas = Image.new("RGB",(thumb*len(windows),2*thumb+62),"white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6,3),short_id(ident)+"   |   upper: source   lower: teal measured, amber excluded",fill="black")
    for i,(x,y,side) in enumerate(windows):
        box = np.s_[y:y+side,x:x+side]
        for row,arr in enumerate((rgb[box], outlined(rgb[box], labels[box], rejected[box]))):
            canvas.paste(Image.fromarray(arr).resize((thumb,thumb),Image.Resampling.BILINEAR),
                         (i*thumb, 41+row*thumb))
        draw.text((i*thumb+5,23),f"Field {i+1}   x={x}, y={y} (analysis pixels)",fill="black")
        xx, yy = i*thumb+10, 2*thumb+28
        draw.line((xx,yy,xx+round(50/scales[0]*thumb/side),yy),fill="white",width=4)
        draw.text((xx,yy-14),"50 µm",fill="white",stroke_width=1,stroke_fill="black")
    canvas.save(dest/"fields.jpg",quality=94)
    return windows


def largest_profiles(rgb, accepted, fibers, ident, dest):
    largest = fibers.sort_values("area_um2", ascending=False, kind="stable").head(settings("review")["largest_candidates"]).copy()
    largest["rank"] = np.arange(1,len(largest)+1)
    largest.to_csv(dest/"largest_candidates.csv",index=False)
    bounds = ndi.find_objects(accepted)
    panel = Image.new("RGB", (4*245, max(1, math.ceil(len(largest)/4))*265+25), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((5, 3), short_id(ident) + "   |   largest automatic candidates, before visual review",
              fill="black")
    for i, row in enumerate(largest.itertuples()):
        ys, xs = bounds[row.label-1]
        span = max(ys.stop-ys.start,xs.stop-xs.start) + 52
        x = max(0,(xs.start+xs.stop-span)//2)
        y = max(0,(ys.start+ys.stop-span)//2)
        box = np.s_[y:y+span,x:x+span]
        patch = rgb[box].copy()
        patch[boundaries(accepted[box] == row.label)>0] = [0,255,255]
        tile = Image.fromarray(patch)
        tile.thumbnail((240,240),Image.Resampling.LANCZOS)
        col, top = i%4*245, i//4*265+25
        draw.text((col+3,top),f"{i+1}. label {row.label}   {row.area_um2:,.0f} µm²",fill="black")
        # Magnify small candidates as well, preserving their aspect ratios.
        ratio = min(240/tile.width,240/tile.height)
        panel.paste(tile.resize((round(tile.width*ratio),round(tile.height*ratio))),(col,top+18))
    panel.save(dest/"largest_candidates.jpg",quality=94)
    return largest


def dark_review_panel(rgb, accepted, fibers, decisions, dest):
    candidates = fibers.loc[fibers.admitted_by_dark_rule.astype(bool)]
    width = 145
    columns = min(8, max(2, len(candidates)))
    rows = max(1, math.ceil(len(candidates)/columns))
    panel = Image.new("RGB", (columns*width, 33+rows*(2*width+20)), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((4,3), "Dark candidates | upper: source | lower: original automatic outline", fill="black")
    if candidates.empty:
        draw.text((4,25),"No newly eligible dark candidates.",fill="black")
    boxes = ndi.find_objects(accepted) if len(candidates) else []
    codes = decisions.set_index("label").exclusion_code if decisions is not None else {}
    for k,obj in enumerate(candidates.itertuples()):
        ys, xs = boxes[obj.label-1]
        side = max(ys.stop-ys.start,xs.stop-xs.start)+20
        x = max(0,(xs.start+xs.stop-side)//2)
        y = max(0,(ys.start+ys.stop-side)//2)
        box = np.s_[y:y+side,x:x+side]
        source = rgb[box]
        view = source.copy()
        code = codes.get(obj.label)
        view[boundaries(accepted[box] == obj.label)>0] = [255,168,30] if code else [15,235,206]
        result = "pending" if code is None else ("retained" if code==0 else f"excluded {code}")
        left, top = k%columns*width, 28+k//columns*(2*width+20)
        draw.text((left+1,top), f"ID {obj.label} · {result}", fill="black")
        for j,arr in enumerate((source,view)):
            im = Image.fromarray(arr)
            im = im.resize((max(1,round(im.width*width/max(im.size))),max(1,round(im.height*width/max(im.size)))))
            panel.paste(im,(left,top+18+j*width))
    panel.save(dest/"dark_candidates.jpg",quality=94)


def apply_visual_review(accepted, excluded, fibers, largest, decisions, counts):
    if decisions is None:
        return accepted, excluded, fibers
    reviewed = decisions.set_index("label").sort_index()
    expected = fibers.set_index("label")
    if (not reviewed.index.is_unique or not largest.label.isin(reviewed.index).all()
            or not reviewed.index.isin(expected.index).all()):
        raise ValueError("Review must cover the largest candidates and reference unique current labels")
    geometry = ["area_um2","centroid_x_level0_px","centroid_y_level0_px","min_feret_um"]
    if not np.allclose(expected.loc[reviewed.index,geometry],reviewed[geometry],rtol=0,atol=1e-6):
        raise ValueError("Visual review geometry differs from the current segmentation")
    codes = np.zeros(len(fibers)+1,np.uint8)
    for label, decision in reviewed["exclusion_code"].items():
        if decision != 0 and decision not in REVIEW_REASONS:
            raise ValueError(f"Unknown visual review code {decision}")
        codes[label] = int(decision)
    original_labels = fibers.label.to_numpy()
    keep = codes[original_labels] == 0
    filtered = fibers.loc[keep].copy()
    lookup = np.zeros(len(fibers)+1, np.uint32)
    lookup[original_labels[keep]] = np.arange(1,len(filtered)+1)
    filtered["label"] = lookup[original_labels[keep]]
    for code, name in REVIEW_REASONS.items():
        counts[name] = int((codes==code).sum())
    return lookup[accepted], np.maximum(excluded,codes[accepted]), filtered


def analyze_image(arg):
    path, output, decisions = arg
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    ident = image_id(path)
    print(f"Segmenting {short_id(ident)}", flush=True)
    rgb, scales, factors = read_level(path, settings("segmentation")["level"])
    labels, evidence, dark = segment(rgb, scales)
    accepted, excluded, fibers, counts = measure(labels, evidence, dark, scales, factors, ident, rgb)
    cutoff = fibers.attrs["dark_cutoff"]
    dark_candidates = int(fibers.admitted_by_dark_rule.sum())
    del labels, evidence, dark
    dest = output/"images"/ident
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        tmp = Path(tmp)
        largest = largest_profiles(rgb,accepted,fibers,ident,tmp)
        dark_review_panel(rgb,accepted,fibers,decisions,tmp)
        accepted, excluded, fibers = apply_visual_review(accepted,excluded,fibers,largest,decisions,counts)
        meta = {"axes":"YX","PhysicalSizeX":scales[0],"PhysicalSizeY":scales[1],
                "PhysicalSizeXUnit":"µm","PhysicalSizeYUnit":"µm"}
        for name, mask in (("fibers",accepted), ("exclusions",excluded)):
            tifffile.imwrite(tmp/(name+".ome.tif"), mask, ome=True, tile=(256,256), compression="zlib",
                             compressionargs={"level": 2}, metadata=meta, maxworkers=settings("runtime")["mask_workers"])
        windows = image_views(rgb, accepted, excluded, scales, ident, tmp)
        fibers.to_csv(tmp/"measurements.csv", index=False)
        info = {"image_id":ident, "input":str(path), "stain":"Fast Myo", "level":settings("segmentation")["level"],
                "pixel_size_xy_um":scales, "downsample_xy":factors, "shape_yx":list(accepted.shape),
                "review_windows_xy_size":windows, "excluded_counts":counts,
                "measurement_settings":{"dark_quantile":settings("measurement")["dark_quantile"],
                                        "largest_candidates":settings("review")["largest_candidates"]},
                "dark_quartile_green":cutoff, "n_dark_rule_candidates":dark_candidates,
                "n_candidates_reviewed":len(decisions) if decisions is not None else 0}
        (tmp/"section.json").write_text(json.dumps(info, indent=2)+"\n")
        for p in sorted(tmp.iterdir()):
            os.replace(p, dest/p.name)
    print(f"Measured {len(fibers):,} profiles in {short_id(ident)}", flush=True)


def metric_stats(values):
    n = len(values)
    mean = values.mean()
    sd = values.std(ddof=1) if n >= 2 else np.nan
    q25 = values.quantile(0.25)
    q75 = values.quantile(0.75)
    return {"mean":mean, "sd":sd, "median":values.median(), "q25":q25, "q75":q75,
            "iqr":q75-q25, "cv_pct":100*sd/mean if n >= 2 and mean > 0 else np.nan}


def cohort_overview(summary, all_fibers, output):
    """Pool crops within each specimen before calculating specimen-weighted statistics."""
    data = all_fibers.merge(summary[["image_id", "specimen", "cohort"]], on="image_id", validate="many_to_one")
    specimen_medians = data.groupby("specimen")[list(METRICS)].median()

    def describe(label, unit, sections, values):
        counts = {"population":label, "statistical_unit":unit, "n_specimens":sections.specimen.nunique(),
                  "n_sections":len(sections), "n_fibers":sections.n_fibers.sum(),
                  "n_admitted_by_dark_rule":sections.n_admitted_by_dark_rule.sum(),
                  "n_outer_tissue_layer":sections.excluded_outer_tissue_layer.sum()}
        if "n_dark_rule_candidates" in sections:
            counts["n_dark_rule_candidates"] = sections.n_dark_rule_candidates.sum()
        for col in METRICS:
            for name, q in (("median", .5), ("q25", .25), ("q75", .75)):
                counts[f"{col}_{name}"] = values[col].quantile(q) if len(values) else np.nan
        return counts

    specimens = []
    for specimen, sections in summary.groupby("specimen", sort=False):
        row = describe(specimen, "fiber", sections, data.loc[data.specimen == specimen])
        specimens.append({"cohort":sections.cohort.iloc[0], **row})
    pd.DataFrame(specimens).to_csv(output/"specimens.csv", index=False)
    rows = []
    for cohort, sections in summary.groupby("cohort", sort=False):
        medians = specimen_medians.loc[specimen_medians.index.isin(sections.specimen)]
        rows.append(describe(cohort, "specimen median", sections, medians))
    rows.append(describe("All specimens", "specimen median", summary, specimen_medians))
    rows.append(describe("All profiles", "fiber", summary, data))
    pd.DataFrame(rows).to_csv(output/"cohort.csv", index=False)
    return rows


def section_boxplots(rows, tables, output):
    order = {slide:i for i,slide in enumerate(settings("specimens"))}
    grouped = sorted(zip(rows,tables), key=lambda item:(order.get(item[0]["specimen"],len(order)), item[0]["image_id"]))
    ticks = [f'{row["cohort"]} {row["specimen"]}\n{row["image_id"].rsplit("__", 1)[1]}\nn={len(table):,}'
             for row, table in grouped]
    for col, metric in METRICS.items():
        fig, ax = plt.subplots(figsize=(max(7, 1.05*len(grouped)+1), 6), layout="constrained")
        for i, (row, table) in enumerate(grouped):
            color = settings("specimens").get(row["specimen"], ("Unassigned", "#aaaaaa"))[1]
            if len(table):
                ax.boxplot(table[col], positions=[i], orientation="vertical", widths=.62, manage_ticks=False,
                           patch_artist=True, boxprops={"facecolor":color,"edgecolor":"#293740"},
                           medianprops={"color":"#141c20","linewidth":1.5},
                           flierprops={"marker":".","markersize":2.4,"markeredgecolor":color,"alpha":.6})
        axis_label = metric
        if col == "area_um2" and any(len(table) for table in tables):
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
            axis_label += " · log scale"
        else:
            ax.set_ylim(bottom=0)
        ax.set_title(f'{metric.split(" (")[0]} by Fast Myo section')
        ax.set_ylabel(axis_label)
        ax.set_xticks(range(len(grouped)), ticks, fontsize=9)
        ax.set_xlim(-.6, len(grouped)-.4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
        fig.savefig(output/BOXPLOT_FILES[col], dpi=170)
        plt.close(fig)


def write_report(rows, output, overview=None, *, methods=None):
    cards = []
    for row in rows:
        ident = row["image_id"]
        folder = "images/" + quote(ident, safe="") + "/"
        figures = []
        for filename, title in (("overview.jpg","Section segmentation"), ("fields.jpg","Review fields"),
                                ("distributions.png","Fiber size distributions")):
            target = "overview_full.jpg" if filename == "overview.jpg" and overview is not None else filename
            if target != filename:
                title = "Section segmentation · open full resolution"
            figures.append(f'<figure><a href="{folder}{target}"><img loading="lazy" '
                           f'src="{folder}{filename}" alt="{title}"></a><figcaption>{title}</figcaption></figure>')
        decision_text = (f' Visual review excluded {row["n_excluded_on_review"]} of the '
                         f'{row["n_candidates_reviewed"]} individually reviewed candidates.'
                         if row["n_candidates_reviewed"] else '')
        cards.append(f'<section><h2>{escape(short_id(ident))}</h2><p>{row["n_fibers"]:,} measured profiles'
                     f' · {escape(row["status"])}. {escape(row["review_notes"])}{decision_text}</p>'
                     f'<div class="figures">{"".join(figures)}</div><p>'
                     f'<a href="{folder}fibers.ome.tif">Fiber labels</a> · '
                     f'<a href="{folder}exclusions.ome.tif">Exclusion mask</a> · '
                     f'<a href="{folder}measurements.csv">Section measurements</a> · '
                     f'<a href="{folder}largest_candidates.jpg">Largest candidates before review</a> · '
                     f'<a href="{folder}largest_candidates.csv">Candidate identifiers</a>'
                     + (f' · <a href="{folder}dark_candidates.jpg">Dark candidates and review outcomes</a>'
                        if (output/"images"/ident/"dark_candidates.jpg").is_file() else '') + '</p></section>')
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Fast Myo fiber measurements</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:1300px;margin:2em auto;padding:0 1.2em;color:#182b30}
section{border-top:1px solid #bbb;padding:1em 0}a{color:#17696b}.figures{display:grid;
grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:1em}img{width:100%;height:auto}
figure{margin:0}figcaption{font-size:.9em}h2{margin-bottom:0}.mainplot{max-width:800px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:.35em .65em;text-align:right;border-bottom:1px solid #ccc}
th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}</style>
<h1>Fast Myo fiber measurements</h1>
"""
    if overview is not None:
        html += """<h2>Cohort overview</h2><p>Each specimen contributes one median to the cohort rows.
The pooled row gives each measured fiber equal weight. Brackets show the 25th and 75th percentiles.</p>
<div class="scroll"><table><thead><tr><th>Population</th><th>Specimens</th><th>Sections</th><th>Measured fibers</th>
<th>Admitted by dark rule</th><th>Outer layer excluded</th><th>Area, µm²</th><th>Min. Feret, µm</th></tr></thead><tbody>"""
        for r in overview:
            label = "All profiles (pooled)" if r["statistical_unit"] == "fiber" else r["population"]
            html += f'<tr><td>{escape(label)}</td>'
            for key in ("n_specimens","n_sections","n_fibers","n_admitted_by_dark_rule","n_outer_tissue_layer"):
                html += f'<td>{r[key]:,}</td>'
            for col in METRICS:
                med, lo, hi = (r[f"{col}_{k}"] for k in ("median","q25","q75"))
                html += f'<td>{med:,.1f} [{lo:,.1f}–{hi:,.1f}]</td>' if np.isfinite(med) else '<td>—</td>'
            html += '</tr>'
        html += """</tbody></table></div><p><a href="cohort.csv">Cohort statistics</a> ·
<a href="specimens.csv">Specimen statistics</a></p>"""
        for col, filename in BOXPLOT_FILES.items():
            html += f'<figure><a href="{filename}"><img src="{filename}" alt="Vertical box plots of {METRICS[col]} by section"></a></figure>'
        quantiles = sorted({item["dark_quantile"] for item in methods or []})
        dark_rule = (f"the lowest {quantiles[0]:.0%} of interior green intensities" if len(quantiles) == 1
                     else "the recorded dark-intensity quantile")
        html += f"""<p>Each box shows the middle 50% of a section’s measurements. The line marks the median.
Whiskers extend to observations within 1.5 interquartile ranges of the box. Dots show more extreme profiles.
Area is shown on a logarithmic axis. Blue shades identify control slides and orange shades identify patient slides.</p>
<p>Dark-rule counts are final measured profiles admitted by the relaxed texture check. Darkness uses {dark_rule} within a section. Tissue-edge counts are otherwise eligible
profiles facing the exterior of a fragment (exclusion code 12). Rectangular crop contact has code 1.
These measurements describe Fast Myo staining and morphology. No fiber types have been assigned.</p>"""
        pooled = overview[-1]
        html += (f'<p>The relaxed dark rule proposed {pooled["n_dark_rule_candidates"]:,} interior profiles. '
                 f'{pooled["n_admitted_by_dark_rule"]:,} are in the measurements. Open a section’s dark-candidate '
                 'panel to compare the original stain with its outline. Review codes identify merged profiles (8), '
                 'folded or disrupted tissue (9), longitudinal profiles (10), inclusion of non-muscle tissue (11), '
                 'and incomplete or mistraced outlines (13).</p>')
    html += """
<p>Each section is summarized separately. Teal outlines mark measured profiles and amber marks exclusions.
The coefficient of variation is 100 × sample standard deviation / mean. Visual review samples fields across each section. Automated outlines can miss fibers, split them, merge neighbors, or include connective tissue.</p>
<p><a href="sections.csv">Section summaries</a> · <a href="fibers.csv">All fiber measurements</a> ·
<a href="review.csv">Visual review notes</a></p>
<a href="variability.png"><img class="mainplot" src="variability.png" alt="Within-section size variability"></a>
"""
    if any(row["n_candidates_reviewed"] for row in rows) and (output/"adjudications.csv").is_file():
        html += ('<p>The largest automatic candidates in each section were reviewed individually. '
                 'Profiles excluded in this review are removed from the measurements and marked in the '
                 '<a href="adjudications.csv">decision table</a>.</p>')
    html += "\n".join(cards) + "</html>\n"
    (output/"report.html").write_text(html, encoding="utf-8")


def mask_digest(dest, info):
    geometry = {key: info[key] for key in ("shape_yx", "pixel_size_xy_um", "review_windows_xy_size")}
    digest = sha256(json.dumps(geometry, sort_keys=True).encode())
    for name in ("fibers.ome.tif", "exclusions.ome.tif"):
        # Hash the pixel tiles, avoiding the new OME UUID written at every export.
        with tifffile.TiffFile(dest/name) as tif, (dest/name).open("rb") as stream:
            page = tif.pages[0]
            for offset, size in zip(page.dataoffsets, page.databytecounts):
                stream.seek(offset)
                digest.update(stream.read(size))
    return digest.hexdigest()


def summary_reports(images, output):
    tables, rows, methods = [], [], []
    review_path = output/"review.csv"
    reviews = pd.read_csv(review_path, keep_default_na=False).set_index("image_id") if review_path.exists() else None
    for path in images:
        ident = image_id(path)
        dest = output/"images"/ident
        table = pd.read_csv(dest/"measurements.csv")
        tables.append(table)
        info = json.loads((dest/"section.json").read_text())
        methods.append(info.get("measurement_settings", {"dark_quantile": 0.25, "largest_candidates": 8}))
        counts = info["excluded_counts"]
        reviewed_count = sum(counts.get(name,0) for name in REVIEW_REASONS.values())
        row = {"image_id":ident, "source_slide":path.parent.name, "crop":path.name,
               "n_fibers":len(table), "n_excluded_candidates":sum(counts.values()),
               "n_candidates_reviewed":info.get("n_candidates_reviewed", min(8,len(table)+reviewed_count)
                                               if any(name in counts for name in REVIEW_REASONS.values()) else 0),
               "n_excluded_on_review":reviewed_count,
               **{"excluded_"+k.replace(" ","_"):v for k,v in counts.items()}}
        if "admitted_by_dark_rule" in table:
            specimen = path.parent.name.split()[0]
            row.update(specimen=specimen, cohort=settings("specimens").get(specimen, ("Unassigned", None))[0],
                       n_admitted_by_dark_rule=int(table.admitted_by_dark_rule.sum()),
                       n_dark_rule_candidates=info.get("n_dark_rule_candidates", int(table.admitted_by_dark_rule.sum())),
                       dark_quartile_green=info["dark_quartile_green"])
        row["mask_digest"] = mask_digest(dest, info)
        if (reviews is not None and "mask_digest" in reviews.columns and ident in reviews.index
                and reviews.at[ident, "mask_digest"] == row["mask_digest"]):
            row.update(status=reviews.at[ident,"status"], review_notes=reviews.at[ident,"review_notes"])
        else:
            row.update(status="unreviewed", review_notes="")
        for col in METRICS:
            row.update({col+"_"+key:value for key,value in metric_stats(table[col]).items()})
        rows.append(row)
    all_fibers = pd.concat(tables, ignore_index=True)
    summary = pd.DataFrame(rows)
    summary[REVIEW_COLUMNS].to_csv(review_path,index=False)
    all_fibers.to_csv(output/"fibers.csv",index=False)
    summary.to_csv(output/"sections.csv",index=False)

    # Shared linear bins with a separate overflow bin ensure the tail remains visible.
    bins = {}
    for col in METRICS:
        high = max(1, float(all_fibers[col].quantile(settings("figures")["histogram_quantile"]))) if len(all_fibers) else 1
        bins[col] = np.linspace(0, high, settings("figures")["histogram_bins"] + 1)
    for row, table in zip(rows, tables):
        fig, axes = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
        for ax, (col, title) in zip(axes, METRICS.items()):
            values = table[col]
            bounds = bins[col]
            step = bounds[1]-bounds[0]
            counts, _ = np.histogram(values[values<bounds[-1]], bins=bounds)
            ax.bar(bounds[:-1], counts, step*.96, align="edge", color="#217878")
            overflow = int((values>=bounds[-1]).sum())
            ax.bar(bounds[-1], overflow, step*.96, align="edge",color="#a76428")
            ax.set(xlabel=title, ylabel="Fiber profiles")
            subtitle = "No eligible profiles"
            if len(values):
                median, q25, q75 = (row[col+"_"+k] for k in ("median","q25","q75"))
                ax.axvline(median, color="#26343b",lw=1,ls="--")
                subtitle = f"Median {median:,.1f}   |   middle 50% {q25:,.1f}–{q75:,.1f}"
            ax.set_title(subtitle, fontsize=10)
            ax.text(.98,.94,f"Tail ≥ {bounds[-1]:,.1f}: {overflow}", transform=ax.transAxes,
                    ha="right",va="top", fontsize=8)
        fig.suptitle(f"{short_id(row['image_id'])}    |    n = {len(table):,}    |    {row['status']}")
        fig.savefig(output/"images"/row["image_id"]/"distributions.png",dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(11, max(4, .44*len(rows)+1.4)),
                             sharey=True,layout="constrained")
    for ax, (col,title) in zip(axes, METRICS.items()):
        for i,row in enumerate(rows):
            cv = row[col+"_cv_pct"]
            if np.isfinite(cv):
                color = "#b55b24" if row["status"]=="flagged" else "#216d77"
                ax.plot(cv,i,"o",color=color)
                ax.annotate(f"{cv:.1f}", (cv,i),xytext=(7,0),textcoords="offset points",va="center",fontsize=8)
            else:
                ax.text(.02,i,"unavailable",transform=ax.get_yaxis_transform(),fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Coefficient of variation (%)")
        ax.grid(axis="x",alpha=.22)
        max_cv = summary[col+"_cv_pct"].max()
        ax.set_xlim(0, max(10, max_cv*1.22) if np.isfinite(max_cv) else 10)
    axes[0].set_yticks(range(len(rows)),[short_id(r["image_id"])+(" *" if r["status"]=="flagged" else "") for r in rows])
    axes[0].invert_yaxis()
    fig.suptitle("Within-section fiber size variability"+("   |   * flagged on visual review" if (summary.status=="flagged").any() else ""))
    fig.savefig(output/"variability.png",dpi=170)
    plt.close(fig)
    overview = None
    if "admitted_by_dark_rule" in all_fibers.columns:
        overview = cohort_overview(summary, all_fibers, output)
        section_boxplots(rows, tables, output)
    write_report(rows,output,overview,methods=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", nargs="?", type=Path,help="Processed directory containing stain folders")
    parser.add_argument("output_dir", nargs="?", type=Path,help="Separate destination for masks, figures and tables")
    parser.add_argument("--jobs",type=int,help="Number of section images processed concurrently")
    parser.add_argument("--adjudications",type=Path,help="Visual decisions covering the largest and any additional reviewed candidates (defaults to adjudications.csv in the output directory when present)")
    parser.add_argument("--report-only",action="store_true",help="Rebuild plots and tables using existing measurements and review.csv")
    args = parse_args(parser)
    args.input_dir = args.input_dir or study_path("processed")
    args.output_dir = args.output_dir or study_path("analysis")
    if args.jobs is None:
        args.jobs = settings("runtime")["jobs"]
    images = fast_myo_images(args.input_dir)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    input_dir = args.input_dir.resolve()
    output = args.output_dir.resolve()
    if output == input_dir or output.is_relative_to(input_dir):
        parser.error("Choose an output directory outside the processed input tree")
    output.mkdir(parents=True,exist_ok=True)
    if not args.report_only:
        review_file = args.adjudications or output/"adjudications.csv"
        decisions = {}
        if args.adjudications is not None or review_file.exists():
            decisions = dict(tuple(pd.read_csv(review_file).groupby("image_id")))
            if set(decisions) != {image_id(p) for p in images}:
                raise ValueError("Adjudications must cover the input section identifiers")
        jobs = [(p,output,decisions.get(image_id(p))) for p in images]
        if args.jobs == 1:
            for job in jobs:
                analyze_image(job)
        else:
            with ProcessPoolExecutor(max_workers=args.jobs, **pool_config()) as pool:
                list(pool.map(analyze_image,jobs))
        if decisions and review_file.resolve() != (output/"adjudications.csv").resolve():
            pd.concat(decisions.values(),ignore_index=True).to_csv(output/"adjudications.csv",index=False)
    summary_reports(images,output)


if __name__ == "__main__":
    main()
