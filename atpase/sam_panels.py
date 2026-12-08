"""V2 display-level overlays and native candidate galleries for both stains."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import tifffile

from atpase.analysis import METRICS, boundaries, image_id, image_views, read_level, short_id
from atpase.config import settings
from atpase.native import populate, read_window, write_json
from atpase.sam_analysis import folder
from experiments.cellpose_fields import digest


PANEL_FILES = ("overview_full.jpg", "overview.jpg", "fields.jpg", "largest.jpg", "smallest.jpg",
               "distributions.png", "review_targets.csv")


def read_mask(path):
    return tifffile.imread(path, maxworkers=settings("runtime")["mask_workers"])


def gallery(path, mask, boxes, rows, title, dest):
    side = 154
    canvas = Image.new("RGB", (max(len(rows), 1) * side, 2 * side + 50), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 3), f"{title}  |  upper: source   lower: automatic outline", fill="black")
    with tifffile.TiffFile(path) as tif, path.open("rb") as stream:
        page = tif.pages[0]
        for i, row in enumerate(rows.itertuples()):
            ys, xs = boxes[row.label - 1]
            span = max(xs.stop - xs.start, ys.stop - ys.start)
            span = min(*mask.shape, span * 2 + 8)
            x = max(0, min(mask.shape[1] - span, (xs.start + xs.stop - span) // 2))
            y = max(0, min(mask.shape[0] - span, (ys.start + ys.stop - span) // 2))
            rgb = read_window(page, stream, x, y, span, span)
            outline = boundaries(mask[y:y+span, x:x+span] == row.label)
            raw = Image.fromarray(rgb).resize((side, side), Image.Resampling.LANCZOS)
            canvas.paste(raw, (i * side, 48))
            # Draw after resizing so thin native outlines survive reduction.
            edge = Image.fromarray(outline * 255).resize((side, side), Image.Resampling.BOX)
            raw.paste((0, 255, 235), mask=edge.point(lambda v: 255 if v else 0))
            canvas.paste(raw, (i * side, 48 + side))
            draw.text((i * side + 3, 26), f"{i+1}. #{row.label}  {row.area_um2:.0f} µm²", fill="black")
    canvas.save(dest, quality=94, subsampling=0)


def distributions(table, title, dest):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for ax, (metric, label) in zip(axes, METRICS.items()):
        ax.hist(table[metric], bins="sturges", color="#217784")
        ax.set(xlabel=label, ylabel="Automatic profiles")
    fig.suptitle(title)
    fig.savefig(dest, dpi=135)
    plt.close(fig)


def make_panels(dest, path, stain):
    auto = json.loads((dest / "section.json").read_text())
    level = settings("sam_publication")["display_level"]
    signature = {"automatic": auto["sha256"], "level": level, "review": settings("review")}
    with populate(dest / "panels") as stage:
        if stage is None:
            saved = json.loads((dest / "panels" / "panels.json").read_text())
            if saved["signature"] != signature:
                raise ValueError(f"Display settings differ from existing review panels: {dest}")
            return
        rgb, scales, (rx, ry) = read_level(path, level)
        mask = read_mask(dest / "fibers.ome.tif")
        labels = mask[::ry, ::rx]
        excluded = read_mask(dest / "excluded.ome.tif")[::ry, ::rx].copy()
        if rgb.shape[:2] != labels.shape or excluded.shape != labels.shape:
            raise ValueError(f"Display and native mask sampling grids differ: {path}")
        ident = image_id(path)
        windows = image_views(rgb, labels, excluded, scales, ident, stage)
        native_windows = [[x * rx, y * ry, size * rx, size * ry] for x, y, size in windows]
        table = pd.read_csv(dest / "measurements.csv")
        scopes = {}
        for i, (x, y, w, h) in enumerate(native_windows, 1):
            in_field = (table.centroid_x_level0_px.between(x, x+w, inclusive="left") &
                        table.centroid_y_level0_px.between(y, y+h, inclusive="left"))
            for k in table.label[in_field]:
                scopes.setdefault(k, []).append(f"field_{i}")
        count = settings("review")["largest_candidates"]
        boxes = ndi.find_objects(mask)
        for name in ("largest", "smallest"):
            ranked = table.sort_values(["area_um2", "label"], ascending=[name == "smallest", True]).head(count)
            gallery(path, mask, boxes, ranked, f"{short_id(ident)} · {name}", stage / f"{name}.jpg")
            for rank, k in enumerate(ranked.label, 1):
                scopes.setdefault(k, []).append(f"{name}_{rank}")
        selected = table[table.label.isin(scopes)].copy()
        selected["selection"] = [" ".join(scopes[k]) for k in selected.label]
        selected.to_csv(stage / "review_targets.csv", index=False)
        distributions(table, f"{stain} · {short_id(ident)}", stage / "distributions.png")
        with Image.open(stage / "overview_full.jpg") as preview:
            size = preview.size
        write_json(stage / "panels.json", {
            "signature": signature, "windows_xywh_level0": native_windows, "display_stride_xy": [rx, ry],
            "preview_size_wh": size, "header_px": 62,
            "sha256": {name: digest(stage / name) for name in PANEL_FILES},
        })


def previews(root, crops):
    for stain, path in crops:
        make_panels(folder(root, stain, path), path, stain)
