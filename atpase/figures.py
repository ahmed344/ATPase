"""Section maps and descriptive figures for the Fast Myo typing results."""


import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, PercentFormatter
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atpase.config import settings
from atpase.analysis import METRICS, short_id


TYPES = ("type_1", "type_2", "unresolved")
TITLES = {"type_1": "Type 1 · light", "type_2": "Type 2 · dark", "unresolved": "Unresolved"}
COLORS = {"type_1": (0, 222, 231), "type_2": (255, 139, 20), "unresolved": (184, 132, 255)}
EXCLUDED = (109, 124, 135)
PALETTE = np.array([(0, 0, 0), *COLORS.values(), EXCLUDED], dtype=np.uint8)
ATLAS = "all_sections.jpg"
COUNT_PLOT = "fiber_type_counts.png"
SIZE_PLOT = "fiber_type_morphology.png"
REASON_PLOT = "unresolved_reasons.png"


def type_codes(table):
    if not table.fiber_type.isin(TYPES).all():
        raise ValueError("Unexpected fiber type in saved results")
    codes = np.zeros(len(table)+1, dtype=np.uint8)
    for code, call in enumerate(TYPES, 1):
        codes[table.loc[table.fiber_type == call, "label"].to_numpy(dtype=int)] = code
    return codes


def inner_edges(labels):
    edges = np.zeros(labels.shape, bool)
    dx = labels[:, 1:] != labels[:, :-1]
    dy = labels[1:] != labels[:-1]
    edges[:, 1:] |= dx
    edges[:, :-1] |= dx
    edges[1:] |= dy
    edges[:-1] |= dy
    return edges & (labels > 0)


def type_outlines(rgb, labels, codes, rejected=None):
    overlay = rgb.copy()
    if rejected is not None:
        overlay[inner_edges(rejected)] = EXCLUDED
    edges = inner_edges(labels)
    overlay[edges] = PALETTE[codes[labels[edges]]]
    return overlay


def font(size, bold=False):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / face), size)


def legend(draw, x, y, size):
    face = font(size)
    for label, color in [*((TITLES[t], COLORS[t]) for t in TYPES), ("Excluded", EXCLUDED)]:
        draw.rectangle((x, y+3, x+size, y+size+2), fill=color, outline="#45545c")
        x += size+7
        draw.text((x, y), label, font=face, fill="#23343e")
        x += round(draw.textlength(label, font=face)) + size


def mark_fields(draw, windows, n_review, sx, sy, header, size):
    face = font(size, bold=True)
    for i, (x, y, side) in enumerate(windows):
        box = (round(x*sx), round(y*sy)+header, round((x+side)*sx)-1, round((y+side)*sy)-1+header)
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        draw.rectangle(box, outline="white", width=2)
        label = str(i+1) if i < n_review else "U"
        draw.text((box[0]+2, box[1]+1), label, font=face, fill="white", stroke_width=1, stroke_fill="black")


def section_overviews(rgb, mask, rejected, codes, windows, n_review, ident, dest):
    dest.mkdir(parents=True, exist_ok=True)
    h, w = mask.shape
    header = 62  # Match the segmentation overview_full image coordinates.
    full = Image.new("RGB", (max(w, 800), h+header), "white")
    for top in range(0, h, 384):
        bottom = min(h, top+384)
        start, stop = max(0, top-1), min(h, bottom+1)
        strip = type_outlines(rgb[start:stop], mask[start:stop], codes, rejected[start:stop])
        full.paste(Image.fromarray(strip[top-start:bottom-start]), (0, top+header))
    draw = ImageDraw.Draw(full)
    draw.text((12, 3), short_id(ident) + "   |   Fast Myo fiber types", font=font(23, True), fill="#1e303b")
    legend(draw, 12, 33, 18)
    mark_fields(draw, windows, n_review, 1, 1, header, 24)
    full.save(dest / "overview_full.jpg", quality=94, subsampling=0)
    del draw, full

    # An area-weighted tint keeps small fibers visible on a whole-section thumbnail.
    ratio = min(1, 960 / max(h, w))
    ow, oh = max(1, round(w*ratio)), max(1, round(h*ratio))
    raw = cv2.resize(rgb, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32)
    view = raw.copy()
    classes = codes[mask]
    classes[(rejected > 0) & (mask == 0)] = 4
    for code, color in enumerate(PALETTE[1:], 1):
        occupancy = cv2.resize((classes == code).astype(np.uint8)*255, (ow, oh), interpolation=cv2.INTER_AREA)
        alpha = (0.66 / 255) * occupancy[:, :, None]
        view += alpha * (color - raw)
    preview = Image.fromarray(view.clip(0, 255).astype(np.uint8))
    mark_fields(ImageDraw.Draw(preview), windows, n_review, ow/w, oh/h, 0, 13)
    preview.save(dest / "overview.jpg", quality=92, subsampling=0)


def section_atlas(order, counts, output):
    width, margin, gap = 1840, 40, 18
    groups = np.array_split(order, max(1, math.ceil(len(order)/5)))
    row_h = 405
    atlas = Image.new("RGB", (width, 130+len(groups)*row_h+12), "white")
    draw = ImageDraw.Draw(atlas)
    draw.text((margin, 13), "Fast Myo fiber types", font=font(41, True), fill="#152d39")
    n = int(counts.sum().sum())
    draw.text((margin, 70), f"{len(order)} sections   ·   {n:,} accepted profiles",
              font=font(23), fill="#344b55")
    legend(draw, 860, 64, 23)
    for row, group in enumerate(groups):
        tile_w = (width-2*margin-(len(group)-1)*gap)//len(group)
        for col, ident in enumerate(group):
            x, y = margin+col*(tile_w+gap), 122+row*row_h
            draw.text((x, y), short_id(ident), font=font(21, True), fill="#213744")
            total = int(counts.loc[ident].sum())
            text = f"n = {total:,}"
            if total:
                text += f"   ·   {100*counts.at[ident, 'unresolved']/total:.1f}% unresolved"
            draw.text((x, y+31), text, font=font(17), fill="#344b55")
            with Image.open(output / "images" / ident / "overview.jpg") as thumb:
                thumb.thumbnail((tile_w, row_h-69), Image.Resampling.LANCZOS)
                atlas.paste(thumb, (x+(tile_w-thumb.width)//2, y+57))
    atlas.save(output / ATLAS, quality=93, subsampling=0)


def result_figures(summary, fibers, output):
    slide_order = {slide: i for i, slide in enumerate(settings("specimens"))}
    order = sorted(summary.image_id.unique(), key=lambda s: (slide_order.get(s.split()[0], len(settings("specimens"))), s))
    counts = summary.pivot(index="image_id", columns="fiber_type", values="n").loc[order, list(TYPES)]
    section_atlas(order, counts, output)
    names = [short_id(ident) for ident in order]
    y = np.arange(len(order))
    totals = counts.sum(axis=1).to_numpy()
    shares = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)*100
    colors = {k: np.array(v)/255 for k, v in COLORS.items()}
    handles = [Patch(facecolor=colors[k], edgecolor="#45545c", label=TITLES[k]) for k in TYPES]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12.8, max(3.2, 1.8+.42*len(order))), layout="constrained")
    for ax, data, heading in zip(axes, (counts, shares), ("Accepted profiles", "Share of each section")):
        left = np.zeros(len(order))
        for call in TYPES:
            ax.barh(y, data[call], left=left, color=colors[call], height=.66, edgecolor="white", linewidth=.5)
            left += data[call].to_numpy()
        ax.set_title(heading, loc="left")
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    for i, n in enumerate(totals):
        axes[0].annotate(f"{n:,}", (n, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
    axes[0].set_xlim(0, max(1, totals.max())*1.18)
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    axes[1].set_xlim(0, 100)
    axes[1].xaxis.set_major_formatter(PercentFormatter(100))
    fig.suptitle("Fiber type counts by Fast Myo section", fontsize=17, weight="bold")
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output / COUNT_PLOT, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(max(8, len(order)*.96), 8.2), layout="constrained")
    groups = fibers.groupby(["image_id", "fiber_type"], sort=False)
    for ax, (metric, label) in zip(axes, METRICS.items()):
        for i, ident in enumerate(order):
            for offset, call in zip((-.25, 0, .25), TYPES):
                if (ident, call) in groups.groups:
                    values = groups.get_group((ident, call))[metric]
                    ax.boxplot(values, positions=[i+offset], widths=.22, manage_ticks=False, patch_artist=True,
                               boxprops={"facecolor":colors[call], "edgecolor":"#41535c"},
                               medianprops={"color":"#122736", "linewidth":1.35},
                               flierprops={"marker":".", "markersize":2, "alpha":.45,
                                          "markeredgecolor":colors[call]})
        if metric == "area_um2" and len(fibers):
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            label += " · log scale"
        else:
            ax.set_ylim(bottom=0)
        ax.set_ylabel(label)
        ax.set_xlim(-.6, len(order)-.4)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
        for i in range(1, len(order)):
            ax.axvline(i-.5, color="#e1e6e9", linewidth=.6, zorder=0)
    axes[-1].set_xticks(y, [s.replace(" · ", "\n") for s in names], fontsize=8.5)
    fig.suptitle("Fiber morphology by type and section", fontsize=17, weight="bold")
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output / SIZE_PLOT, dpi=160)
    plt.close(fig)

    unresolved = fibers[fibers.fiber_type == "unresolved"]
    reasons = unresolved.groupby(["image_id", "unresolved_reason"]).size().unstack(fill_value=0)
    reasons = reasons.reindex(index=order, fill_value=0)
    reasons = reasons.loc[:, reasons.sum().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(9, max(3.2, 1.7+.42*len(order))), layout="constrained")
    if reasons.shape[1]:
        share = reasons.div(counts.unresolved.replace(0, np.nan), axis=0).fillna(0)*100
        heat = ax.imshow(share, aspect="auto", cmap="Purples", vmin=0, vmax=100)
        for i in range(len(order)):
            for j in range(len(reasons.columns)):
                ax.text(j, i, f"{reasons.iat[i,j]:,}", ha="center", va="center",
                        color="white" if share.iat[i,j] >= 55 else "#242239", fontsize=9)
        ax.set_xticks(range(len(reasons.columns)), [k.replace("_", "\n") for k in reasons.columns])
        ax.set_yticks(y, names)
        fig.colorbar(heat, ax=ax, label="Share of unresolved profiles (%)", shrink=.85)
    else:
        ax.axis("off")
        ax.text(.5, .5, "No unresolved profiles", transform=ax.transAxes, ha="center")
    ax.set_title("Unresolved fiber counts by reason", loc="left", fontsize=16, weight="bold", pad=12)
    fig.savefig(output / REASON_PLOT, dpi=160)
    plt.close(fig)
