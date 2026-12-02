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
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
import tifffile


LEVEL = 2
TILE = 1024
REASONS = {1: "crop edge", 2: "insufficient resolved area", 3: "elongated",
           4: "irregular or disrupted outline", 5: "weak boundary evidence",
           6: "heterogeneous non-fiber or merged profile", 7: "faint background or debris",
           12: "outer tissue layer"}
REVIEW_REASONS = {8: "merged profiles on visual review", 9: "fold or disrupted tissue on visual review",
                  10: "longitudinal profile on visual review", 11: "non-muscle tissue on visual review",
                  13: "incomplete or mistraced outline on visual review"}
FIBER_COLUMNS = ["image_id", "label", "centroid_x_level0_px", "centroid_y_level0_px",
                 "area_um2", "min_feret_um", "interior_green_median", "admitted_by_dark_rule"]
SLIDES = {"C1": ("Control", "#95c8e8"), "C2": ("Control", "#4189bb"), "C3": ("Control", "#205480"),
          "P1": ("Patient", "#ffd099"), "P2": ("Patient", "#f7a256"), "P3": ("Patient", "#db712c"),
          "P10": ("Patient", "#ab461b")}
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
        pixels = ET.fromstring(tif.ome_metadata).find(".//{*}Pixels")
        scales = []
        factors = []
        for axis, dim in (("X", 1), ("Y", 0)):
            unit = pixels.get(f"PhysicalSize{axis}Unit", "µm")
            convert = {"µm": 1, "um": 1, "nm": 0.001, "mm": 1000}.get(unit)
            if convert is None or pixels.get(f"PhysicalSize{axis}") is None:
                raise ValueError(f"Missing or unsupported {axis} calibration in {path}")
            # The crop writer subsamples every second pixel, including for odd dimensions.
            factor = 2 ** level
            if math.ceil(series.shape[dim] / factor) != series.levels[level].shape[dim]:
                raise ValueError(f"Unexpected pyramid geometry in {path}")
            factors.append(factor)
            scales.append(float(pixels.get(f"PhysicalSize{axis}")) * convert * factor)
        if not np.all(np.isfinite(scales)) or min(scales) <= 0:
            raise ValueError(f"Invalid physical pixel sizes in {path}")
        return series.levels[level].asarray(maxworkers=4), scales, factors


def ellipse(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def field_features(rgb, mpp, green_limit):
    """Estimate the stained tissue support, septa, seed strength and dark texture."""
    green = cv2.GaussianBlur(rgb[:, :, 1], (0, 0), 1.45 / mpp).astype(np.float32)
    red = cv2.GaussianBlur(rgb[:, :, 0], (0, 0), 1.15 / mpp).astype(np.float32)
    support = ((green < green_limit) & (red - green > 10)).astype(np.uint8)
    support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, ellipse(max(1, round(1.5 / mpp))))
    support &= cv2.medianBlur(rgb[:, :, 1], 3) < green_limit + 10

    # A bright septum has darker neighbors on opposing sides in at least one direction.
    ridge = np.zeros_like(green)
    pad = math.ceil(5 / mpp)
    padded = np.pad(green, pad, mode="reflect")
    height, width = green.shape
    for radius in (2.5, 5):
        for angle in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            dx = round(radius * np.cos(angle) / mpp)
            dy = round(radius * np.sin(angle) / mpp)
            left = padded[pad+dy:pad+dy+height, pad+dx:pad+dx+width]
            right = padded[pad-dy:pad-dy+height, pad-dx:pad-dx+width]
            np.maximum(ridge, green - np.maximum(left, right), out=ridge)
    baseline = cv2.GaussianBlur(green, (0, 0), 9 / mpp)
    ridge = np.maximum(ridge, (green - baseline) * 0.65)
    # Intensity steps also separate brown and pale profiles with little bright septum.
    blue = cv2.GaussianBlur(rgb[:, :, 2], (0, 0), 1.8 / mpp)
    step = cv2.Canny(blue, 22*mpp, 44*mpp, L2gradient=True)
    barriers = ((ridge > 13) | (step > 0)).astype(np.uint8)
    barriers = cv2.morphologyEx(barriers, cv2.MORPH_CLOSE, ellipse(max(1, round(1.5 / mpp))))
    interior = support & (1 - barriers)
    distance = cv2.distanceTransform(interior, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * mpp
    np.minimum(distance, 65, out=distance)
    distance = cv2.GaussianBlur(distance, (0, 0), 1 / mpp)
    peaks = h_maxima(distance, 2.8) & (distance >= 2.6)
    energy = np.clip(96 + 2.6 * ridge + 28*(step > 0) - 2 * distance, 0, 255).astype(np.uint8)
    # A supported boundary is adjacent to a septum or the unstained exterior.
    strong_step = cv2.Canny(blue, 32*mpp, 65*mpp, L2gradient=True)
    evidence = cv2.dilate(((ridge > 13) | (strong_step > 0) | (support == 0)).astype(np.uint8),
                          ellipse(max(1, round(1.7 / mpp))))
    pits = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, ellipse(max(1, round(3 / mpp))))
    dark = (pits > 14).astype(np.uint8)
    return support, energy, peaks, evidence, dark


def segment(rgb, scales, tile_size=TILE, green_limit=None):
    mpp = math.sqrt(scales[0] * scales[1])
    halo = math.ceil(80 / mpp)
    h, w = rgb.shape[:2]
    if green_limit is None:
        green_limit = np.clip(np.quantile(rgb[::16,::16,1], .95) - 42, 170, 192)
    arrays = [np.empty((h, w), np.uint8) for _ in range(5)]
    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            y1, x1 = min(h, y + tile_size), min(w, x + tile_size)
            top, left = max(0, y - halo), max(0, x - halo)
            patch = rgb[top:min(h, y1+halo), left:min(w, x1+halo)]
            features = field_features(patch, mpp, green_limit)
            for dest, feature in zip(arrays, features):
                dest[y:y1, x:x1] = feature[y-top:y1-top, x-left:x1-left]
    support, energy, peaks, evidence, dark = arrays
    _, seeds = cv2.connectedComponents(peaks, connectivity=8)
    # A single flood across assembled tile interiors gives each crossing fiber one ID.
    labels = watershed(energy, seeds, mask=support, connectivity=1)
    labels = merge_weak_interfaces(labels, evidence, rgb)
    return labels, evidence, dark


def merge_weak_interfaces(labels, evidence, rgb):
    """Rejoin adjacent basins that share color and lack a supported dividing edge."""
    n = int(labels.max()) + 1
    counts = np.bincount(labels.ravel(), minlength=n)
    means = [np.bincount(labels.ravel(), weights=rgb[:,:,k].ravel(), minlength=n) /
             np.maximum(counts,1) for k in (1,2)]
    pair_chunks, supported = [], []
    perimeter = np.zeros(n, dtype=np.int64)
    for y in range(0, labels.shape[0], 256):
        tile = labels[y:y+256]
        ev = evidence[y:y+256]
        lower = labels[y+1:y+257]
        next_ev = evidence[y+1:y+257]
        for a,b,ea,eb in [(tile[:,:-1],tile[:,1:],ev[:,:-1],ev[:,1:]),
                            (tile[:len(lower)], lower, ev[:len(lower)], next_ev)]:
            changes = a != b
            perimeter += np.bincount(a[changes],minlength=n) + np.bincount(b[changes],minlength=n)
            seam = changes & (a > 0) & (b > 0)
            left, right = a[seam], b[seam]
            pairs = np.minimum(left,right).astype(np.int64)*n + np.maximum(left,right)
            pair_chunks.append(pairs)
            supported.append(np.maximum(ea[seam],eb[seam]))
    keys, inverse, lengths = np.unique(np.concatenate(pair_chunks), return_inverse=True, return_counts=True)
    fractions = np.bincount(inverse,weights=np.concatenate(supported), minlength=len(keys)) / lengths
    left, right = np.divmod(keys,n)
    smaller_perimeter = np.minimum(perimeter[left],perimeter[right])
    # Short contacts across a gap in a septum can otherwise chain entire groups of fibers.
    eligible = (lengths >= 5) & (lengths >= .24*smaller_perimeter) & (fractions < 0.66)
    for mean, limit in zip(means, (17,22)):
        eligible &= np.abs(mean[left]-mean[right]) < limit
    enclosed = lengths > .84*smaller_perimeter
    eligible |= enclosed & (np.abs(means[1][left]-means[1][right])<35)
    roots = np.arange(n, dtype=labels.dtype)
    def root(k):
        while roots[k] != k:
            roots[k] = roots[roots[k]]
            k = roots[k]
        return k
    for i in np.flatnonzero(eligible)[np.argsort(fractions[eligible])]:
        r1, r2 = root(left[i]), root(right[i])
        roots[max(r1,r2)] = min(r1,r2)
    for k in range(1,n):
        roots[k] = root(k)
    return roots[labels]


def physical_geometry(region, sx, sy):
    """Pixel-footprint convex hull and true minimum support-line width in physical units."""
    contour = max(cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                  key=cv2.contourArea)
    centers = cv2.convexHull(contour).reshape(-1, 2)
    corners = centers[:, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    hull = cv2.convexHull((corners.reshape(-1, 2) * [sx, sy]).astype(np.float32)).reshape(-1, 2)
    edges = np.roll(hull, -1, axis=0) - hull
    normals = edges[:, ::-1] * [-1, 1] / np.linalg.norm(edges, axis=1)[:, None]
    widths = np.ptp(hull @ normals.T, axis=0)
    return float(widths.min()), cv2.contourArea(hull), hull


def outer_layer(labels, plausible, scales, rgb=None):
    """Find profiles facing external fragment contours, without peeling a second layer."""
    # Work at approximately 2 µm resolution. Join narrow septa before tracing the
    # external contours so the outline cannot follow a vessel or interior gap.
    step = max(1, round(2 / math.sqrt(np.prod(scales))))
    sampled = labels[::step, ::step]
    tissue = plausible[sampled].astype(np.uint8)
    if not tissue.any():
        return np.empty(0, dtype=np.int32)
    pitch = step * math.sqrt(np.prod(scales))
    radius = max(1, round(18 / pitch))
    support = tissue
    if rgb is not None:
        # Pale connective tissue belongs to the specimen envelope even when
        # it contains no fiber candidates. Estimate glass color at the crop border.
        green = rgb[::step, ::step, 1]
        border = np.concatenate((green[0], green[-1], green[:,0], green[:,-1]))
        glass = float(np.percentile(border, 75))
        stain = (green < glass-32).astype(np.uint8)
        stain = cv2.morphologyEx(stain, cv2.MORPH_OPEN, ellipse(max(1, round(4/pitch))))
        support = tissue | stain
    envelope = cv2.morphologyEx(support, cv2.MORPH_CLOSE, ellipse(radius))
    contours, _ = cv2.findContours(envelope, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    _, fragments = cv2.connectedComponents(envelope)
    boxes = ndi.find_objects(fragments)
    edge_ids = set()
    for contour in contours:
        x, y = contour[:,0].T
        fragment = fragments[y[0],x[0]]
        box = boxes[fragment-1]
        seed = (fragments[box] == fragment) & (tissue[box] > 0)
        if not seed.any():
            continue
        # Assign an exterior contour only to profiles in its own fragment.
        nearest = ndi.distance_transform_edt(~seed, sampling=scales[::-1],
                                             return_distances=False, return_indices=True)
        yy, xx = nearest[:, y-box[0].start, x-box[1].start]
        edge_ids.update(np.unique(sampled[box][yy,xx]).tolist())
    return np.array(sorted(edge_ids), dtype=int)


def measure(labels, evidence, dark, scales, factors, ident, rgb=None, exclude_tissue_edge=True):
    sx, sy = scales
    h, w = labels.shape
    slices = ndi.find_objects(labels)
    keep = np.zeros(len(slices) + 1, np.uint32)
    rejected = np.zeros(len(slices) + 1, np.uint8)
    centers = np.full(len(keep), np.nan)
    relaxed_rim = np.zeros(len(keep), dtype=bool)
    plausible = np.zeros(len(keep), dtype=bool)
    geometry = {}
    inner_kernel = ellipse(max(1,round(2 / math.sqrt(sx*sy))))
    if rgb is not None:
        # Compare staining within the profile, suppressing scanner grain and its bright rim.
        rgb = cv2.GaussianBlur(rgb, (0, 0), 1.5 / math.sqrt(sx*sy))
        bright_rim = cv2.dilate(rgb[:,:,1],ellipse(max(1, round(2.7 / math.sqrt(sx*sy)))))
    for index, box in enumerate(slices, 1):
        if box is None:
            continue
        ys, xs = box
        region = (labels[box] == index).astype(np.uint8)
        size = cv2.countNonZero(region)
        area = size * sx * sy
        if ys.start == 0 or xs.start == 0 or ys.stop == h or xs.stop == w:
            rejected[index] = 1
            plausible[index] = area >= 18
            continue
        if area < 18:
            rejected[index] = 2
            continue
        feret, hull_area, hull = physical_geometry(region, sx, sy)
        moment = cv2.moments(region, binaryImage=True)
        _, sides, _ = cv2.minAreaRect(hull)
        aspect = max(sides) / max(min(sides), 1e-6)
        boundary = region - cv2.erode(region, np.ones((3, 3), np.uint8),
                                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
        coverage = cv2.mean(evidence[box], mask=boundary)[0]
        dark_fraction = cv2.mean(dark[box], mask=region)[0]
        faint = weak_rim = False
        heterogeneous = dark_fraction > .14
        if rgb is not None:
            interior = cv2.erode(region,inner_kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
            if not interior.any():
                interior = region
            mean, sd = cv2.meanStdDev(rgb[box],mask=interior)
            center = np.median(rgb[box][:,:,1][interior.astype(bool)])
            centers[index] = center
            rim_difference = bright_rim[box][boundary.astype(bool)] - float(center)
            median_rim = np.median(rim_difference)
            bright_fraction = np.mean(rim_difference > 8)
            # A bright, continuous perimeter can surround a uniformly dark, small fiber.
            clear_rim = median_rim >= 48 and bright_fraction >= .92 and sd[1,0] < 32
            relaxed_rim[index] = median_rim >= 42 and bright_fraction >= .88 and sd[1,0] < 32
            weak_rim = median_rim < 35 and bright_fraction < .95 and area/hull_area < .86
            faint = mean[1,0] > 170 and mean[0,0]-mean[1,0] < 21
            dark_fraction = cv2.mean(dark[box],mask=interior)[0]
            heterogeneous = (sd[1,0] > 27 or (sd[1,0] > 19 and dark_fraction > .025)
                             or (dark_fraction > .14 and sd[1,0] > 13)) and not clear_rim
        if aspect > 3.5:
            reason = 3
        elif area / hull_area < 0.74:
            reason = 4
        elif coverage < 0.65 or weak_rim:
            reason = 5
        elif heterogeneous:
            reason = 6
        elif faint:
            reason = 7
        else:
            reason = 0
        rejected[index] = reason
        plausible[index] = reason in (0, 5, 6)
        if reason and not (reason == 6 and relaxed_rim[index] and not faint):
            continue
        x = (xs.start + moment["m10"]/size + 0.5) * factors[0]
        y = (ys.start + moment["m01"]/size + 0.5) * factors[1]
        geometry[index] = (x, y, area, feret)
    cutoff = float(np.nanquantile(centers, .25)) if np.isfinite(centers).any() else np.nan
    rescued = (rejected == 6) & relaxed_rim & (centers <= cutoff)
    fibers = []
    if exclude_tissue_edge:
        edge_ids = outer_layer(labels, plausible, scales, rgb)
        eligible = np.fromiter(geometry, dtype=int)
        edge_ids = np.intersect1d(edge_ids, eligible[(rejected[eligible] == 0) | rescued[eligible]])
        rejected[edge_ids] = 12
    for index, values in geometry.items():
        if rejected[index] == 6 and rescued[index]:
            rejected[index] = 0
        if rejected[index]:
            continue
        label = len(fibers) + 1
        keep[index] = label
        fibers.append((ident, label, *values, centers[index], bool(rescued[index])))
    counts = {name: int((rejected == i).sum()) for i, name in REASONS.items()}
    table = pd.DataFrame(fibers, columns=FIBER_COLUMNS)
    table.attrs["dark_cutoff"] = cutoff if np.isfinite(cutoff) else None
    return keep[labels], rejected[labels], table, counts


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
    h, w = rgb.shape[:2]
    side = min(h, w, max(48, round(275 / math.sqrt(np.prod(scales)))))
    candidates = []
    for y in range(0, h-side+1, max(1, side//2)):
        for x in range(0, w-side+1, max(1, side//2)):
            patch = rgb[y:y+side:5, x:x+side:5].astype(np.int16)
            green = patch[:, :, 1]
            tissue = (green < 205) & (patch[:, :, 0] - green > 7)
            if tissue.mean() > 0.60:
                candidates.append((float(np.median(green[tissue])), x, y))
    if not candidates:
        return [(w//2-side//2, h//2-side//2, side)]
    values = np.array([v[0] for v in candidates])
    chosen = []
    for quantile in (0.18, 0.50, 0.82, 0.65):
        target = np.quantile(values, quantile)
        for _, x, y in sorted(candidates, key=lambda v: abs(v[0]-target)):
            if all(math.hypot(x-a, y-b) > 1.5*side for a,b,_ in chosen):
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
    largest = fibers.sort_values("area_um2", ascending=False, kind="stable").head(8).copy()
    largest["rank"] = np.arange(1,len(largest)+1)
    largest.to_csv(dest/"largest_candidates.csv",index=False)
    bounds = ndi.find_objects(accepted)
    panel = Image.new("RGB", (4*245, 2*265+25), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((5, 3), short_id(ident) + "   |   eight largest automatic candidates, before visual review",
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
    cv2.setNumThreads(1)
    ident = image_id(path)
    print(f"Segmenting {short_id(ident)}", flush=True)
    rgb, scales, factors = read_level(path, LEVEL)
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
                             compressionargs={"level": 2}, metadata=meta, maxworkers=2)
        windows = image_views(rgb, accepted, excluded, scales, ident, tmp)
        fibers.to_csv(tmp/"measurements.csv", index=False)
        info = {"image_id":ident, "input":str(path), "stain":"Fast Myo", "level":LEVEL,
                "pixel_size_xy_um":scales, "downsample_xy":factors, "shape_yx":list(accepted.shape),
                "review_windows_xy_size":windows, "excluded_counts":counts,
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
    order = {slide:i for i,slide in enumerate(SLIDES)}
    grouped = sorted(zip(rows,tables), key=lambda item:(order.get(item[0]["specimen"],len(order)), item[0]["image_id"]))
    ticks = [f'{row["cohort"]} {row["specimen"]}\n{row["image_id"].rsplit("__", 1)[1]}\nn={len(table):,}'
             for row, table in grouped]
    for col, metric in METRICS.items():
        fig, ax = plt.subplots(figsize=(max(7, 1.05*len(grouped)+1), 6), layout="constrained")
        for i, (row, table) in enumerate(grouped):
            color = SLIDES.get(row["specimen"], ("Unassigned", "#aaaaaa"))[1]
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


def write_report(rows, output, overview=None):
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
        html += """<p>Each box shows the middle 50% of a section’s measurements. The line marks the median.
Whiskers extend to observations within 1.5 interquartile ranges of the box. Dots show more extreme profiles.
Area is shown on a logarithmic axis. Blue shades identify control slides and orange shades identify patient slides.</p>
<p>Dark-rule counts are final measured profiles admitted by the relaxed texture check. Darkness uses the
lowest quarter of interior green intensity within a section. Tissue-edge counts are otherwise eligible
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
The coefficient of variation is 100 × sample standard deviation / mean. Visual review samples four fields per
section. Automated outlines can miss fibers, split them, merge neighbors, or include connective tissue.</p>
<p><a href="sections.csv">Section summaries</a> · <a href="fibers.csv">All fiber measurements</a> ·
<a href="review.csv">Visual review notes</a></p>
<a href="variability.png"><img class="mainplot" src="variability.png" alt="Within-section size variability"></a>
"""
    if any(row["n_candidates_reviewed"] for row in rows) and (output/"adjudications.csv").is_file():
        html += ('<p>The eight largest automatic candidates in every section were reviewed individually. '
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
    tables, rows = [], []
    review_path = output/"review.csv"
    reviews = pd.read_csv(review_path, keep_default_na=False).set_index("image_id") if review_path.exists() else None
    for path in images:
        ident = image_id(path)
        dest = output/"images"/ident
        table = pd.read_csv(dest/"measurements.csv")
        tables.append(table)
        info = json.loads((dest/"section.json").read_text())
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
            row.update(specimen=specimen, cohort=SLIDES.get(specimen, ("Unassigned", None))[0],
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
        high = max(1, float(all_fibers[col].quantile(.995))) if len(all_fibers) else 1
        bins[col] = np.linspace(0, high, 41)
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
    write_report(rows,output,overview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir",type=Path,help="Processed directory containing stain folders")
    parser.add_argument("output_dir",type=Path,help="Separate destination for masks, figures and tables")
    parser.add_argument("--jobs",type=int,default=1,help="Number of section images processed concurrently")
    parser.add_argument("--adjudications",type=Path,help="Visual decisions covering the eight largest and any additional reviewed candidates (defaults to adjudications.csv in the output directory when present)")
    parser.add_argument("--report-only",action="store_true",help="Rebuild plots and tables using existing measurements and review.csv")
    args = parser.parse_args()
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
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(analyze_image,jobs))
        if decisions and review_file.resolve() != (output/"adjudications.csv").resolve():
            pd.concat(decisions.values(),ignore_index=True).to_csv(output/"adjudications.csv",index=False)
    summary_reports(images,output)


if __name__ == "__main__":
    main()
