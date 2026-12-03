"""Compute tiled boundary features and flood a single watershed over the section."""
from concurrent.futures import ThreadPoolExecutor
import math

import cv2
import numpy as np
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from atpase.config import settings


def ellipse(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def hue_gradient(rgb, mpp):
    """Magnitude of the smoothed blue-minus-red gradient in intensity units per µm."""
    chroma = rgb[:, :, 2].astype(np.float32) - rgb[:, :, 0]
    chroma = cv2.GaussianBlur(chroma, (0, 0), settings("segmentation")["hue_sigma_um"] / mpp)
    dx = cv2.Sobel(chroma, cv2.CV_32F, 1, 0, scale=1 / (8 * mpp))
    dy = cv2.Sobel(chroma, cv2.CV_32F, 0, 1, scale=1 / (8 * mpp))
    return cv2.magnitude(dx, dy)


def field_features(rgb, mpp, green_limit, color_boundaries=False, reference_pitch=None,
                   fine_septa=False, seed_prominence=None, septum_threshold=None, hue_threshold=None):
    """Estimate the stained tissue support, septa, seed strength and dark texture."""
    cfg = settings("segmentation")
    native = settings("native")
    if septum_threshold is None:
        septum_threshold = native["septum_threshold"]
    if hue_threshold is None:
        hue_threshold = native["hue_threshold"]
    green = cv2.GaussianBlur(rgb[:, :, 1], (0, 0), cfg["green_sigma_um"] / mpp).astype(np.float32)
    red = cv2.GaussianBlur(rgb[:, :, 0], (0, 0), cfg["red_sigma_um"] / mpp).astype(np.float32)
    support = ((green < green_limit) & (red - green > cfg["support_red_green"])).astype(np.uint8)
    support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, ellipse(max(1, round(cfg["closing_um"] / mpp))))
    median_radius = 1 if reference_pitch is None else max(1, round(reference_pitch/mpp))
    support &= cv2.medianBlur(rgb[:, :, 1], 2*median_radius+1) < green_limit + cfg["support_green_margin"]

    # A bright septum has darker neighbors on opposing sides in at least one direction.
    ridge_green = (cv2.GaussianBlur(rgb[:,:,1], (0,0), cfg["fine_green_sigma_um"]/mpp).astype(np.float32)
                   if fine_septa else green)
    ridge = np.zeros_like(green)
    pad = math.ceil(max(cfg["ridge_radii_um"]) / mpp)
    padded = np.pad(ridge_green, pad, mode="reflect")
    height, width = green.shape
    for radius in cfg["ridge_radii_um"]:
        for angle in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            dx = round(radius * np.cos(angle) / mpp)
            dy = round(radius * np.sin(angle) / mpp)
            left = padded[pad+dy:pad+dy+height, pad+dx:pad+dx+width]
            right = padded[pad-dy:pad-dy+height, pad-dx:pad-dx+width]
            np.maximum(ridge, ridge_green - np.maximum(left, right), out=ridge)
    baseline = cv2.GaussianBlur(green, (0, 0), cfg["ridge_background_um"] / mpp)
    ridge = np.maximum(ridge, (green - baseline) * cfg["ridge_weight"])
    # Intensity steps also separate brown and pale profiles with little bright septum.
    if fine_septa:
        step = hue_gradient(rgb, mpp) > hue_threshold
        strong_step = step
    elif color_boundaries:
        # A persistent brown/violet transition can separate two fibers. Blue
        # brightness alone also responds to granules and pale intrafiber bands.
        chroma = rgb[:, :, 2].astype(np.int16) - rgb[:, :, 0]
        chroma = cv2.GaussianBlur((chroma + 128).clip(0, 255).astype(np.uint8),
                                  (0, 0), cfg["color_sigma_um"] / mpp)
        step = cv2.Canny(chroma, *(v*mpp for v in cfg["color_canny"]), L2gradient=True)
        # Some adjacent fibers share a hue but have a thin pale septum.
        smooth_blue = cv2.GaussianBlur(rgb[:, :, 2], (0, 0), cfg["pale_sigma_um"] / mpp)
        step |= cv2.Canny(smooth_blue, *(v*mpp for v in cfg["pale_canny"]), L2gradient=True)
        strong_step = step
    else:
        blue = cv2.GaussianBlur(rgb[:, :, 2], (0, 0), cfg["hue_sigma_um"] / mpp)
        step = cv2.Canny(blue, *(v*mpp for v in cfg["blue_canny"]), L2gradient=True)
        strong_step = cv2.Canny(blue, *(v*mpp for v in cfg["strong_blue_canny"]), L2gradient=True)
    if fine_septa:
        # Fine-scale grain can be bright, but it does not persist along a septum.
        seed_ridge = cv2.GaussianBlur(ridge, (0,0), cfg["fine_ridge_sigma_um"]/mpp)
        barriers = ((seed_ridge > septum_threshold) | (step > 0)).astype(np.uint8)
    else:
        barriers = ((ridge > cfg["ridge_threshold"]) | (step > 0)).astype(np.uint8)
    barriers = cv2.morphologyEx(barriers, cv2.MORPH_CLOSE, ellipse(max(1, round(cfg["closing_um"] / mpp))))
    interior = support & (1 - barriers)
    distance = cv2.distanceTransform(interior, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * mpp
    np.minimum(distance, cfg["distance_cap_um"], out=distance)
    distance = cv2.GaussianBlur(distance, (0, 0), cfg["distance_sigma_um"] / mpp)
    prominence = cfg["color_seed_prominence_um"] if color_boundaries else cfg["seed_prominence_um"]
    peaks = h_maxima(distance, prominence if seed_prominence is None else seed_prominence) & (distance >= cfg["seed_min_distance_um"])
    energy = np.clip(cfg["energy_offset"] + cfg["energy_ridge_weight"] * ridge + cfg["energy_step_weight"]*(step > 0) - cfg["energy_distance_weight"] * distance, 0, 255).astype(np.uint8)
    # A supported boundary is adjacent to a septum or the unstained exterior.
    rim = seed_ridge > cfg["fine_rim_threshold"] if fine_septa else ridge > cfg["ridge_threshold"]
    evidence = cv2.dilate((rim | (strong_step > 0) | (support == 0)).astype(np.uint8),
                          ellipse(max(1, round(cfg["rim_width_um"] / mpp))))
    pits = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, ellipse(max(1, round(cfg["texture_radius_um"] / mpp))))
    dark = (pits > cfg["texture_threshold"]).astype(np.uint8)
    return support, energy, peaks, evidence, dark


def green_support_limit(rgb, ratio=1):
    """Sample the same physical grid for the main and native-resolution workflows."""
    cfg = settings("segmentation")
    stride = cfg["green_sample_stride"] * ratio
    sample = rgb[::stride, ::stride, 1]
    return np.clip(np.quantile(sample, cfg["green_quantile"]) - cfg["green_offset"], *cfg["green_bounds"])


def segment(rgb, scales, tile_size=None, green_limit=None, *, color_boundaries=False,
            workers=1, reference_pitch=None, fine_septa=False, seed_prominence=None,
            septum_threshold=None, merge_support=None, merge_basins=True, hue_threshold=None):
    cfg = settings("segmentation")
    tile_size = cfg["tile_px"] if tile_size is None else tile_size
    mpp = math.sqrt(scales[0] * scales[1])
    halo = math.ceil(cfg["halo_um"] / mpp)
    h, w = rgb.shape[:2]
    if green_limit is None:
        green_limit = green_support_limit(rgb)
    arrays = [np.empty((h, w), np.uint8) for _ in range(5)]
    def fill_tile(origin):
        y, x = origin
        y1, x1 = min(h, y + tile_size), min(w, x + tile_size)
        top, left = max(0, y - halo), max(0, x - halo)
        patch = rgb[top:min(h, y1+halo), left:min(w, x1+halo)]
        features = field_features(patch, mpp, green_limit, color_boundaries, reference_pitch,
                                  fine_septa=fine_septa, seed_prominence=seed_prominence,
                                  septum_threshold=septum_threshold, hue_threshold=hue_threshold)
        for dest, feature in zip(arrays, features):
            dest[y:y1, x:x1] = feature[y-top:y1-top, x-left:x1-left]
    origins = ((y,x) for y in range(0,h,tile_size) for x in range(0,w,tile_size))
    if workers == 1:
        for origin in origins:
            fill_tile(origin)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fill_tile, origins))
    support, energy, peaks, evidence, dark = arrays
    _, seeds = cv2.connectedComponents(peaks, connectivity=8)
    # A single flood across assembled tile interiors gives each crossing fiber one ID.
    labels = watershed(energy, seeds, mask=support, connectivity=1)
    if merge_basins:
        labels = merge_weak_interfaces(labels, evidence, rgb,
                                       min_contact=cfg["min_contact_px"] * (1 if reference_pitch is None else reference_pitch/mpp),
                                       merge_support=merge_support)
    return labels, evidence, dark


def merge_weak_interfaces(labels, evidence, rgb, min_contact=None, merge_support=None):
    """Rejoin adjacent basins that share color and lack a supported dividing edge."""
    cfg = settings("segmentation")
    min_contact = cfg["min_contact_px"] if min_contact is None else min_contact
    merge_support = cfg["merge_support"] if merge_support is None else merge_support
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
    eligible = (lengths >= min_contact) & (lengths >= cfg["contact_fraction"]*smaller_perimeter) & (fractions < merge_support)
    for mean, limit in zip(means, cfg["merge_color_limits"]):
        eligible &= np.abs(mean[left]-mean[right]) < limit
    enclosed = lengths > cfg["enclosed_fraction"]*smaller_perimeter
    eligible |= enclosed & (np.abs(means[1][left]-means[1][right])<cfg["enclosed_color_limit"])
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
