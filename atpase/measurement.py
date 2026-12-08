"""Calibrated fiber geometry and tissue-fragment boundaries."""
import math

import cv2
import numpy as np
from scipy import ndimage as ndi

from atpase.config import settings

REASONS = {1: "crop edge", 2: "insufficient resolved area", 3: "elongated",
           4: "irregular or disrupted outline", 12: "outer tissue layer",
           13: "small H&E nuclear-staining fragment", 14: "small H&E speck on pale background"}

def ellipse(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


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


def tissue_envelope(tissue, green, pitch, closing_um=None):
    """Join narrow septa in the sampled fiber support and stained tissue."""
    cfg = settings("measurement")
    if closing_um is None:
        closing_um = cfg["envelope_closing_um"]
    radius = max(1, round(closing_um / pitch))
    support = tissue
    if green is not None:
        # Pale connective tissue belongs to the specimen envelope even when
        # it contains no fiber candidates. Estimate glass color at the crop border.
        border = np.concatenate((green[0], green[-1], green[:,0], green[:,-1]))
        glass = float(np.percentile(border, cfg["glass_percentile"]))
        stain = (green < glass-cfg["glass_contrast"]).astype(np.uint8)
        stain = cv2.morphologyEx(stain, cv2.MORPH_OPEN, ellipse(max(1, round(cfg["glass_opening_um"]/pitch))))
        support = tissue | stain
    return cv2.morphologyEx(support, cv2.MORPH_CLOSE, ellipse(radius))


def outer_layer(labels, plausible, scales, rgb=None, closing_um=None):
    """Find profiles facing external fragment contours, without peeling a second layer."""
    step = max(1, round(settings("measurement")["envelope_sample_um"] / math.sqrt(np.prod(scales))))
    sampled = labels[::step, ::step]
    tissue = plausible[sampled].astype(np.uint8)
    if not tissue.any():
        return np.empty(0, dtype=np.int32)
    green = rgb[::step, ::step, 1] if rgb is not None else None
    envelope = tissue_envelope(tissue, green, step * math.sqrt(np.prod(scales)), closing_um)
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
