"""Calibrated RGB inference, overlapping label tiles and final-outline measurements."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from atpase.config import settings
from atpase.measurement import REASONS, outer_layer, physical_geometry
from atpase.images import read_mask, spec
from atpase.storage import digest

COLUMNS = ["label", "centroid_x_level0_px", "centroid_y_level0_px", "area_um2", "min_feret_um"]


def load_model():
    import torch
    from cellpose import models

    name = settings("cellpose_sam")["model"]
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen Cellpose-SAM experiment requires a CUDA device")
    model = models.CellposeModel(gpu=True, pretrained_model=name)
    if model.device.type != "cuda" or Path(model.pretrained_model).name != name:
        raise ValueError(f"Unexpected Cellpose model or device: {model.pretrained_model}, {model.device}")
    return model


def predict(rgb, scales, params, model):
    pitch = params["pitch_um"]
    h, w = rgb.shape[:2]
    size = (max(1, round(w * scales[0] / pitch)), max(1, round(h * scales[1] / pitch)))
    working = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    mask, _, _ = model.eval(
        working,
        channel_axis=-1,
        batch_size=settings("cellpose_sam")["batch_size"],
        min_size=1,
        flow_threshold=params["flow"],
        cellprob_threshold=params["cellprob"],
    )
    return cv2.resize(mask.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)


def seam_pairs(old, new, threshold):
    """Mutual best overlap among labels observed on both sides of the same interface."""
    valid = (old > 0) & (new > 0)
    if not valid.any():
        return []
    stride = int(new.max()) + 1
    pairs, intersection = np.unique(old[valid].astype(np.int64) * stride + new[valid], return_counts=True)
    a, b = np.divmod(pairs, stride)
    iou = intersection / (np.bincount(old.ravel())[a] + np.bincount(new.ravel())[b] - intersection)
    best_old, best_new = {}, {}
    for i in np.argsort(-iou, kind="stable"):
        if iou[i] < threshold:
            break
        best_old.setdefault(a[i], b[i])
        best_new.setdefault(b[i], a[i])
    return [(int(a), int(b)) for a, b in best_old.items() if best_new[b] == a]


def ordered_tiles(origins, worker, workers):
    """Keep up to one padded patch per worker and stitch in raster order."""
    if workers == 1:
        yield from map(worker, origins)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for origin in origins:
            pending.append(pool.submit(worker, origin))
            if len(pending) == workers:
                yield pending.popleft().result()
        for task in pending:
            yield task.result()


def tiled(rgb, scales, infer, check_time=lambda: None, workers=1):
    cfg = settings("cellpose_sam")
    wcore, hcore = (max(1, round(cfg["core_um"] / p)) for p in scales)
    hx, hy = (max(1, round(cfg["halo_um"] / p)) for p in scales)
    h, w = rgb.shape[:2]
    def tile(origin):
        x, y = origin
        check_time()
        x1, y1 = min(w, x + wcore), min(h, y + hcore)
        l, t, r, b = max(0, x - hx), max(0, y - hy), min(w, x1 + hx), min(h, y1 + hy)
        patch = rgb[t:b, l:r]
        # A tile entirely devoid of stain cannot contain a muscle fiber.
        labels = infer(patch) if patch[:, :, 1].min() < cfg["glass_green"] else None
        return x, y, x1, y1, l, t, labels

    origins = ((x, y) for y in range(0, h, hcore) for x in range(0, w, wcore))
    return stitch_tiles((h, w), ordered_tiles(origins, tile, workers), cfg["duplicate_iou"])


def stitch_tiles(shape, tiles, duplicate_iou, audit=None):
    """Reconcile native raster cores by mutual-best instance overlap in their halos."""
    h, w = shape
    result = np.zeros((h, w), np.uint32)
    parent = [0]

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for x, y, x1, y1, l, t, labels in tiles:
        if labels is None:
            continue
        core = labels[y - t : y1 - t, x - l : x1 - l]
        if audit is not None:
            ids, offsets = np.unique(core, return_index=True)
            core_offsets = dict(zip(ids, offsets))
            present = ids
        else:
            present = np.unique(core)
        present = present[present > 0]
        lut = np.zeros(int(labels.max()) + 1, np.uint32)
        first = len(parent)
        parent.extend(range(first, first + len(present)))
        lut[present] = np.arange(first, first + len(present))
        for ys, xs in [(slice(t, y), slice(x, x1)), (slice(y, y1), slice(l, x))]:
            if ys.start == ys.stop or xs.start == xs.stop:
                continue
            previous = result[ys, xs]
            overlap = labels[ys.start - t : ys.stop - t, xs.start - l : xs.stop - l]
            if audit is not None:
                old_ids, offsets = np.unique(previous, return_index=True)
                previous_offsets = dict(zip(old_ids, offsets))
            for a, c in seam_pairs(previous, overlap, duplicate_iou):
                if lut[c]:
                    p, q = root(a), root(lut[c])
                    parent[max(p, q)] = min(p, q)
                    if audit is not None:
                        py, px = divmod(int(previous_offsets[a]), previous.shape[1])
                        cy, cx = divmod(int(core_offsets[c]), core.shape[1])
                        audit.append((a, int(lut[c]), xs.start+px, ys.start+py, x+cx, y+cy))
        result[y:y1, x:x1] = lut[core]
    roots = np.array([root(i) for i in range(len(parent))], np.uint32)
    if audit is not None:
        for i, (a, b, px, py, cx, cy) in enumerate(audit):
            if roots[a] != roots[b]:
                raise ValueError("Duplicate seam labels were not reconciled")
            audit[i] = (int(roots[a]), px, py, cx, cy)
    for y in range(0, h, 512):
        result[y : y + 512] = roots[result[y : y + 512]]
    return result


def geometry(mask, scales, rgb=None, *, exclusions=None):
    """When RGB is supplied, filter candidates in-place before returning their geometry."""
    cfg = settings("measurement")
    sx, sy = scales
    boxes = ndi.find_objects(mask)
    plausible = np.zeros(len(boxes) + 1, bool)
    reasons = np.zeros(len(plausible), np.uint8)
    if exclusions is not None and (rgb is None or exclusions.shape != mask.shape):
        raise ValueError("Recording excluded labels requires RGB and a matching output array")
    rows = []
    for k, box in enumerate(boxes, 1):
        if box is None:
            continue
        ys, xs = box
        region = (mask[box] == k).astype(np.uint8)
        if rgb is not None:
            # Inconsistent tiled boundaries can leave detached pixels. Preserve
            # identity on the largest connected component and measure it once.
            n, components, stats, _ = cv2.connectedComponentsWithStats(region)
            if n > 2:
                region = (components == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
                mask[box][(components > 0) & (region == 0)] = 0
        area = cv2.countNonZero(region) * sx * sy
        if rgb is not None and area < cfg["min_area_um2"]:
            reasons[k] = 2
            continue
        feret, hull_area, hull = physical_geometry(region, sx, sy)
        if rgb is not None:
            plausible[k] = True
            if xs.start == 0 or ys.start == 0 or xs.stop == mask.shape[1] or ys.stop == mask.shape[0]:
                reasons[k] = 1
                continue
            _, sides, _ = cv2.minAreaRect(hull)
            if max(sides) / min(sides) > cfg["max_aspect"]:
                reasons[k] = 3
                continue
            if area / hull_area < cfg["min_solidity"]:
                reasons[k] = 4
                continue
        m = cv2.moments(region, binaryImage=True)
        rows.append(
            (k, xs.start + 0.5 + m["m10"] / m["m00"], ys.start + 0.5 + m["m01"] / m["m00"], area, feret)
        )
    table = pd.DataFrame(rows, columns=COLUMNS).astype(
        {COLUMNS[0]: "int64", **dict.fromkeys(COLUMNS[1:], "float64")}
    )
    if rgb is not None:
        if cfg["exclude_tissue_edge"]:
            edges = outer_layer(mask, plausible, scales, rgb)
            reasons[np.intersect1d(edges, table.label.to_numpy(dtype=int))] = 12
            table = table[~table.label.isin(edges)]
        keep = np.zeros(len(boxes) + 1, np.uint32)
        ids = table.label.to_numpy(dtype=int)
        keep[ids] = ids
        for y in range(0, len(mask), 512):
            if exclusions is not None:
                block = mask[y : y + 512]
                exclusions[y : y + 512] = np.where(reasons[block] > 0, block, 0)
            mask[y : y + 512] = keep[mask[y : y + 512]]
    if exclusions is not None:
        rejected = np.flatnonzero(reasons)
        return table, pd.DataFrame({"label": rejected, "reason": [REASONS[reasons[k]] for k in rejected]})
    return table


@lru_cache(maxsize=1)
def model_record(model):
    import torch

    return {
        "model": Path(model.pretrained_model).name,
        "sha256": digest(Path(model.pretrained_model)),
        "cellpose": version("cellpose"),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(model.device),
    }


def verify_mask(path, source, table):
    shape, scales = spec(source)
    out_shape, out_scales = spec(path)
    if shape != out_shape or not np.allclose(scales, out_scales, rtol=0, atol=1e-12):
        raise ValueError(f"Output geometry differs: {path}")
    mask = read_mask(path)
    measured = geometry(mask, scales).sort_values("label")
    saved = table.sort_values("label")
    np.testing.assert_array_equal(measured.label, saved.label)
    np.testing.assert_allclose(measured[COLUMNS[1:]], saved[COLUMNS[1:]], rtol=0, atol=1e-5)
    return mask
