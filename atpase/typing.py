"""Type primary Fast Myo SAM masks on the registered stain pyramid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import fcntl
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.special import expit
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from atpase.config import config, parse_args, pool_config, settings, study_path
from atpase.images import image_id, read_level, read_mask, sections, spec
from atpase.storage import digest, write_json
from atpase.measurement import ellipse, tissue_envelope
from atpase.sam_inputs import fast_myo_tables, original_fast_myo_binding, verify_hash, typing_settings

CENTROIDS = ["centroid_x_level0_px", "centroid_y_level0_px"]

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
                   ("n_neighbors", "bic_gain", "separation_sd", "threshold_blue_minus_red", "p_type_1")]
    columns = ["fiber_type", "unresolved_reason", "selected_scale", "local_threshold_blue_minus_red",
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
                record.update(local_threshold_blue_minus_red=f.threshold, model_confidence=max(f.p_light, 1-f.p_light))
            for k, f in fits.items():
                record.update({f"n_neighbors_{k}": f.n, f"bic_gain_{k}": f.gain,
                               f"separation_sd_{k}": f.separation, f"threshold_blue_minus_red_{k}": f.threshold,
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
    lookup = np.zeros(int(labels.max(initial=0)) + 1, dtype=np.int32)
    for start in range(0, len(sampled), 256):
        strip = sampled[start:start+256]
        inside = strip > 0
        lookup[strip[inside]] = fragments[start:start+256][inside]
    result = lookup[labels]
    # Very small fibers can fall between samples on the 2 µm grid.
    missing = result == 0
    x, y = (centers_px[missing] / step).astype(int).T
    result[missing] = fragments[np.clip(y, 0, len(fragments)-1), np.clip(x, 0, fragments.shape[1]-1)]
    return result


def color_calls(rgb, mask, table, scales, factors, *, log_ratio=False):
    """Measure signed blue minus red within an eroded interior of each profile."""
    chroma = rgb[:, :, 2].astype(np.int16) - rgb[:, :, 0]
    colors = np.full((len(table), 3), np.nan)
    positions = {label: i for i, label in enumerate(table.label)}
    kernel = ellipse(max(1, round(settings("measurement")["interior_um"] / np.sqrt(np.prod(scales)))))
    labels = table.label.to_numpy(dtype=int)
    scores = np.full(int(labels.max(initial=0)) + 1, np.nan)
    for label, box in enumerate(ndi.find_objects(mask), 1):
        if box is None:
            continue
        region = (mask[box] == label).astype(np.uint8)
        core = cv2.erode(region, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        inside = (core if core.any() else region) > 0
        if log_ratio:
            pixels = rgb[box][inside]
            colors[positions[label]] = np.median(pixels, axis=0)
            scores[label] = np.median(log_blue_red(pixels))
        else:
            scores[label] = np.median(chroma[box][inside])
    centers = table[CENTROIDS].to_numpy(float) / factors
    fragments = fragment_ids(mask, rgb, scales, labels, centers)
    with threadpool_limits(limits=settings("runtime")["model_threads"]):
        calls = classify(centers * scales, scores[labels], fragments)
    calls.loc[~np.isfinite(scores[labels]), 'unresolved_reason'] = 'absent_on_sampled_grid'
    calls['interior_blue_minus_red_median'] = scores[labels]
    calls['typing_reason'] = calls.unresolved_reason.where(
        calls.fiber_type == 'unresolved', calls.fiber_type.map({
            'type_1': 'local light population', 'type_2': 'local dark population'}))
    if log_ratio:
        calls.columns = calls.columns.str.replace("blue_minus_red", "log_blue_red")
        calls[["interior_r", "interior_g", "interior_b"]] = colors
    calls['fragment'] = fragments
    return table.reset_index(drop=True).join(calls)


def log_blue_red(rgb):
    return np.log((rgb[..., 2] + 1.) / (rgb[..., 0] + 1.))


def type_section(item, *, log_ratio=False):
    path, root, table, proof = item
    ident = image_id(path)
    dest = root / "images" / "Fast_Myo" / ident
    section_hashes = {}
    for name in ("fibers.ome.tif", "measurements.csv", "section.json"):
        key = str((dest / name).relative_to(root))
        verify_hash(dest / name, proof[key])
        section_hashes[name] = proof[key]
    signature = json.loads((dest / "section.json").read_text())["signature"]
    verify_hash(path, signature["source_sha256"])
    if signature["image_id"] != ident or signature["stain"] != "Fast Myo" or spec(dest / "fibers.ome.tif") != spec(path):
        raise ValueError(f"Unregistered SAM mask: {ident}")
    rgb, scales, stride = read_level(path, settings("typing")["level"])
    mask = read_mask(dest / "fibers.ome.tif")
    labels = table.label.to_numpy(dtype=int)
    counts = np.zeros(int(mask.max()) + 1, dtype=np.int64)
    for y in range(0, len(mask), 256):
        counts += np.bincount(mask[y:y+256].ravel(), minlength=len(counts))
    present = np.flatnonzero(counts)
    np.testing.assert_array_equal(present[present > 0], np.sort(labels))
    rx, ry = stride
    sampled = mask[::ry, ::rx].copy()
    del mask
    if sampled.shape != rgb.shape[:2]:
        raise ValueError(f"Stain and sampled mask shapes differ: {ident}")
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    calls = color_calls(rgb, sampled, table, scales, stride, log_ratio=log_ratio)
    print(f"{ident}: {len(calls):,} typed rows", flush=True)
    return calls, {"source_sha256": signature["source_sha256"], "stride_xy": stride,
                   "pixel_size_xy_um": scales, "sha256": section_hashes}


def run(jobs):
    if jobs < 1:
        raise ValueError("Expected a positive section worker count")
    root, output = study_path("cellpose_analysis"), study_path("sam_typing")
    manifest, fibers, proof, _ = fast_myo_tables(root, settings("sam_publication"))
    table_hashes = {k: proof[k] for k in ("fibers.csv", "sections.csv")}
    if "extension" not in config().values and "sam_before_he_cleanup" in settings("paths")["main"]:
        binding = original_fast_myo_binding(study_path("sam_before_he_cleanup"),
                                            settings("sam_publication"), manifest, fibers, proof)
        if binding is not None:
            table_hashes = binding[0]
    paths = {image_id(p): p for stain, p in sections() if stain == "Fast Myo"}
    if set(paths) != set(manifest.image_id):
        raise ValueError("Mounted Fast Myo crops differ from the SAM inventory")
    items = [(paths[ident], root, fibers.loc[fibers.image_id == ident], proof) for ident in manifest.image_id]
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".typing.lock").open("a") as lock, TemporaryDirectory(dir=output) as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with ProcessPoolExecutor(max_workers=min(jobs, len(items)), **pool_config()) as pool:
            from functools import partial
            use_ratio = config().values.get("extension", {}).get("color_score") == "log((B+1)/(R+1))"
            results = list(pool.map(partial(type_section, log_ratio=use_ratio), items))
        calls = pd.concat([frame for frame, _ in results if len(frame)], ignore_index=True)
        pd.testing.assert_frame_equal(calls[fibers.columns], fibers, check_exact=True)
        stage = Path(temp)
        calls.to_csv(stage / "typed_fibers.csv", index=False)
        record = {"settings": typing_settings(config().values),
                  "sections": dict(zip(manifest.image_id, [meta for _, meta in results])),
                  "primary_sha256": table_hashes,
                  "typed_fibers_sha256": digest(stage / "typed_fibers.csv")}
        write_json(stage / "provenance.json", record)
        for name in ("typed_fibers.csv", "provenance.json"):
            (stage / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, help="number of sections to type concurrently")
    args = parse_args(parser)
    run(settings("runtime")["jobs"] if args.jobs is None else args.jobs)
