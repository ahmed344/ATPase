from math import ceil, floor
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import openslide
import tifffile
from PIL import Image

from atpase.config import settings
from atpase.tissues import slide_crops


def _read_rgb(slide, location, level, size):
    """Composite unscanned (transparent) pixels onto the white slide background."""
    rgba = slide.read_region(location, level, size)
    alpha = rgba.getchannel("A")
    if alpha.getextrema() == (255, 255):
        return np.asarray(rgba.convert("RGB"))
    rgb = Image.new("RGB", size, "white")
    rgb.paste(rgba, mask=alpha)
    return np.asarray(rgb)


def _write_crop(slide, x, y, width, height, output_path, tile_size, levels, factor, *, ownership=None):
    # Read in strips so OpenSlide only needs an RGBA buffer for part of a section.
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    for row in range(0, height, 512):
        rows = min(512, height - row)
        pixels[row:row + rows] = _read_rgb(slide, (x, y + row), 0, (width, rows))

    if ownership is not None:
        # Keep native RGB inside each manually reviewed region. Only the
        # unowned padding of a rectangular export is composited onto white.
        sy, sx = height // ownership.shape[0], width // ownership.shape[1]
        if (sy * ownership.shape[0], sx * ownership.shape[1]) != (height, width):
            raise ValueError("Ownership grid does not divide the native image")
        for i, owned in enumerate(ownership):
            if not owned.all():
                pixels[i*sy:(i+1)*sy, ~owned.repeat(sx)] = 255

    metadata = {"axes": "YXS"}
    for axis in ("X", "Y"):
        mpp = slide.properties.get(f"openslide.mpp-{axis.lower()}")
        if mpp is not None:
            metadata[f"PhysicalSize{axis}"] = float(mpp)
            metadata[f"PhysicalSize{axis}Unit"] = "µm"

    # Publish only a complete pyramid, including when a previous run is retried.
    with NamedTemporaryFile(dir=output_path.parent, prefix=".", suffix=".partial", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with tifffile.TiffWriter(temp_path, bigtiff=True, ome=True) as tif:
            options = dict(tile=tile_size, compression="JPEG", photometric="rgb", maxworkers=settings("runtime")["crop_write_workers"])
            tif.write(pixels, subifds=levels - 1, metadata=metadata, **options)
            reduced = pixels
            for _ in range(1, levels):
                reduced = reduced[::factor, ::factor]
                tif.write(reduced, subfiletype=1, **options)
        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return pixels[::10, ::10].copy()


def crop_tissues(
    slide_path: str,
    level: int = -1,
    min_area_ratio: float = 0.01,
    min_hole_ratio: float = 0.005,
    hsv_lower: tuple = (0, 10, 0),
    hsv_upper: tuple = (180, 255, 220),
    tile_size: tuple = (256, 256),
    pyramidal_levels: int = 6,
    pyramidal_downsample: int = 2,
    results_dir: str = ".",
    show_steps: bool = False,
    show_results: bool = False,
    margin_ratio: float = 0.0,
):
    """Write one pyramid per large tissue component and return 10x-downsampled RGB previews.

    Detection uses an HSV mask at the requested slide level, an elliptical closing
    kernel sized relative to image height, and a minimum fraction of the image area.
    margin_ratio pads each side by a fraction of the component's width or height.
    Tissue numbers follow the padded level-0 crop origins, ordered by y then x.
    """
    slide_output_dir = Path(results_dir) / Path(slide_path).stem
    with openslide.OpenSlide(slide_path) as slide:
        if level == -1:
            level = slide.level_count - 1
        img = _read_rgb(slide, (0, 0), level, slide.level_dimensions[level])
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, hsv_lower, hsv_upper)
        length = max(1, int(img.shape[0] * min_hole_ratio)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (length, length))
        filled = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
        min_area = mask.size * min_area_ratio
        kept = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= min_area) + 1
        if show_steps:
            cleaned = np.isin(labels, kept).astype(np.uint8)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            outlines = np.full_like(img, 255)
            cv2.drawContours(outlines, contours, -1, (0, 0, 0), 2)
            rectangles = img.copy()

        downsample = slide.level_downsamples[level]
        slide_width, slide_height = slide.dimensions
        cropped = []
        slide_output_dir.mkdir(parents=True, exist_ok=True)
        boxes = []
        for label in kept:
            x, y, w, h, _ = map(int, stats[label])
            pad_x, pad_y = ceil(w * margin_ratio), ceil(h * margin_ratio)
            left = max(0, floor((x - pad_x) * downsample))
            top = max(0, floor((y - pad_y) * downsample))
            right = min(slide_width, ceil((x + w + pad_x) * downsample))
            bottom = min(slide_height, ceil((y + h + pad_y) * downsample))
            if show_steps:
                cv2.rectangle(rectangles, (x - pad_x, y - pad_y),
                              (x + w + pad_x - 1, y + h + pad_y - 1), (0, 0, 0), 2)
            boxes.append((top, left, bottom, right))
        if len({(top, left) for top, left, _, _ in boxes}) != len(boxes):
            raise ValueError(f"Tissue crop origins coincide on {slide_path}")
        boxes.sort()
        names = [f"Tissue-{number}_{left}_{top}.ome.tiff"
                 for number, (top, left, _, _) in enumerate(boxes, 1)]
        if any(p.name not in names or p.is_symlink() for p in slide_crops(slide_output_dir)):
            raise ValueError(f"Existing crop inventory differs in {slide_output_dir}. Choose a fresh destination.")
        for name, (top, left, bottom, right) in zip(names, boxes):
            preview = _write_crop(
                slide, left, top, right - left, bottom - top,
                slide_output_dir / name,
                tile_size, pyramidal_levels, pyramidal_downsample,
            )
            cropped.append(preview)

    if show_steps:
        steps = [(img, "Original image"), (hsv, "HSV image"), (mask, "Tissue mask"),
                 (filled, "Filled mask"), (cleaned, "Cleaned mask"),
                 (outlines, "Tissue contours"), (rectangles, "Crop bounds")]
        _, axes = plt.subplots(1, len(steps), figsize=(20, 6))
        for ax, (image, title) in zip(axes, steps):
            ax.imshow(image, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
        plt.show()

    if show_results and cropped:
        _, axes = plt.subplots(1, len(cropped), figsize=(4 * len(cropped), 4), squeeze=False)
        for i, (ax, preview) in enumerate(zip(axes[0], cropped), start=1):
            ax.imshow(preview)
            ax.set_title(f"Tissue-{i}")
            ax.axis("off")
        plt.show()

    return cropped
