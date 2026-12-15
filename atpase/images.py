"""Calibrated section, mask and publication I/O shared by the SAM workflows."""

import math
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tifffile

from atpase.config import config, settings, study_path
from atpase.tissues import image_id, slide_crops, tissue_names

METRICS = {"area_um2": "Cross-sectional area (µm²)", "min_feret_um": "Minimum Feret diameter (µm)"}


def short_id(image):
    if isinstance(image, str) and "__" in image and not image.endswith(".ome.tiff"):
        # Archived callers supply the coordinate identifier recorded in their tables.
        slide, crop = image.rsplit("__", 1)
        path = next((p for _, p in sections() if image_id(p) == image), None)
        if path is None:
            return slide.split()[0] + " · " + crop
    else:
        path = Path(image)
    names = tissue_names(image_id(crop) for crop in slide_crops(path.parent))
    return path.parent.name.split()[0] + " · " + names[image_id(path)]


def pixel_sizes(tif, path):
    """Read level-0 physical pixel sizes in X, Y order, converted to micrometres."""
    root = ET.fromstring(tif.ome_metadata) if tif.ome_metadata else None
    pixels = root.find(".//{*}Pixels") if root is not None else None
    if pixels is None:
        raise ValueError(f"Missing OME pixel metadata in {path}")
    units = {"µm": 1, "um": 1, "nm": 0.001, "mm": 1000}
    try:
        scales = [float(pixels.attrib[f"PhysicalSize{axis}"]) * units[pixels.get(f"PhysicalSize{axis}Unit", "µm")]
                  for axis in "XY"]
    except KeyError as error:
        raise ValueError(f"Missing or unsupported OME calibration in {path}") from error
    if not np.all(np.isfinite(scales)) or min(scales) <= 0:
        raise ValueError(f"Invalid physical pixel sizes in {path}")
    return scales


def read_level(path, level):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        if not 0 <= level < len(series.levels):
            raise ValueError(f"{path}: unavailable pyramid level {level}")
        base_scales = pixel_sizes(tif, path)
        # Infer the integer sampling stride from the file. Changing the crop writer's
        # settings should not reinterpret previously exported, calibrated pyramids.
        stride = 1
        if level:
            base = series.shape[:2]
            reduced = series.levels[1].shape[:2]
            estimate = max(math.ceil(n / m) for n, m in zip(base, reduced))
            preferred = settings("cropping")["pyramid_downsample"]
            stride = preferred if all(math.ceil(n/preferred) == m for n, m in zip(base, reduced)) else estimate
        factor = stride ** level
        if tuple(math.ceil(n / factor) for n in series.shape[:2]) != series.levels[level].shape[:2]:
            raise ValueError(f"Unexpected pyramid geometry in {path}")
        rgb = series.levels[level].asarray(maxworkers=settings("runtime")["crop_read_workers"])
        return rgb, [pitch * factor for pitch in base_scales], [factor, factor]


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
    title = short_id(ident)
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
    draw.text((8,5), title + "   |   teal: measured   amber: excluded   boxes: review fields",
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
    draw.text((10,12), title + "   |   Cyan: measured   Orange: excluded", font=font, fill="black")
    for i,(x,y,side) in enumerate(windows,1):
        draw.rectangle((x,y+header,x+side,y+side+header),outline="white",width=2)
        draw.text((x+3,y+header+2),str(i),font=font,fill="white",stroke_width=1,stroke_fill="black")
    canvas.save(dest/"overview_full.jpg",quality=94,subsampling=0)

    thumb = 330
    canvas = Image.new("RGB",(thumb*len(windows),2*thumb+62),"white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6,3),title+"   |   upper: source   lower: teal measured, amber excluded",fill="black")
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


def read_window(page,stream,x,y,w,h):
    """Read intersecting tiles of a contiguous source RGB or single-channel label TIFF."""
    th,tw=page.tilelength,page.tilewidth
    per_row=(page.imagewidth+tw-1)//tw
    channels=page.samplesperpixel
    result=np.zeros((h,w) if channels==1 else (h,w,channels),page.dtype)
    for ty in range(y//th,(y+h-1)//th+1):
        for tx in range(x//tw,(x+w-1)//tw+1):
            idx=ty*per_row+tx
            stream.seek(page.dataoffsets[idx])
            pixels,_,_=page.decode(stream.read(page.databytecounts[idx]),idx,jpegtables=page.jpegtables)
            y0,x0=max(y,ty*th),max(x,tx*tw)
            y1,x1=min(y+h,(ty+1)*th),min(x+w,(tx+1)*tw)
            tile=pixels[0,y0-ty*th:y1-ty*th,x0-tx*tw:x1-tx*tw]
            result[y0-y:y1-y,x0-x:x1-x]=tile[:,:,0] if channels==1 else tile
    return result


def save_mask(path, array, scales):
    metadata = dict(axes='YX', PhysicalSizeX=scales[0], PhysicalSizeY=scales[1],
                    PhysicalSizeXUnit='µm', PhysicalSizeYUnit='µm')
    tifffile.imwrite(path, array, ome=True, tile=(512,512), compression='zlib',
                     compressionargs={'level': 1}, maxworkers=settings("runtime")["native_write_workers"], metadata=metadata)


def sections(*, add_names=False):
    paths = []
    roots = [study_path("processed")]
    if "extension" in config().values:
        roots.append(study_path("crop_output"))
    for slide in sorted(slide for root in roots for slide in root.glob("*/*")):
        folder = slide.parent.name.lower()
        if slide.is_dir() and folder.endswith(("fast myo", " he")):
            stain = "Fast Myo" if folder.endswith("fast myo") else "H&E"
            paths.extend((stain, path) for path in slide_crops(slide, add_names=add_names))
    return paths


def spec(path):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        return (page.imagelength, page.imagewidth), pixel_sizes(tif, path)


def slug(stain):
    return "Fast_Myo" if stain == "Fast Myo" else "HE"


def read_mask(path):
    return tifffile.imread(path, maxworkers=settings("runtime")["mask_workers"])
