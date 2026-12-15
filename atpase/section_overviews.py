"""Publish tissue-named Fast Myo and H&E section galleries from verified measurements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from html import escape
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import matplotlib
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from atpase.config import activate, config, load_config, parse_args, pool_config, settings, study_path
from atpase.images import image_id, read_level, read_mask, sections, spec
from atpase.nuclear_display import position_classes
from atpase.sam_inputs import verified_csv, verify_hash
from atpase.storage import digest, verify_links, write_json
from atpase.tissues import tissue_names, tissue_order


FAST = {"type_1": ("Type 1 · light", "#24C6D9"), "type_2": ("Type 2 · dark", "#EA792A"),
        "unresolved": ("Unresolved", "#A9A9B2")}
HE = {"central": ("Central", "#12CDC1"), "internal": ("Other internalized", "#F28532"),
      "peripheral": ("Peripheral only", "#609BDC"), "zero": ("Zero scored nuclei", "#C9CDD1"),
      "indeterminate": ("Indeterminate", "#B286D5"), "excluded": ("QC excluded", "#63646B")}
NUCLEUS = (255, 195, 0)


def read_json(path):
    return json.loads(path.read_text())


def inside_edges(labels):
    """Color each side of a shared edge with its own object's class."""
    padded = np.pad(labels, 1)
    return (labels > 0) & ((labels != padded[:-2, 1:-1]) | (labels != padded[2:, 1:-1])
                           | (labels != padded[1:-1, :-2]) | (labels != padded[1:-1, 2:]))


def color_map(rgb, mask, fibers, classes, palette, filled):
    if fibers.empty:
        return rgb.copy()
    lookup = np.zeros(max(int(mask.max()), int(fibers.label.max())) + 1, np.uint8)
    colors = [(0, 0, 0)]
    for i, (key, (_, color)) in enumerate(palette.items(), 1):
        lookup[fibers.label[classes == key]] = i
        colors.append(ImageColor.getrgb(color))
    if not (lookup[fibers.label] > 0).all():
        raise ValueError("Unknown fiber class in the overview")
    indices = lookup[mask]
    keep = indices > 0
    if not filled:
        keep &= inside_edges(mask)
    view = rgb.copy()
    view[keep] = np.asarray(colors, np.uint8)[indices[keep]]
    return view


def nucleus_edges(fmask, nmask, scored):
    # Keep only verified intersections. One nuclear object can have several assignments.
    occupied = (nmask > 0) & (fmask > 0)
    base = max(int(nmask.max()), int(scored.nucleus_label.max()) if len(scored) else 0) + 1
    keys = fmask[occupied].astype(np.int64) * base + nmask[occupied]
    clipped = np.zeros(fmask.shape, np.int64)
    clipped[occupied] = np.where(np.isin(keys, scored.fiber_label.to_numpy(np.int64) * base +
                                         scored.nucleus_label.to_numpy(np.int64)), keys, 0)
    return inside_edges(clipped)


def draw_rays(view, fibers, pairs, stride):
    image = Image.fromarray(view)
    if pairs.empty:
        return image
    draw = ImageDraw.Draw(image)
    centers = fibers.set_index("label")[["centroid_x_level0_px", "centroid_y_level0_px"]]
    def point(x, y):
        return ((x - .5) / stride[0], (y - .5) / stride[1])
    for r in pairs.join(centers, on="fiber_label", validate="many_to_one").itertuples():
        center = point(r.centroid_x_level0_px, r.centroid_y_level0_px)
        nucleus = point(r.nucleus_x_px, r.nucleus_y_px)
        if np.isfinite(r.boundary_x_px) and np.isfinite(r.boundary_y_px):
            draw.line([center, point(r.boundary_x_px, r.boundary_y_px)], fill="white", width=2)
        draw.line([center, nucleus], fill="yellow", width=2)
        for x, y in (center, nucleus):
            draw.ellipse((x-1, y-1, x+1, y+1), fill="yellow")
    return image


def export_pair(dest, stem, kind, image, title, legend):
    font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for full in (False, True):
        view = image if full else image.copy()
        if not full:
            view.thumbnail((1050, 1050), Image.Resampling.LANCZOS)
        size = 24 if full else 15
        font = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), size)
        bold = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), size)
        width = max(view.width, 600 if not full else 800)
        x, y = 10, size + 16
        lines = []
        for label, color in legend:
            span = size + 16 + int(font.getlength(label)) + 15
            if x + span > width:
                x, y = 10, y + size + 7
            lines.append((x, y, label, color))
            x += span
        header = y + size + 10
        canvas = Image.new("RGB", (width, header + view.height), "white")
        canvas.paste(view, (0, header))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 4), f"{title}   ·   {kind.capitalize()}", font=bold, fill="#192531")
        for x, y, label, color in lines:
            draw.rectangle((x, y+3, x+size-3, y+size), fill=color, outline="#34414C")
            draw.text((x+size+4, y), label, font=font, fill="#192531")
        name = f"{stem}_overview{'_full' if full else ''}_{kind}.jpg"
        canvas.save(dest / name, quality=94, subsampling=0)


def gallery(root, records, stain, central, internal):
    title = "Fast Myo fiber types" if stain == "Fast Myo" else "H&E nuclear positions"
    body = ['<!doctype html><meta charset="utf-8"><title>' + escape(title) + '</title>',
            '<style>body{font:16px/1.5 system-ui;max-width:1280px;margin:2em auto;padding:0 1em}'
            'figure{display:inline-block;margin:.4em}img{width:280px;max-width:100%;height:auto}</style>',
            f'<h1>{escape(title)}</h1>']
    if stain == "H&E":
        body.append('<h2>Reviewed H&amp;E sections</h2>')
        for label, ident, _, _ in records:
            qc = root.parent / "qc" / ident / "overview.jpg"
            href = quote(os.path.relpath(qc, root))
            body.append(f'<figure><a href="{href}"><img src="{href}" alt="Reviewed tissue"></a>'
                        f'<figcaption>{escape(label)}</figcaption></figure>')
        body.append(f'<h2>Nuclear positions</h2><p>The innermost scored nucleus determines the fiber color. '
                    f'Central fibers have a ratio below {central:g}. Other internalized fibers have a ratio '
                    f'from {central:g} to below {internal:g}. Rays show every scored assignment below {internal:g}.</p>')
    for label, _, stem, modes in records:
        body.append(f'<h2>{escape(label)}</h2>')
        for kind in modes:
            path = quote(stem) + '_overview'
            body.append(f'<figure><a href="{path}_full_{kind}.jpg"><img src="{path}_{kind}.jpg" '
                        f'alt="{escape(label)} {kind}"></a><figcaption>{kind.capitalize()}</figcaption></figure>')
    temp = root / "index.tmp"
    temp.write_text("\n".join(body))
    verify_links(temp)
    temp.replace(root / "index.html")


def registered_mask(path, sha, geometry, stride):
    verify_hash(path, sha)
    if spec(path) != geometry:
        raise ValueError(f"Unregistered overview mask: {path}")
    return read_mask(path)[::stride[1], ::stride[0]].copy()


def fast_views(path, calls, record):
    ident = image_id(path)
    verify_hash(path, record["source_sha256"])
    rgb, _, stride = read_level(path, settings("sam_publication")["display_level"])
    mask_path = study_path("cellpose_analysis") / "images/Fast_Myo" / ident / "fibers.ome.tif"
    mask = registered_mask(mask_path, record["sha256"]["fibers.ome.tif"], spec(path), stride)
    fibers = calls.loc[calls.image_id.eq(ident)]
    for kind in ("outline", "filled"):
        view = color_map(rgb, mask, fibers, fibers.fiber_type, FAST, filled=kind == "filled")
        yield kind, Image.fromarray(view), list(FAST.values())


def nuclear_views(path, verified, decision_hash, central):
    ident = image_id(path)
    internal = verified.cutoffs[0]
    local = verified.source / "sections" / ident
    verify_hash(local / "section.json", verified.hashes["sections"][ident])
    hashes = read_json(local / "section.json")["sha256"]
    decision = verified.source / "qc" / ident / "decision.json"
    verify_hash(decision, decision_hash)
    meta = read_json(decision)
    verify_hash(path, meta["source_sha256"])

    fibers = verified_csv(local / "fibers.csv", hashes["fibers.csv"], keep_default_na=False)
    pairs = verified_csv(local / "overlaps.csv", hashes["overlaps.csv"])
    scored = pairs.loc[pairs.position.isin(["peripheral", "internalized"])]
    minimum = fibers.label.map(scored.groupby("fiber_label").ratio.min())
    classes = position_classes(fibers, minimum, central, internal)
    rgb, _, stride = read_level(path, settings("sam_publication")["display_level"])
    geometry = spec(path)
    primary = study_path("cellpose_analysis") / "images/HE" / ident / "fibers.ome.tif"
    mask = registered_mask(primary, meta["fiber_mask_sha256"], geometry, stride)
    nuclei = study_path("stardist_optimization") / "sections" / ident / "nuclei.ome.tif"
    nmask = registered_mask(nuclei, meta["nuclear_sha256"]["nuclei.ome.tif"], geometry, stride)
    marks = nucleus_edges(mask, nmask, scored)
    legend = list(HE.values())
    legend[:2] = [(f"Central < {central:g}", HE["central"][1]),
                  (f"Internal {central:g} ≤ r < {internal:g}", HE["internal"][1])]
    legend.append(("Scored nucleus", NUCLEUS))
    for kind in ("outline", "filled"):
        view = color_map(rgb, mask, fibers, classes, HE, filled=kind == "filled")
        view[marks] = NUCLEUS
        yield kind, Image.fromarray(view), legend
        if kind == "outline":
            rays = draw_rays(view, fibers, scored.loc[scored.ratio.lt(internal)], stride)
            yield "rays", rays, [*legend, ("Boundary radius", "white"), ("Nuclear distance", "yellow")]


def gallery_binding(stain, analysis, verified, study):
    source = (analysis.effective["sha256"]["provenance.json"] if stain == "Fast Myo"
              else verified.hashes["publication/manifest.json"])
    binding = dict(stain=stain, source_sha256=source,
                   display_level=study.values["sam_publication"]["display_level"],
                   renderer_sha256={name: digest(Path(__file__).with_name(name))
                                    for name in ("section_overviews.py", "tissues.py", "nuclear_display.py")})
    if stain == "H&E":
        binding.update(central_lt=analysis.config["nuclear"]["central_cutoff"], internal_lt=verified.cutoffs[0])
    return binding


def _render(job):
    path, stain, name, tmp, calls, record, verified, decision, central = job
    ident = image_id(path)
    slide, coords = ident.rsplit("__", 1)
    stem = f"{name}_{coords}"
    title = f"{slide.split()[0]} · {name} · {stain}"
    stage = Path(tmp) / slide
    stage.mkdir(exist_ok=True)
    views = (fast_views(path, calls, record) if stain == "Fast Myo"
             else nuclear_views(path, verified, decision, central))
    kinds = []
    for kind, view, legend in views:
        export_pair(stage, stem, kind, view, title, legend)
        kinds.append(kind)
    ordered = [kind for kind in ("outline", "filled", "rays") if kind in kinds]
    print(title,flush=True)
    return title, ident, slide + "/" + stem, ordered


def build(analysis, verified):
    central = analysis.config["nuclear"]["central_cutoff"]
    typing = study_path("sam_typing")
    typ = read_json(typing / "provenance.json")
    calls = verified_csv(typing / "typed_fibers.csv", typ["typed_fibers_sha256"],
                         usecols=["image_id", "label", "fiber_type"])
    qc = read_json(verified.source / "qc/lock.json")["sections"]
    crops = sections(add_names=True)
    for stain, root in (("Fast Myo", typing), ("H&E", verified.source)):
        paths = [path for source_stain, path in crops if source_stain == stain]
        names = tissue_names(map(image_id, paths))
        paths.sort(key=lambda p: tissue_order(image_id(p)))
        gallery_dir = root / "overviews"
        gallery_dir.mkdir(exist_ok=True)
        records = []
        with (gallery_dir / ".lock").open("a") as lock, TemporaryDirectory(dir=gallery_dir) as tmp:
            fcntl.flock(lock, fcntl.LOCK_EX)
            jobs = []
            for path in paths:
                ident = image_id(path)
                fast = stain == "Fast Myo"
                jobs.append((path, stain, names[ident], tmp,
                             calls.loc[calls.image_id.eq(ident)] if fast else None,
                             typ["sections"][ident] if fast else None,
                             None if fast else verified, None if fast else qc[ident]["decision.json"], central))
            with ProcessPoolExecutor(max_workers=min(3,settings("runtime")["jobs"]), **pool_config()) as pool:
                records = list(pool.map(_render,jobs))
            hashes = {}
            for stage in Path(tmp).iterdir():
                dest = gallery_dir / stage.name
                dest.mkdir(exist_ok=True)
                for file in stage.iterdir():
                    hashes[(Path(stage.name) / file.name).as_posix()] = digest(file)
                    file.replace(dest / file.name)
            gallery(gallery_dir, records, stain, central, verified.cutoffs[0])
            hashes["index.html"] = digest(gallery_dir / "index.html")
            write_json(gallery_dir / "manifest.json", dict(binding=gallery_binding(stain, analysis, verified, config()),
                                                           sha256=hashes))


def ensure_galleries(analysis, verified):
    """Make the linked galleries available on a fresh run or after a missing export."""
    study = load_config(analysis.effective["study_config"])
    for stain, root in (("Fast Myo", Path(analysis.effective["typing"])), ("H&E", verified.source)):
        folder = root / "overviews"
        try:
            manifest = read_json(folder / "manifest.json")
            if (manifest["binding"] == gallery_binding(stain, analysis, verified, study)
                    and all(digest(folder / f) == sha for f, sha in manifest["sha256"].items())):
                verify_links(folder / "index.html")
                continue
        except FileNotFoundError:
            pass
        activate(study)
        build(analysis, verified)
        break


if __name__ == "__main__":
    from hierarchical_bayes.cohort import DEFAULT, read_analysis
    from hierarchical_bayes.nuclear_inputs import read_nuclear
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bayes-config", type=Path, default=DEFAULT)
    args = parse_args(parser)
    analysis = read_analysis(args.bayes_config, study=config())
    build(analysis, read_nuclear(analysis, config()))
