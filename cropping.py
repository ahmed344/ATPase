"""Export each tissue section of ASCC3 NDPI slides as a pyramidal OME-TIFF."""


import argparse
from pathlib import Path

from atpase.config import parse_args, settings, study_path
from atpase.crops import crop_tissues


def process_slides(input_dir: Path, output_dir: Path):
    if output_dir.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError("Choose a crop destination outside the source slide directory")
    cfg = settings("cropping")
    slides = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".ndpi")
    if not slides:
        raise ValueError(f"No NDPI slides found in {input_dir}")

    total = 0
    for slide in slides:
        folder = slide.parent.name.casefold()
        stain = next((v for suffix, v in cfg["stains"].items() if folder.endswith(suffix.casefold())), None)
        if stain is None:
            raise ValueError(f"Unknown stain folder for {slide}")

        print(f"Cropping {slide.relative_to(input_dir)}", flush=True)
        sections = crop_tissues(
            slide_path=slide,
            level=cfg["level"],
            min_area_ratio=cfg["min_area_ratio"],
            min_hole_ratio=stain["closing_ratio"],
            hsv_lower=tuple(stain["hsv_lower"]),
            hsv_upper=tuple(cfg["hsv_upper"]),
            tile_size=tuple(cfg["tile_px"]),
            pyramidal_levels=cfg["pyramid_levels"],
            pyramidal_downsample=cfg["pyramid_downsample"],
            margin_ratio=cfg["margin_ratio"],
            results_dir=output_dir / slide.parent.relative_to(input_dir),
        )
        if not sections:
            raise ValueError(f"No tissue sections detected in {slide}")
        print(f"  {len(sections)} section(s)", flush=True)
        total += len(sections)

    print(f"Exported {total} sections from {len(slides)} slides to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", nargs="?", type=Path, help="Raw directory with H&E and Fast Myo scan folders")
    parser.add_argument("output_dir", nargs="?", type=Path, help="Destination for the stain and slide directories")
    args = parse_args(parser)
    process_slides(args.input_dir or study_path("raw"), args.output_dir or study_path("crop_output"))
