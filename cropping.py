"""Export each tissue section of ASCC3 NDPI slides as a pyramidal OME-TIFF."""

import argparse
from pathlib import Path

from utils import crop_tissues


def process_slides(input_dir: Path, output_dir: Path):
    slides = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".ndpi")
    if not slides:
        raise ValueError(f"No NDPI slides found in {input_dir}")

    total = 0
    for slide in slides:
        folder = slide.parent.name.casefold()
        if folder.endswith("fast myo"):
            saturation, closing_ratio = 25, 0.02
        elif folder.endswith("he"):
            saturation, closing_ratio = 95, 0.012
        else:
            raise ValueError(f"Unknown stain folder for {slide}")

        print(f"Cropping {slide.relative_to(input_dir)}", flush=True)
        sections = crop_tissues(
            slide_path=slide,
            level=5,
            min_area_ratio=0.01,
            min_hole_ratio=closing_ratio,
            hsv_lower=(0, saturation, 0),
            hsv_upper=(179, 255, 245),
            margin_ratio=0.05,
            results_dir=output_dir / slide.parent.relative_to(input_dir),
        )
        if not sections:
            raise ValueError(f"No tissue sections detected in {slide}")
        print(f"  {len(sections)} section(s)", flush=True)
        total += len(sections)

    print(f"Exported {total} sections from {len(slides)} slides to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Raw directory with H&E and Fast Myo scan folders")
    parser.add_argument("output_dir", type=Path, help="Destination for the stain and slide directories")
    args = parser.parse_args()
    process_slides(args.input_dir, args.output_dir)
