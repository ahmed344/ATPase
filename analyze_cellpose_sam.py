"""Publish automatic morphology and a separate visual review for both stains."""

import argparse
import os
from pathlib import Path

import cv2

from atpase.config import parse_args, settings, study_path
from atpase.sam_analysis import infer, inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="run",
                        choices=["run", "infer", "previews", "publish", "review", "verify"])
    parser.add_argument("--from-publication", type=Path,
                        help="reuse verified pre-cleanup masks for run or infer in a separate output directory")
    args = parse_args(parser)
    if args.from_publication and args.action not in ("run", "infer"):
        parser.error("--from-publication requires run or infer")
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:settings("runtime")["cpu_limit"]])
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    crops = inventory()
    root = study_path("cellpose_analysis")
    if args.action in ("run", "infer"):
        infer(root, crops, args.from_publication)
    if args.action in ("run", "previews"):
        from atpase.sam_panels import previews
        previews(root, crops)
    if args.action in ("run", "publish", "verify", "review"):
        from atpase.sam_publication import finish
        finish(root, crops, args.action)


if __name__ == "__main__":
    main()
