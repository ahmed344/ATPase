"""Load study settings once per command and pass the same snapshot to pool workers."""
from dataclasses import dataclass
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


@dataclass
class StudyConfig:
    filename: Path
    values: dict

    def path(self, key, root=None):
        paths = self.values["paths"]
        study = Path(root).resolve() if root is not None else (self.filename.parent / paths["study"]).resolve()
        if key == "study":
            return study
        for group in ("main", "experiments"):
            if key in paths[group]:
                return study / paths["results"] / paths[group][key]
        return study / paths[key]


def load_config(filename=DEFAULT_CONFIG):
    filename = Path(filename).resolve()
    values = yaml.safe_load(filename.read_text())
    if not isinstance(values, dict):
        raise ValueError(f"{filename}: expected a YAML mapping")
    cfg = StudyConfig(filename, values)
    scales = values["typing"]["neighbors"]
    if not scales or sorted(set(scales)) != scales or any(type(n) is not int or n < 1 for n in scales):
        raise ValueError("typing.neighbors must be increasing positive integers")
    for key in ("jobs", "model_threads", "mask_workers", "cpu_limit"):
        if values["runtime"][key] < 1:
            raise ValueError(f"runtime.{key} must be positive")
    if values["runtime"]["memory_gb"] <= 0:
        raise ValueError("Runtime memory budget must be positive")
    crop = values["cropping"]
    if crop["pyramid_downsample"] < 2 or crop["pyramid_levels"] < 1:
        raise ValueError("Cropping requires a positive level count and downsample of at least two")
    if not 0.5 <= values["typing"]["min_probability"] <= 1 or values["typing"]["radius_um"] <= 0:
        raise ValueError("Invalid typing probability or neighborhood radius")
    if not values["review"]["field_quantiles"] or values["review"]["largest_candidates"] < 1:
        raise ValueError("Review requires at least one field quantile and one ranked candidate")
    return cfg


_active = None


def activate(cfg):
    global _active
    _active = cfg


def config():
    global _active
    if _active is None:
        _active = load_config()
    return _active


def settings(group):
    return config().values[group]


def study_path(key, root=None):
    return config().path(key, root)


def parse_args(parser):
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="pipeline YAML configuration")
    args = parser.parse_args()
    activate(load_config(args.config))
    return args


def pool_config():
    return {"initializer": activate, "initargs": (config(),)}
