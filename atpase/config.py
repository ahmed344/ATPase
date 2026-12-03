"""Load study settings once per command and pass the same snapshot to pool workers."""
from dataclasses import dataclass
from hashlib import sha256
import json
import shlex
from pathlib import Path
import fcntl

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

    def method_digest(self, stage):
        groups = ["segmentation", "measurement", "pilot", "review", "native"]
        if stage == "search":
            groups.append("search")
        if stage == "native":
            groups.append("typing")
        values = {key: self.values[key] for key in groups}
        encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
        return sha256(encoded).hexdigest()

    def checkpoint(self, stage, root=None, method=None):
        keys = ["processed", "analysis", "color", "pilot"]
        if stage in ("search", "native"):
            keys.append("highres")
        if stage == "native":
            keys.append("search")
        inputs = {key: str(self.path(key, root).resolve()) for key in keys}
        return {"stage": stage, "method": method or self.method_digest(stage), "inputs": inputs}


def load_config(filename=DEFAULT_CONFIG):
    filename = Path(filename).resolve()
    values = yaml.safe_load(filename.read_text())
    if not isinstance(values, dict):
        raise ValueError(f"{filename}: expected a YAML mapping")
    cfg = StudyConfig(filename, values)
    scales = values["typing"]["neighbors"]
    if not scales or sorted(set(scales)) != scales or any(type(n) is not int or n < 1 for n in scales):
        raise ValueError("typing.neighbors must be increasing positive integers")
    for key in ("jobs", "highres_workers", "native_workers", "native_jobs", "cpu_limit"):
        if values["runtime"][key] < 1:
            raise ValueError(f"runtime.{key} must be positive")
    if any(values["runtime"][k] <= 0 for k in ("trial_memory_gb", "memory_gb", "memory_factor")):
        raise ValueError("Runtime memory budgets and scaling factor must be positive")
    crop = values["cropping"]
    if crop["pyramid_downsample"] < 2 or crop["pyramid_levels"] < 1:
        raise ValueError("Cropping requires a positive level count and downsample of at least two")
    if values["segmentation"]["tile_px"] < 1 or values["segmentation"]["green_sample_stride"] < 1:
        raise ValueError("Segmentation tiles and sample stride must be positive")
    if not 0.5 <= values["typing"]["min_probability"] <= 1 or values["typing"]["radius_um"] <= 0:
        raise ValueError("Invalid typing probability or neighborhood radius")
    search = values["search"]
    if len(search["grid"]) != 6 or not all(search["grid"]):
        raise ValueError("search.grid requires six non-empty parameter lists")
    if not 0 < search["min_active_hours"] <= search["target_hours"] <= search["max_hours"]:
        raise ValueError("Search durations must increase from minimum to target to maximum")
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


def pilot_id():
    return settings("pilot")["image_id"]


def section_crop(metadata, root=None):
    """Resolve both historical repo-relative and current absolute crop references."""
    processed = study_path("processed", root).resolve()
    old = Path(metadata["input"])
    # The last three components are the stain folder, source slide and crop filename.
    crop = processed.joinpath(*old.parts[-3:])
    ident = crop.parent.name + "__" + crop.name.removesuffix(".ome.tiff")
    if ident != metadata["image_id"] or not crop.is_file():
        raise ValueError(f"Cannot locate reviewed section {metadata['image_id']} under {processed}")
    return crop


def pilot_crop(root=None):
    slide, name = pilot_id().rsplit("__", 1)
    crops = list(study_path("processed", root).glob(f"*/{slide}/{name}.ome.tiff"))
    if len(crops) != 1:
        raise ValueError(f"Expected one processed crop for {pilot_id()}, found {len(crops)}")
    return crops[0]


def parse_args(parser):
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="pipeline YAML configuration")
    args = parser.parse_args()
    activate(load_config(args.config))
    return args


def pool_config():
    return {"initializer": activate, "initargs": (config(),)}


def bind_run(directory, stage, root=None, *, historical_method=None):
    """Check configuration before reading cached masks or skipping completed sections."""
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / ".pipeline-settings.json"
    expected = config().checkpoint(stage, root, historical_method)
    with (directory / ".settings.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            if historical_method is None and json.loads(marker.read_text()) != expected:
                raise ValueError(f"Settings or inputs changed for {directory}. Choose a fresh {stage} directory.")
            return
        if historical_method is None:
            # Search runs can be seeded with hand-marked references and reviews before computation.
            allowed = {".settings.lock", ".pipeline-settings.tmp", "reserved", "development_contours",
                       "sampled_development", "candidate_review"} if stage == "search" else {
                           ".settings.lock", ".pipeline-settings.tmp"}
            if any(p.name not in allowed for p in directory.iterdir()):
                raise ValueError(f"Unversioned checkpoints in {directory}. Run the result migration first.")
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(expected, indent=2) + "\n")
        tmp.replace(marker)


def replay_command(root=None):
    """Shell-safe prefix for a saved trial, with the config and study used to create it."""
    command = ["python", "-m", "experiments.search_native_fast_myo"]
    if config().filename != DEFAULT_CONFIG:
        command.extend(["--config", str(config().filename)])
    if root is not None and Path(root).resolve() != study_path("study"):
        command.append(str(Path(root).resolve()))
    return shlex.join(command) + " --trial "
