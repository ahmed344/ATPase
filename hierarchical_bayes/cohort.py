"""Read the published labels and check the fiber → section → person → group hierarchy."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import yaml

from atpase.config import load_config

DEFAULT = Path(__file__).with_name("config.yaml")
METRICS = {"area_um2": ("Cross-sectional area", "µm²"), "min_feret_um": ("Minimum Feret diameter", "µm")}
TYPES = ("type_1", "type_2", "unresolved")
GROUPS = ("Control", "Patient")
TYPE_COMPARISONS = {
    "type_1_vs_type_2_patients": ("Patient", "Patients"),
    "type_1_vs_type_2_controls": ("Control", "Controls"),
    "type_1_vs_type_2_all": (None, "All participants"),
}
MODES = ("all", "typed")
FITS = tuple((metric, mode) for metric in METRICS for mode in MODES)


@dataclass
class Analysis:
    config: dict
    fibers: pd.DataFrame
    coverage: pd.DataFrame
    output: Path
    effective: dict
    superplot_colors: dict[str, str]

    @property
    def people_per_group(self):
        return self.coverage.groupby("group").person.nunique()


def validate_frames(fibers, sections, specimens):
    sections = sections.copy()
    if sections.image_id.isna().any() or not sections.image_id.is_unique:
        raise ValueError("Missing or repeated section identifier")
    expected_ids = sections.source_slide + "__" + sections.crop.str.removesuffix(".ome.tiff")
    if not sections.image_id.equals(expected_ids):
        raise ValueError("Section identifier disagrees with source slide or crop")
    sections["person"] = sections.source_slide.str.split().str[0]
    if set(sections.person) != set(specimens):
        raise ValueError("Published sections disagree with configured specimens")
    sections["group"] = sections.person.map({k: v[0] for k, v in specimens.items()})
    if set(sections.group) != set(GROUPS):
        raise ValueError("Expected Patient and Control groups")
    if fibers.duplicated(["image_id", "label"]).any() or fibers.label.isna().any() or not (
        (fibers.label > 0) & (fibers.label % 1 == 0)
    ).all():
        raise ValueError("Expected unique positive integer labels within each section")
    if not fibers.fiber_type.isin(TYPES).all():
        raise ValueError("Missing or unknown fiber type")
    values = fibers[list(METRICS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Both fiber measurements must be positive and finite")
    counts = fibers.groupby("image_id").size().reindex(sections.image_id, fill_value=0)
    if len(fibers) != counts.sum() or not np.array_equal(counts, sections.n_fibers):
        raise ValueError("Fiber counts disagree with the published section inventory")
    fibers = fibers.merge(sections[["image_id", "person", "group"]], on="image_id", validate="many_to_one")
    levels = ["group", "person", "image_id"]
    coverage = fibers.groupby(levels + ["fiber_type"]).size().unstack(fill_value=0)
    coverage = coverage.reindex(columns=TYPES, fill_value=0)
    coverage["all"] = coverage.sum(axis=1)
    coverage["unresolved_pct"] = 100 * coverage.unresolved / coverage["all"]
    return fibers, coverage.reset_index()


def selected_specimens(cfg, specimens):
    """Resolve the comparison roster in the study's display order."""
    if "participants" not in cfg:
        return specimens
    participants = cfg["participants"]
    groups = {"patients": "Patient", "controls": "Control"}
    if not isinstance(participants, dict) or participants.keys() != groups.keys():
        raise ValueError("participants must contain both patients and controls lists")
    selected = set()
    for key, group in groups.items():
        people = participants[key]
        if not isinstance(people, list) or not all(isinstance(p, str) for p in people):
            raise ValueError(f"participants.{key} must be a list of specimen IDs")
        for person in people:
            if person in selected:
                raise ValueError(f"Duplicate participant: {person}")
            if person not in specimens:
                raise ValueError(f"Unknown participant: {person}")
            assigned_group = specimens[person][0]
            if assigned_group != group:
                raise ValueError(f"{person} is assigned to {assigned_group} in the study and appears in participants.{key}")
            selected.add(person)
    return {person: entry for person, entry in specimens.items() if person in selected}


def read_analysis(filename=DEFAULT):
    filename = Path(filename).resolve()
    cfg = yaml.safe_load(filename.read_text())
    validate_settings(cfg)
    study = load_config(filename.parent / cfg["study_config"])
    source = study.path(cfg["input"])
    output = (study.path("results") / cfg["output"]).resolve()
    files = [source / name for name in ("typed_fibers.csv", "sections.csv", "completed.json")]
    fibers = pd.read_csv(files[0], usecols=["image_id", "label", "fiber_type", *METRICS])
    sections = pd.read_csv(files[1])
    completed = json.loads(files[2].read_text())
    if len(fibers) != completed["accepted"] or len(sections) != completed["sections"]:
        raise ValueError("Input tables disagree with the published completion record")
    registry = study.values["specimens"]
    fibers, coverage = validate_frames(fibers, sections, registry)
    specimens = selected_specimens(cfg, registry)
    if specimens.keys() != registry.keys():
        fibers = fibers.loc[fibers.person.isin(specimens)].reset_index(drop=True)
        coverage = coverage.loc[coverage.person.isin(specimens)].reset_index(drop=True)
        grouped_ids = sorted((group, person) for person, (group, _) in specimens.items())
        digest = hashlib.sha256(json.dumps(grouped_ids).encode()).hexdigest()[:12]
        output = output.with_name(f"{output.name}_subset_{digest}")
    missing = specimens.keys() - set(coverage.person)
    if missing:
        raise ValueError(f"No accepted fibers for selected participants: {', '.join(sorted(missing))}")
    for mode in MODES:
        subset = select_fibers(fibers, mode)
        strata = ["group", "fiber_type"] if mode == "typed" else ["group"]
        counts = subset.groupby(strata).person.nunique()
        if len(counts) != (4 if mode == "typed" else 2) or (counts < 2).any():
            raise ValueError(f"{mode} requires at least two contributing people per group"
                             + (" within each resolved fiber type" if mode == "typed" else ""))
    # The specimen mapping already records exactly who entered the fit and their groups.
    # Using it for run identity also matches full-cohort records saved before list selection.
    fit_config = {key: value for key, value in cfg.items() if key != "participants"}
    effective = dict(analysis=fit_config, specimens=specimens, native=str(source), output=str(output),
                     study_config=str(study.filename), cpu_limit=study.values["runtime"]["cpu_limit"],
                     memory_gb=study.values["runtime"]["memory_gb"],
                     sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    # Keep display colors independent of the settings bound to the saved posterior.
    overrides = study.values.get("superplot_colors", {})
    superplot_colors = {person: overrides.get(person, color) for person, (_, color) in specimens.items()}
    return Analysis(cfg, fibers, coverage, output, effective, superplot_colors)


def validate_settings(cfg):
    sampling, diagnostics = cfg["sampling"], cfg["diagnostics"]
    if sampling["chains"] < 2 or sampling["concurrent_fits"] < 1 or sampling["max_depth"] < 1:
        raise ValueError("Sampling requires multiple chains and positive process and tree-depth limits")
    if sampling["memory_per_fit_gb"] <= 0 or min(cfg["priors"].values()) <= 0:
        raise ValueError("Memory and prior scales must be positive")
    attempts = sampling["attempts"]
    if len(attempts) < 2:
        raise ValueError("Configure an initial fit and at least one increased sampling attempt")
    for i, current in enumerate(attempts):
        if current["draws"] < 4 or current["tune"] < 1 or not 0 < current["target_accept"] < 1:
            raise ValueError("Invalid NUTS schedule")
        if i and any(current[key] <= attempts[i - 1][key] for key in ("draws", "tune", "target_accept")):
            raise ValueError("Each retry must increase draws, tune and target_accept")
    if (diagnostics["max_rhat"] < 1 or diagnostics["min_ess"] <= 0 or diagnostics["min_bfmi"] <= 0 or
            diagnostics["predictive_draws"] < 2):
        raise ValueError("Invalid convergence or predictive-check configuration")


def select_fibers(fibers, mode):
    return fibers.loc[fibers.fiber_type != "unresolved"] if mode == "typed" else fibers
