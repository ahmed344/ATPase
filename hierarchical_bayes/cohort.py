"""Read the published labels and check the fiber → section → person → group hierarchy."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import yaml
from atpase.tissues import image_id

from atpase.config import load_config
from atpase.sam_inputs import fast_myo_tables, original_fast_myo_binding, typing_settings, verified_csv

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
    expected_ids = pd.Series([image_id(Path(slide) / crop) for slide, crop in zip(sections.source_slide, sections.crop)],
                             index=sections.index)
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
    coverage = coverage.reindex(index=pd.MultiIndex.from_frame(sections[levels]), columns=TYPES, fill_value=0)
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


def read_analysis(filename=DEFAULT, *, study=None, participants=None):
    filename = Path(filename).resolve()
    cfg = yaml.safe_load(filename.read_text())
    if participants is not None:
        cfg["participants"] = participants
    if "nuclear" not in cfg:
        # Older morphology configurations share the published nuclear-analysis defaults.
        cfg["nuclear"] = yaml.safe_load(DEFAULT.read_text())["nuclear"]
    elif "central_cutoff" not in cfg["nuclear"]:
        cfg["nuclear"]["central_cutoff"] = yaml.safe_load(DEFAULT.read_text())["nuclear"]["central_cutoff"]
    validate_settings(cfg)
    if study is None:
        study = load_config(filename.parent / cfg["study_config"])
    source = study.path(cfg["input"])
    output = (study.path("results") / cfg["output"]).resolve()
    typing = study.path(cfg["typing_input"])
    sections, primary, proof, verification_hash = fast_myo_tables(source, study.values["sam_publication"])
    provenance_bytes = (typing / "provenance.json").read_bytes()
    provenance = json.loads(provenance_bytes)
    if any(provenance["primary_sha256"][k] != proof[k] for k in ("sections.csv", "fibers.csv")):
        # Legacy typing and posterior signatures bind the combined two-stain tables.
        # Verify the original publication and prove equivalence of every Fast Myo input.
        binding = original_fast_myo_binding(study.path("sam_before_he_cleanup"),
                                            study.values["sam_publication"], sections, primary, proof)
        if binding is None or binding[0] != provenance["primary_sha256"]:
            raise ValueError("Typing used different published Fast Myo measurements")
        verification_hash = binding[1]
    if provenance["settings"] != typing_settings(study.values):
        raise ValueError("Typing settings differ from the study configuration")
    if set(provenance["sections"]) != set(sections.image_id):
        raise ValueError("Typing provenance and primary section inventory differ")
    for ident, record in provenance["sections"].items():
        for name in ("section.json", "fibers.ome.tif", "measurements.csv"):
            if record["sha256"][name] != proof[f"images/Fast_Myo/{ident}/{name}"]:
                raise ValueError(f"Typing used different section inputs: {ident}/{name}")
    keys = ["image_id", "label"]
    calls = verified_csv(typing / "typed_fibers.csv", provenance["typed_fibers_sha256"], keep_default_na=False,
                         usecols=[*keys, *METRICS, "fiber_type", "unresolved_reason"])
    if (calls.fiber_type.eq("unresolved") != calls.unresolved_reason.ne("")).any():
        raise ValueError("Unresolved calls require a reason")
    primary = primary.set_index(keys, verify_integrity=True).sort_index()
    calls = calls.set_index(keys, verify_integrity=True).sort_index()
    if not primary[list(METRICS)].equals(calls[list(METRICS)]):
        raise ValueError("Typing labels or calibrated measurements differ from primary SAM fibers")
    fibers = primary[list(METRICS)].join(calls.fiber_type).reset_index()
    sections[["source_slide", "crop"]] = sections.image_id.str.rsplit("__", n=1, expand=True)
    sections["crop"] += ".ome.tiff"
    registry = study.values["specimens"]
    expected_person = sections.source_slide.str.split().str[0]
    expected_group = expected_person.map({p: g for p, (g, _) in registry.items()})
    assignment = sections.set_index("image_id")
    fiber_sections = primary.index.get_level_values("image_id")
    if (not sections.specimen.equals(expected_person) or not sections.group.equals(expected_group)
            or not np.array_equal(primary.specimen, fiber_sections.map(assignment.specimen))
            or not np.array_equal(primary.group, fiber_sections.map(assignment.group))):
        raise ValueError("Published SAM specimen or group differs from the study roster")
    fibers, coverage = validate_frames(fibers, sections, registry)
    specimens = selected_specimens(cfg, registry)
    if specimens.keys() != registry.keys():
        fibers = fibers.loc[fibers.person.isin(specimens)].reset_index(drop=True)
        coverage = coverage.loc[coverage.person.isin(specimens)].reset_index(drop=True)
        grouped_ids = sorted((group, person) for person, (group, _) in specimens.items())
        roster_digest = hashlib.sha256(json.dumps(grouped_ids).encode()).hexdigest()[:12]
        output = output.with_name(f"{output.name}_subset_{roster_digest}")
    missing = specimens.keys() - set(fibers.person)
    if missing:
        raise ValueError(f"No accepted fibers for selected participants: {', '.join(sorted(missing))}")
    for mode in MODES:
        subset = select_fibers(fibers, mode)
        strata = ["group", "fiber_type"] if mode == "typed" else ["group"]
        counts = subset.groupby(strata).person.nunique()
        if len(counts) != (4 if mode == "typed" else 2) or (counts < 2).any():
            raise ValueError(f"{mode} requires at least two contributing people per group"
                             + (" within each resolved fiber type" if mode == "typed" else ""))
    # H&E has its own verified inputs, model settings and posterior binding.
    fit_config = {key: value for key, value in cfg.items() if key not in ("participants", "nuclear")}
    effective = dict(analysis=fit_config, specimens=specimens, primary=str(source), typing=str(typing),
                     typing_settings=provenance["settings"], output=str(output),
                     study_config=str(study.filename), cpu_limit=study.values["runtime"]["cpu_limit"],
                     memory_gb=study.values["runtime"]["memory_gb"],
                     sha256={**provenance["primary_sha256"], "typed_fibers.csv": provenance["typed_fibers_sha256"],
                             "provenance.json": hashlib.sha256(provenance_bytes).hexdigest(),
                             "verification.json": verification_hash})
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
