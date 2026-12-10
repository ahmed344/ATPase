"""Verify the complete H&E position publication before selecting participants."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from atpase.config import load_config
from atpase.he_nuclear_internalization import COUNTS, summary
from atpase.sam_inputs import verified_csv, verify_hash
from atpase.storage import digest
from experiments.he_nuclei.fields import fingerprint


@dataclass
class NuclearData:
    fibers: pd.DataFrame
    sections: pd.DataFrame
    cutoffs: tuple
    audit: tuple
    source: Path
    hashes: dict


def fiber_status(fibers, cutoff):
    """A confirmed positive takes precedence over remaining unresolved overlaps."""
    return np.select([fibers.reason.ne(""), fibers.minimum.le(cutoff), fibers.unresolved.gt(0)],
                     ["excluded", "positive", "indeterminate"], default="negative")


def reconcile_section(fibers, pairs, person, section, cutoff):
    for frame, keys in [(fibers, ["label"]), (pairs, ["fiber_label", "nucleus_label"])]:
        if (not frame.participant.eq(person).all() or not frame.section.eq(section).all()
                or frame.duplicated(keys).any() or not (frame[keys].gt(0) & frame[keys].mod(1).eq(0)).all().all()):
            raise ValueError(f"Invalid H&E labels or section assignment in {section}")
    scored = pairs.position.isin(["internalized", "peripheral"])
    if (not pairs.fiber_label.isin(fibers.label).all() or not pairs.position.isin(COUNTS).all()
            or not pairs.ratio.notna().equals(scored) or not pairs.loc[scored, "ratio"].between(0, 1).all()
            or not pairs.ratio.le(cutoff).equals(pairs.position.eq("internalized"))):
        raise ValueError(f"Invalid H&E overlap or radial classification in {section}")
    counts = pd.crosstab(pairs.fiber_label, pairs.position).reindex(index=fibers.label, columns=COUNTS, fill_value=0)
    if not np.array_equal(counts, fibers[COUNTS]):
        raise ValueError(f"Fiber and overlap denominators differ in {section}")
    result = fibers.copy()
    result["minimum"] = result.label.map(pairs.groupby("fiber_label").ratio.min())
    result["scored"] = result.internalized + result.peripheral
    result["radial_eligible"] = result.reason.eq("") & result.unresolved.eq(0) & result.scored.gt(0)
    if (not np.array_equal(fiber_status(result, cutoff), fibers.status)
            or (result.reason.ne("") & (result.scored + result.unresolved).gt(0)).any()):
        raise ValueError(f"Published H&E fiber status differs in {section}")
    return result


def read_nuclear(a, study=None):
    study = study or load_config(a.effective["study_config"])
    cfg = a.config["nuclear"]
    root = study.path(cfg["input"])
    cutoff = study.values["he_nuclear_internalization"]["threshold"]
    cutoffs = (cutoff, *cfg["sensitivity_cutoffs"])
    if len(set(cutoffs)) != len(cutoffs) or not all(0 < c < 1 for c in cutoffs):
        raise ValueError("H&E cutoffs must be distinct and inside (0, 1)")
    for name, value in cfg["priors"].items():
        if not np.isfinite(value) or (name != "log_precision_mean" and value <= 0):
            raise ValueError(f"Invalid H&E prior for {name}")
    pub = root / "publication"
    proof = json.loads((root / "verification.json").read_text())
    verify_hash(pub / "manifest.json", proof["publication"])
    manifest = json.loads((pub / "manifest.json").read_text())
    sections, people, audit = [verified_csv(pub / name, manifest["sha256"][name])
                              for name in ("sections.csv", "participants.csv", "audit.csv")]
    verify_hash(pub / "report.html", manifest["sha256"]["report.html"])
    if (len(sections) != study.values["sam_publication"]["reference_sections"]["H&E"]
            or not sections.section.is_unique or set(sections.participant) != set(study.values["specimens"])
            or not sections.section.str.split().str[0].equals(sections.participant)
            or not people.participant.is_unique or set(people.participant) != set(sections.participant)):
        raise ValueError("Unexpected H&E section or participant inventory")
    # Reconstruct the verified publisher's binding from every section, including unselected people.
    section_hashes = {s: digest(root / "sections" / s / "section.json") for s in sections.section}
    comparison = root / "myoquant_comparison/comparison.json"
    binding = fingerprint([digest(comparison) if comparison.is_file() else None, digest(root / "qc/lock.json"),
                           digest(root / "audit_decisions.json"), section_hashes,
                           digest(Path(__file__).resolve().parents[1] / "atpase/he_position_report.py")])
    if binding != manifest["binding"]:
        raise ValueError("H&E sections or review differ from the verified publication")
    pieces, rows = [], []
    for row in sections.itertuples():
        folder = root / "sections" / row.section
        meta = json.loads((folder / "section.json").read_text())
        f = verified_csv(folder / "fibers.csv", meta["sha256"]["fibers.csv"], keep_default_na=False)
        p = verified_csv(folder / "overlaps.csv", meta["sha256"]["overlaps.csv"],
                         usecols=["participant", "section", "fiber_label", "nucleus_label", "position", "ratio"])
        frame = reconcile_section(f, p, row.participant, row.section, cutoff)
        counts = summary(f, p)
        if counts != meta["counts"] or any(getattr(row, k) != v for k, v in counts.items()):
            raise ValueError(f"H&E section denominators differ in {row.section}")
        rows.append(dict(participant=row.participant, **counts))
        pieces.append(frame)
    totals = pd.DataFrame(rows).groupby("participant").sum()
    pd.testing.assert_frame_equal(totals, people.set_index("participant")[totals.columns].sort_index(),
                                  check_dtype=False)
    agreements = audit.position.eq(audit.visual_call)
    if (not agreements.equals(audit.agreement) or len(audit) != proof["audit_fields"]
            or int(agreements.sum()) != proof["agree"] or len(sections) != proof["sections"]
            or len(people) != proof["participants"] or totals.benchmark.sum() != proof["benchmark"]
            or proof["benchmark"] != study.values["he_nuclei"]["eligible_count"]):
        raise ValueError("H&E audit or study denominator disagrees with verification")
    near = agreements.loc[audit.stratum.eq("near threshold")]
    fibers = pd.concat(pieces, ignore_index=True)
    roster = a.effective["specimens"]
    sections = sections.loc[sections.participant.isin(roster)].copy().reset_index(drop=True)
    sections["group"] = sections.participant.map({p: g for p, (g, _) in roster.items()})
    fibers = fibers.loc[fibers.participant.isin(roster)].reset_index(drop=True)
    return NuclearData(fibers, sections, cutoffs, (int(near.sum()), len(near)), root,
                       {"verification.json": digest(root / "verification.json"),
                        "publication/manifest.json": proof["publication"], "sections": section_hashes})
