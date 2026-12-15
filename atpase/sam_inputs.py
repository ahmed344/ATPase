"""Integrity checks shared by typing and the Bayesian input reader."""
import hashlib
import json

import pandas as pd

from atpase.storage import digest


def verify_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum differs from publication: {path}")


def verified_csv(path, expected, **kwargs):
    # Read the same opened file that was hashed, including during atomic publication.
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum differs from publication: {path}")
        stream.seek(0)
        return pd.read_csv(stream, float_precision="round_trip", **kwargs)


def fast_myo_tables(root, config):
    verification = (root / "verification.json").read_bytes()
    proof = json.loads(verification)["primary_sha256"]
    tables = []
    for name in ("sections.csv", "fibers.csv"):
        frame = verified_csv(root / name, proof[name])
        tables.append(frame.loc[frame.stain == "Fast Myo"].reset_index(drop=True))
    sections, fibers = tables
    counts = fibers.groupby("image_id").size()
    if (len(sections) != config["reference_sections"]["Fast Myo"]
            or len(fibers) != config["reference_fibers"]["Fast Myo"]
            or not sections.image_id.is_unique or not counts.index.isin(sections.image_id).all()
            or not sections.image_id.map(counts).fillna(0).astype(int).equals(sections.n_fibers)
            or fibers.duplicated(["image_id", "label"]).any()):
        raise ValueError("Primary Fast Myo label or section inventory differs")
    return sections, fibers, proof, hashlib.sha256(verification).hexdigest()


def original_fast_myo_binding(archive, config, sections, fibers, proof):
    """Recover the original combined-table binding only for identical Fast Myo inputs."""
    if not (archive / "verification.json").is_file():
        return None
    old_sections, old_fibers, old_proof, old_hash = fast_myo_tables(archive, config)
    if not old_sections.equals(sections) or not old_fibers.equals(fibers):
        return None
    for ident in sections.image_id:
        for name in ("section.json", "fibers.ome.tif", "measurements.csv"):
            key = f"images/Fast_Myo/{ident}/{name}"
            if old_proof[key] != proof[key]:
                return None
    return {k: old_proof[k] for k in ("fibers.csv", "sections.csv")}, old_hash


def typing_settings(cfg):
    keys = ("envelope_sample_um", "envelope_closing_um", "glass_percentile", "glass_contrast",
            "glass_opening_um", "interior_um")
    score = cfg.get("extension", {}).get("color_score", "blue-minus-red")
    if score not in ("blue-minus-red", "log((B+1)/(R+1))"):
        raise ValueError(f"Unknown color score {score}")
    return {"classifier": f"local {score}; light type 1, dark type 2 (fast myosin)",
            "typing": cfg["typing"], "measurement": {k: cfg["measurement"][k] for k in keys}}
