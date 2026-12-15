"""Prepare the 15 December roster while keeping the verified inventory read-only."""

import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from atpase.config import load_config
from atpase.expanded import ORIGINAL, RUN as ARCHIVE
from atpase.sam_inputs import verify_hash
from atpase.storage import digest

RUN = ORIGINAL.path("results") / "20261215_C2-C3_C5-C6"
SNAPSHOT = RUN / "metadata/ASCC3_sample_metadata.original.csv"
NOTE = "Excluded from statistical analysis due to insufficient biopsy quality."
ROSTER = {"patients": ["P1", "P2", "P3", "P10"], "controls": ["C2", "C3", "C5", "C6"]}


def revised_metadata(raw):
    """Change one Notes cell, retaining the original line endings and all other fields."""
    text = raw.decode("utf-8")
    lines = text.splitlines(keepends=True)
    reader = csv.DictReader(io.StringIO(text, newline=""))
    fields = reader.fieldnames
    start = reader.line_num
    updated = None
    for row in reader:
        if row["id"] == "C4 P727061":
            if updated is not None or row["Cond"] != "Control" or NOTE in row["Notes"]:
                raise ValueError("Unexpected original C4 metadata")
            row["Notes"] = (row["Notes"] + " " + NOTE).strip()
            last = lines[reader.line_num - 1]
            ending = last[len(last.rstrip("\r\n")):]
            replacement = io.StringIO(newline="")
            csv.DictWriter(replacement, fields, lineterminator=ending).writerow(row)
            updated = "".join(lines[:start] + [replacement.getvalue()] + lines[reader.line_num:])
        start = reader.line_num
    if updated is None:
        raise ValueError("Missing C4 P727061 metadata")
    return updated.encode("utf-8")


def preserve(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Different content already exists at {path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def update_metadata(source, snapshot, expected):
    if not snapshot.exists():
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Original metadata differs from the signed archive")
        preserve(snapshot, raw)
    verify_hash(snapshot, expected)
    preserve(snapshot.with_suffix(".sha256"), f"{expected}  {snapshot.name}\n".encode())
    updated = revised_metadata(snapshot.read_bytes())
    if source.read_bytes() != updated:
        with NamedTemporaryFile(dir=source.parent, delete=False) as tmp:
            tmp.write(updated)
        path = Path(tmp.name)
        try:
            path.chmod(source.stat().st_mode)
            verify_hash(source, expected)
            path.replace(source)
        finally:
            path.unlink(missing_ok=True)
    if source.read_bytes() != updated:
        raise ValueError("Unexpected C4 metadata after update")


def archived_metadata():
    """Resolve the original CSV only after checking the exact change to the live file."""
    expected = json.loads((ARCHIVE / "sources.json").read_text())["metadata"]
    source = ORIGINAL.path("sample_metadata")
    if digest(source) == expected:
        return source
    verify_hash(SNAPSHOT, expected)
    if source.read_bytes() != revised_metadata(SNAPSHOT.read_bytes()):
        raise ValueError("Study metadata changed beyond the approved C4 note")
    return SNAPSHOT


def configurations():
    for name in ("config.yaml", "ratio.yaml"):
        study = load_config(ARCHIVE / name)
        paths = study.values["paths"]
        # Freeze source locations before redirecting the posterior output base.
        for group in ("main", "experiments"):
            paths[group] = {key: str(study.path(key)) for key in paths[group]}
        paths["results"] = str(RUN)
        yield name, study.values
    for name in ("bayes.yaml", "sensitivity.yaml"):
        settings = yaml.safe_load((ARCHIVE / name).read_text())
        settings["participants"]["controls"].remove("C4")
        if settings["participants"] != ROSTER:
            raise ValueError(f"Unexpected archived roster in {name}")
        yield name, settings


def method_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = [
        "atpase/revised.py", "atpase/revised_report.py", "atpase/expanded_report.py",
        "hierarchical_bayes/__main__.py", "hierarchical_bayes/cohort.py",
        "hierarchical_bayes/expanded_outcomes.py", "hierarchical_bayes/stain_sensitivity.py",
        "hierarchical_bayes/contrasts.py", "hierarchical_bayes/figures.py",
        "hierarchical_bayes/diagnostic_plots.py", "hierarchical_bayes/section_plots.py",
        "hierarchical_bayes/report.py", "hierarchical_bayes/nuclear_figures.py",
        "hierarchical_bayes/nuclear_report.py",
    ]
    return {name: digest(root / name) for name in paths}


def prepare():
    proof = json.loads((ARCHIVE / "verification.json").read_text())
    verify_hash(ARCHIVE / "input_check.json", proof["inputs"])
    for name, sha in json.loads((ARCHIVE / "input_check.json").read_text()).items():
        verify_hash(ARCHIVE / name, sha)
    for name, cfg in configurations():
        preserve(RUN / name, yaml.safe_dump(cfg, sort_keys=False).encode())
    expected = json.loads((ARCHIVE / "sources.json").read_text())["metadata"]
    source = ORIGINAL.path("sample_metadata")
    update_metadata(source, SNAPSHOT, expected)
    hashes = {str(p.relative_to(RUN)): digest(p) for p in (SNAPSHOT, *sorted(RUN.glob("*.yaml")))}
    hashes["updated_metadata"] = digest(source)
    hashes["archive_verification"] = digest(ARCHIVE / "verification.json")
    preserve(RUN / "inputs.json", (json.dumps(hashes, indent=2) + "\n").encode())
    print(RUN)


if __name__ == "__main__":
    prepare()
