"""Relocate historical Fast Myo runs on the study filesystem, retaining their hard links."""
import argparse
from contextlib import contextmanager
import csv
import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from atpase.config import bind_run, parse_args, replay_command, study_path


# Scientific settings used by the archived pre-configuration runs.
HISTORICAL_METHODS = {
    "search": "646979180ea3a30b264178bf99d30fbf02904d9077a8a8c464d28db5dc317306",
    "native": "1ea3bfbfa016461d24678ee87b144163b271612e8b059dd396dde94b84cd1aa4",
    "highres": "f7dd482d84b306cd30353ce41440278e9b13acf01f151f6f6cf416f3ddf41de6",
}

LEGACY = {
    "Fast_Myo_analysis": "analysis_original",
    "Fast_Myo_analysis_v2": "analysis",
    "Fast_Myo_typing": "typing",
    "Fast_Myo_color": "color",
    "Fast_Myo_color_review": "color_review",
    "Fast_Myo_native": "native",
    "Fast_Myo_C1_pilot": "pilot",
    "Fast_Myo_C1_highres": "highres",
    "Fast_Myo_native_search": "search",
}


@contextmanager
def replacement(path):
    """Publish a complete file even if a metadata repair is interrupted."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            yield out
            out.close()
            temp.chmod(path.stat().st_mode)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def repair_search(search, root):
    selection = search / "selection.json"
    if selection.is_file():
        record = json.loads(selection.read_text())
        source = Path(record["source"])
        if source.is_absolute() or "Fast_Myo_native_search" in source.parts:
            # Historical selections stored a working-directory-relative (or absolute) result path.
            if "Fast_Myo_native_search" in source.parts:
                source = Path(*source.parts[source.parts.index("Fast_Myo_native_search") + 1:])
            else:
                source = source.relative_to(search)
        if not (search / source).is_dir():
            raise FileNotFoundError(search / source)
        if str(source) != record["source"]:
            record["source"] = str(source)
            with replacement(selection) as out:
                json.dump(record, out, indent=2)
                out.write("\n")
    for filename in ("good_candidates.csv", "candidate_shortlist.csv"):
        path = search / filename
        if path.is_file():
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                columns = reader.fieldnames
                rows = list(reader)
            prefix = replay_command(root)
            if any(row["reproduce"] != prefix + row["trial"] for row in rows):
                for row in rows:
                    row["reproduce"] = prefix + row["trial"]
                with replacement(path) as out:
                    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)


def repair_report(native, search):
    report = native / "report.html"
    if report.is_file():
        text = report.read_text()
        link = quote(os.path.relpath(search / "report.html", native))
        fixed = text.replace('href="../Fast_Myo_native_search/report.html"', f'href="{link}"')
        if fixed != text:
            with replacement(report) as out:
                out.write(fixed)


def migration_paths(root):
    root = Path(root).resolve()
    results = study_path("results", root).resolve()
    sources = [root / name for name in LEGACY]
    inputs = [study_path(key, root).resolve() for key in ("raw", "processed")]
    if results == root or any(results.is_relative_to(p) or p.is_relative_to(results) for p in sources + inputs):
        raise ValueError(f"Choose a separate results directory: {results}")
    moves = {}
    for old, key in LEGACY.items():
        dest = study_path(key, root)
        moves[root / old] = dest
        for backup in root.glob(old + "_previous_*"):
            moves[backup] = dest.with_name(dest.name + backup.name[len(old):])
    destinations = [d.resolve() for d in moves.values()]
    if len(set(destinations)) != len(destinations):
        raise ValueError("Multiple run directories have the same configured destination")
    for (src, dest), resolved in zip(moves.items(), destinations):
        if resolved == results or not resolved.is_relative_to(results) or any(
                resolved.is_relative_to(d) for d in destinations if resolved != d):
            raise ValueError(f"Invalid or nested destination: {dest}")
        if src.is_symlink() or dest.is_symlink() or (src.exists() and not src.is_dir()):
            raise ValueError(f"Expected ordinary run directories: {src}, {dest}")
        if (src.exists() and dest.exists()) or (dest.exists() and not dest.is_dir()):
            raise FileExistsError(f"Conflicting destination for {src}: {dest}")
    return moves


def migrate(root):
    root = Path(root).resolve()
    # Serialize migrations without modifying the study root or creating a lock in Raw.
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        moves = migration_paths(root)
        for src, dest in moves.items():
            if src.is_dir():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src.rename(dest)
                print(f"{src.name} -> {dest}")
        search = study_path("search", root)
        native = study_path("native", root)
        repair_search(search, root)
        repair_report(native, search)
        # Backups retain their own selection and commands, and link to the current search.
        for backup in search.parent.glob(search.name + "_previous_*"):
            repair_search(backup, root)
        for backup in native.parent.glob(native.name + "_previous_*"):
            repair_report(backup, search)
        for key, sentinel in (("search", "start.json"), ("native", "work"), ("highres", "review")):
            directory = study_path(key, root)
            if (directory / sentinel).exists():
                bind_run(directory, key, root, historical_method=HISTORICAL_METHODS[key])
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path)
    args = parse_args(parser)
    migrate(args.root or study_path("study"))
