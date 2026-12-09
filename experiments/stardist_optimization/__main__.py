"""Run the blinded, section-specific H&E StarDist optimization experiment."""
import argparse
import fcntl
from pathlib import Path

from atpase.config import parse_args, study_path
from atpase.sam_inputs import verify_hash
from experiments.he_nuclei import fields as original
from experiments.he_nuclei.reference import checked_reference, resources
from .adjudication import lock_rereads, prepare_rereads
from .defects import freeze, prepare, root
from .detection import infer, tune
from .evaluation import publish, verify
from .fields import fresh_fields, lock_fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","fields","tune","infer","rereads","evaluate","verify","run"))
    parser.add_argument("--defect-decisions",type=Path,help="anonymous section and candidate decisions (JSON)")
    parser.add_argument("--marks",type=Path,help="independent fresh-field visual center annotations (JSONL)")
    parser.add_argument("--reread-decisions",type=Path,help="blinded dispute and control decisions (JSON)")
    args = parse_args(parser)
    resources()
    if root().resolve()==original.root().resolve() or root().resolve().is_relative_to(original.root().resolve()):
        raise ValueError("Choose a separate optimization experiment directory")
    root().mkdir(parents=True,exist_ok=True)
    with (root()/"experiment.lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        run(args)


def run(args):
    action = args.action
    data = original.inventory(deep=action in ("prepare","verify","run"))
    old = original.checked_fields(data)
    original_lock = checked_reference(old)
    if original.read_json(original.root()/"frozen/stardist.json")["reference_lock"]!=original_lock:
        raise ValueError("Current detector and original reference differ")
    prepare(data)
    if action=="prepare":
        print(root()/"defect_review/blind")
        return
    decisions = args.defect_decisions or root()/"defect_decisions.json"
    if action=="run" and not decisions.is_file() and not (root()/"defects").exists():
        print("Review the anonymous overviews and native patches in",root()/"defect_review/blind")
        return
    if decisions.exists() or not (root()/"defects").exists():
        freeze(data,decisions)
    defects = original.read_json(root()/"defects/lock.json")
    if set(defects["sections"])!=set(data):
        raise ValueError("Require one frozen defect mask per section")
    for ident,files in defects["sections"].items():
        for name,sha in files.items():
            verify_hash(root()/"defects"/ident/name,sha)
    fresh = fresh_fields(data,old)
    marks = args.marks or root()/"fresh_marks.jsonl"
    if marks.exists():
        lock_fresh(fresh,marks)
    if action=="fields":
        print(root()/"fresh_fields/blind")
        return
    if action in ("run","tune"):
        tune(data,old)
        if action=="tune":
            return
    if action in ("run","infer"):
        infer(data)
        if action=="infer":
            return
    if action=="run" and not (root()/"fresh_reference/lock.json").exists():
        print("Fresh-field visual annotations required for scoring",root()/"fresh_fields/blind")
        return
    ref = original.read_json(root()/"fresh_reference/lock.json")
    if set(ref["files"])!={f["id"] for f in fresh}:
        raise ValueError("Incomplete fresh reference")
    verify_hash(root()/"fresh_fields/manifest.json",ref["manifest"])
    for fid,sha in ref["files"].items():
        verify_hash(root()/"fresh_reference"/(fid+".json"),sha)
    probes = prepare_rereads(data,old,fresh)
    decisions = args.reread_decisions or root()/"reread_decisions.json"
    if decisions.exists():
        lock_rereads(probes,decisions)
    if action=="rereads" or (action=="run" and not (root()/"adjudication/lock.json").exists()):
        print("Blinded reread crops",len(probes["items"]),root()/"rereads/blind")
        return
    if action in ("run","evaluate"):
        publish(data,old,fresh)
    if action in ("run","verify"):
        verify(data,old,fresh)
    print(root()/"evaluation/report.html")


if __name__=="__main__":
    main()

