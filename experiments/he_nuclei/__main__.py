"""Blinded H&E nuclear detection benchmark."""
import argparse
from pathlib import Path

from atpase.config import parse_args
from .detectors import METHODS
from .fields import cfg, checked_fields, inventory, prepare, root
from .reference import checked_reference, lock_reference, resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","tune","infer","evaluate","verify"))
    parser.add_argument("--method",choices=METHODS,help="select one detector for tuning or inference")
    parser.add_argument("--marks",type=Path,help="blinded field records in JSON Lines format for prepare")
    args = parse_args(parser)
    if args.method and args.action not in ("tune","infer"):
        parser.error("--method applies to tune and infer")
    if args.marks and args.action != "prepare":
        parser.error("--marks applies to prepare")
    resources()
    data = inventory(deep=args.action in ("prepare","infer","verify"))
    if args.action == "prepare":
        fields = prepare(data)
        source = args.marks or root()/cfg()["visual_marks"]
        if args.marks or source.exists():
            print("Locked visual reference",lock_reference(fields,source))
        else:
            print(f"Prepared {len(fields)} blinded fields in {root()/'fields/blind'}. "
                  f"Supply the visual decisions with prepare --marks to lock the reference.")
        return
    fields = checked_fields(data)
    lock = checked_reference(fields)
    methods = [args.method] if args.method else METHODS
    from .search import frozen, tune
    if args.action == "tune":
        for m in methods:
            tune(m,data,fields,lock)
        return
    records = {m:frozen(m,lock) for m in METHODS}
    if args.action == "infer":
        from .inference import infer_section
        for m in methods:
            for ident,section in data.items():
                for v in ("tuned","baseline"):
                    infer_section(m,v,ident,section,records[m])
    elif args.action == "evaluate":
        from .evaluation import evaluate
        evaluate(data,fields,records)
    else:
        from .verify import verify
        verify(data,fields,records)


if __name__ == "__main__":
    main()
