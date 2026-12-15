"""Run individual stages of the dated extension with the study configuration."""

import argparse
from copy import deepcopy

import yaml

from atpase import expanded, stain_qc
from atpase import expanded_nuclei as nuclei
from atpase import expanded_review as review
from atpase.config import DEFAULT_CONFIG, activate, load_config
from atpase.expanded import ORIGINAL, RUN
from experiments.stardist_optimization import defects


def original_config():
    """Point the age refit and historical replay at separate destinations."""
    RUN.mkdir(exist_ok=True)
    source = deepcopy(ORIGINAL.values)
    source["paths"]["study"] = str(ORIGINAL.path("study"))
    source["runtime"]["jobs"] = min(3, source["runtime"]["cpu_limit"])
    source["paths"]["main"].update(
        age_matched=str(RUN / "main/Cellpose_SAM_age_matched"), sam_he_review_stage=str(RUN / "original_replay")
    )
    age = yaml.safe_load((DEFAULT_CONFIG.parent / "hierarchical_bayes/config.yaml").read_text())
    age["study_config"] = "original.yaml"
    for name, value in (("original.yaml", source), ("age.yaml", age)):
        path = RUN / name
        if path.exists():
            if yaml.safe_load(path.read_text()) != value:
                raise ValueError(f"Different historical settings in {path}")
        else:
            path.write_text(yaml.safe_dump(value, sort_keys=False))
    review.copied(
        ORIGINAL.path("cellpose_analysis") / "reviewed/small_profiles",
        RUN / "original_replay/reviewed/small_profiles",
    )


def publish_reviews():
    review.record_panels()
    review.record_small()
    review.publish()


def color_fields():
    stain_qc.measure_all()
    stain_qc.blind()
    stain_qc.render_stain()
    stain_qc.discordant()


def color_models():
    from atpase.stain_report import report

    stain_qc.publish_typing()
    stain_qc.fit_morphology()
    stain_qc.inspect_c5()
    report()


def defect_fields():
    nuclei.setup()
    defects.prepare(nuclei.new_data())


def position_fields():
    nuclei.setup()
    defects.freeze(nuclei.new_data(), defects.root() / "defect_decisions.json")
    nuclei.detect_all()
    nuclei.prepare_review()
    nuclei.preserve_positions()


def measure():
    nuclei.record_fields()
    nuclei.measure_new()
    nuclei.audit_sheets()


def positions():
    nuclei.record_audit()
    nuclei.publish_positions()


def main():
    actions = {
        "original": original_config,
        "segment": expanded.segment,
        "panels": review.stage,
        "publish": publish_reviews,
        "color-fields": color_fields,
        "color-models": color_models,
        "defect-fields": defect_fields,
        "position-fields": position_fields,
        "measure": measure,
        "positions": positions,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=actions)
    action = parser.parse_args().stage
    if action not in ("original", "segment"):
        activate(load_config(RUN / "config.yaml"))
    actions[action]()


if __name__ == "__main__":
    main()
