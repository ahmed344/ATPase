"""Freeze and review a C1 search before handing its selected method to the cohort."""
import json
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd

from atpase.analysis import fast_myo_images, image_id
from atpase.config import config, pilot_id, settings, study_path
from atpase.native import write_json
from atpase.native_review import reviewed, review_sheets
from experiments.native_review import select
from experiments.search_native_fast_myo import active_seconds, coordinate, ranked


def frozen_trial(root):
    """Check elapsed development and freeze times before loading the selected trial."""
    search=study_path("search", root)
    frozen=json.loads((search/'finalist.json').read_text())
    timing=json.loads((search/'start.json').read_text())
    testing_hours=active_seconds(search,ranked(search,False))/3600
    freeze_hours=(frozen['frozen_epoch']-timing['started_epoch'])/3600
    if testing_hours<settings("search")["min_active_hours"] or not settings("search")["min_active_hours"]<=freeze_hours<=settings("search")["max_hours"]:
        raise ValueError(f'Pilot outside the configured testing window. Active {testing_hours:.3f} h, frozen at {freeze_hours:.3f} h.')
    return search/'trials'/frozen['trial']


def review_finalist(root, trial, action):
    search = study_path("search", root)
    if action=='prepare-finalist':
        review_sheets(trial,search/'finalist_review',catalog=search/'candidate_review', root=root)
    elif action=='select':
        reviewed(trial,search/'finalist_review',search/'finalist_reviewed')
        print(select(root))


def follow_experiment(root):
    """Continue through finalized review files, including after a process restart."""
    search=study_path("search", root)
    status=search/'next_stage.json'
    def step(action):
        write_json(status,dict(stage=action,epoch=time.time()))
        subprocess.run([sys.executable, "-u", "-m", "native_myo_cohort", str(root.resolve()), action,
                        "--config", str(config().filename)], cwd=Path(__file__).resolve().parents[1], check=True)
    def ready(folder):
        table=pd.read_csv(folder/'pending.csv')
        return not len(table) or (folder/'decisions.csv').is_file()
    while not (search/'finalist.json').is_file():
        time.sleep(settings("runtime")["finalist_poll_seconds"])
    elapsed=active_seconds(search,ranked(search,False))
    if elapsed<settings("search")["min_active_hours"]*3600:
        coordinate(root,search)
        elapsed=active_seconds(search,ranked(search,False))
    if elapsed<settings("search")["min_active_hours"]*3600:raise RuntimeError('The search has not reached its configured active testing time')
    write_json(search/'active_time.json',dict(active_hours=elapsed/3600,method='Wall-time union of baseline and completed full-resolution trials'))
    if not (search/'selection.json').is_file():
        step('prepare-finalist')
        review=search/'finalist_review'
        write_json(status,dict(stage='finalist visual review',directory=str(review),epoch=time.time()))
        while not ready(review):
            time.sleep(settings("runtime")["review_poll_seconds"])
        step('select')
    step('prepare-cohort')
    paths=[study_path("native", root)/'work'/image_id(c)/'review' for c in fast_myo_images(study_path("processed", root)) if image_id(c)!=pilot_id()]
    while True:
        awaiting=[str(path) for path in paths if not ready(path)]
        write_json(status,dict(stage='cohort visual review',remaining=awaiting,epoch=time.time()))
        if not awaiting:break
        time.sleep(settings("runtime")["review_poll_seconds"])
    step('finish-cohort')
    write_json(status,dict(stage='complete',epoch=time.time()))
