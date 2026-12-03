"""Search full-section native C1 settings. Resume by rerunning the same command."""

import argparse
import csv
from dataclasses import asdict, fields, replace
from itertools import combinations, product
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import shutil
from datetime import datetime, timezone
import sys
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import psutil

from atpase.config import bind_run, config, parse_args, pilot_crop, pilot_id, replay_command, settings, study_path
from atpase.native import Settings, populate, section_candidate, write_json
from experiments.pilot_review import score_reference


NAMES=[f.name for f in fields(Settings)][:6]
ALL_NAMES=[f.name for f in fields(Settings)]
ERRORS=['extra','split','merged_profiles']
COUNTS=['reference_fibers','single','missed','partial','split','merged_profiles','extra','merged_objects']


def reproduce_baseline(root,out):
    import experiments.highres_fast_myo as native
    import tifffile
    out.mkdir(parents=True,exist_ok=True)
    target=out/'baseline'
    if (target/'benchmark.json').is_file():return
    start=time.time()
    if not (out/'start.json').is_file():
        write_json(out/'start.json',dict(started_epoch=start,started_utc=datetime.now(timezone.utc).isoformat()))
    saved=study_path("highres", root)
    info=json.loads((study_path("color", root)/'images'/pilot_id()/'section.json').read_text())
    crop=pilot_crop(root)
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    native.prepare(crop,info,target/'review',settings('runtime')['native_workers'])
    native.prepare(crop,info,target/'review'/'fine',settings('runtime')['native_workers'],True)
    native.prepare_review(root,crop,info,target/'review')
    shutil.copyfile(saved/'review'/'decisions.csv',target/'review'/'decisions.csv')
    native.finish(root,crop,info,target)
    native.prepare_guided(root,crop,info,target)
    shutil.copyfile(saved/'review'/'guided'/'decisions.csv',target/'review'/'guided'/'decisions.csv')
    native.finish(root,crop,info,target,guided=True)
    for name in ('fibers.ome.tif','exclusions.ome.tif'):
        if not np.array_equal(tifffile.imread(saved/'guided'/name),tifffile.imread(target/'guided'/name)):
            raise ValueError(f'The regenerated native baseline differs in {name}')
    write_json(target/'benchmark.json',dict(seconds=time.time()-start,started_epoch=start,
               peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/1e9,exact_mask_match=True))


def design():
    rng=random.Random(settings("search")["random_seed"])
    baseline=Settings()
    single=[replace(baseline,**{k:v}) for k,levels in zip(NAMES,settings("search")["grid"]) for v in levels if v != getattr(baseline,k)]
    remaining=[Settings(*v) for v in product(*settings("search")["grid"]) if Settings(*v) not in [baseline,*single]]
    rng.shuffle(remaining)
    def pairs(s):
        return set(combinations(enumerate(getattr(s,k) for k in NAMES),2))
    universe=set().union(*(pairs(s) for s in remaining))
    pool={s:pairs(s) for s in remaining}
    mixed=[]
    while universe:
        best=max(pool,key=lambda s:len(pool[s]&universe))
        universe-=pool.pop(best)
        mixed.append(best)
    mixed+=list(pool)[:max(0, settings("search")["mixed_trials"]-len(mixed))]
    return [baseline,*single,*mixed],remaining


def run_trial(root,out,s,workers):
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    target=out/'trials'/s.key()
    with populate(target) as stage:
        if stage:
            started=time.time()
            crop=pilot_crop(root)
            mask,table,ratio=section_candidate(root,crop,out/'cache',s,workers,stage)
            reference=json.loads((study_path("pilot", root)/'review'/'reference.json').read_text())
            counts,_=score_reference(reference,{s.key():(mask[::ratio,::ratio],table)},ratio,stage)
            result=counts[COUNTS].sum().astype(int).to_dict()
            result.update(asdict(s),trial=s.key(),accepted=len(table),elapsed_seconds=time.time()-started,
                          peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/1e9,
                          finished_epoch=time.time())
            write_json(stage/'result.json',result)


@lru_cache(maxsize=4096)
def single_marks(path):
    with path.open() as stream:
        return frozenset((r['field'],r['mark']) for r in csv.DictReader(stream) if r['detection']=='single')


def ranked(out, write=True, root=None):
    design_cfg = settings("search")["ranking"]
    rows=[json.loads(path.read_text()) for path in (out/'trials').glob('*/result.json')]
    if not rows:return pd.DataFrame()
    df=pd.DataFrame(rows)
    base=df[df.trial==Settings().key()]
    if base.empty: return df
    base=base.iloc[0]
    df['qualifies']=(df.single>base.single)&(df[ERRORS]<=base[ERRORS].to_numpy(dtype=int)).all(axis=1)
    defaults=asdict(Settings())
    for k in ALL_NAMES:
        df[k]=df[k].fillna(defaults[k]) if k in df else defaults[k]
    default_values=np.array(list(defaults.values()))
    df['parameter_changes']=(df[ALL_NAMES]!=default_values).sum(axis=1)
    # Use the range between the baseline and a planned perturbation for each physical or intensity unit.
    units=np.array(design_cfg["distance_units"])
    df['parameter_distance']=((df[ALL_NAMES]-default_values).abs()/units).sum(axis=1)
    baseline_marks=single_marks(out/'trials'/Settings().key()/'visual_audit.csv')
    df['previous_singles_lost']=[len(baseline_marks-single_marks(out/'trials'/trial/'visual_audit.csv'))
                                 for trial in df.trial]
    order=['qualifies','single',*ERRORS,'missed','partial','previous_singles_lost','parameter_changes','parameter_distance','trial']
    df=df.sort_values(order,ascending=[False,False]+[True]*(len(order)-2))
    if write:
        path=out/'ranking.csv'
        df.to_csv(path.with_suffix('.tmp'),index=False)
        os.replace(path.with_suffix('.tmp'),path)
        save_qualifiers(out,df,root)
    return df


def save_qualifiers(out,board,root=None):
    good=board[board.qualifies].copy()
    good['directory']='trials/'+good.trial
    good['reproduce']=replay_command(root)+good.trial
    path=out/'good_candidates.csv'
    with tempfile.NamedTemporaryFile(mode='w',dir=out,suffix='.csv',delete=False) as handle:
        good.to_csv(handle,index=False)
        temporary=handle.name
    os.replace(temporary,path)
    return good


def active_seconds(out, board):
    """Union of completed trial wall times, counting concurrent work once."""
    start=json.loads((out/'start.json').read_text())['started_epoch']
    benchmark=json.loads((out/'baseline'/'benchmark.json').read_text())
    start=benchmark.get('started_epoch',start)
    elapsed=benchmark['seconds']
    intervals=[(start,start+elapsed)]
    intervals.extend((r.finished_epoch-r.elapsed_seconds,r.finished_epoch) for r in board.itertuples())
    merged=[]
    for a,b in sorted(intervals):
        if merged and a<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],b))
        else:
            merged.append((a,b))
    return sum(b-a for a,b in merged)


def neighbors(leader, candidates):
    distances={k:(abs(vals[-2]-vals[-1]) or 1) if len(vals)>1 else 1 for k,vals in zip(NAMES,settings("search")["grid"])}
    def distance(s):
        return sum(abs(getattr(leader,k)-getattr(s,k))/distances[k] for k in NAMES)
    return sorted(candidates,key=distance)


def local_design(out,board):
    """Freeze a one-parameter sensitivity sweep around the initial development leader."""
    design_cfg = settings("search")["local"]
    path=out/'local_design.json'
    if path.exists():
        return [Settings(**p) for p in json.loads(path.read_text())['settings']]
    seed=board.iloc[0]
    leader=Settings(**{k:float(seed[k]) for k in NAMES})
    deltas=design_cfg["steps"]
    local=[]
    for field,delta in zip(NAMES,deltas):
        for factor in design_cfg["multipliers"]:
            candidate=replace(leader,**{field:round(getattr(leader,field)+factor*delta,4)})
            local.append(candidate)
    write_json(path,dict(leader=leader.key(),settings=[asdict(s) for s in local]))
    return local


def boundary_design(out):
    """Test support and hue sensitivity after contour review of the initial experiments."""
    design_cfg = settings("search")["boundary"]
    path=out/'boundary_design.json'
    if path.exists():return [Settings(**p) for p in json.loads(path.read_text())['settings']]
    seed=json.loads((out/'local_design.json').read_text())['leader']
    anchor=Settings.from_key(seed)
    bases=[Settings(),replace(Settings(),min_solidity=design_cfg["alternate_base_solidity"]),anchor]
    candidates=[]
    for base in bases:
        for delta,hue in product(design_cfg["green_offsets"],design_cfg["hue_thresholds"]):
            if delta!=base.green_offset or hue!=base.hue_threshold:candidates.append(replace(base,green_offset=delta,hue_threshold=hue))
    # Alternate seed and septum settings so additional evidence is tested across different shapes.
    for seed,threshold,solidity,delta,hue in product(design_cfg["alternate_seeds"],design_cfg["septum_thresholds"],design_cfg["solidities"],design_cfg["alternate_offsets"],design_cfg["alternate_hue"]):
        candidates.append(replace(Settings(), seed_prominence=seed, septum_threshold=threshold,
                                  merge_support=design_cfg["alternate_merge_support"], min_solidity=solidity,
                                  green_offset=delta, hue_threshold=hue))
    candidates=list(dict.fromkeys(candidates))
    write_json(path,dict(initial_leader=anchor.key(),settings=[asdict(s) for s in candidates],
               reason='Raw development fields E and G showed connective-tissue spill; field F showed a merged pair.'))
    return candidates


def guidance_design(out):
    """Test rejection of good native singletons inside a previously merged level-2 outline."""
    design_cfg = settings("search")["guidance"]
    path=out/'guidance_design.json'
    if path.exists():return [Settings(**p) for p in json.loads(path.read_text())['settings']]
    designs=[]
    bases = [Settings(), *(replace(Settings(), min_solidity=s) for s in design_cfg["base_solidities"])]
    bases.extend(Settings(*values) for values in design_cfg["base_settings"])
    for base in bases:
        for coverage in design_cfg["prior_coverage"]:
            designs.append(replace(base,prior_coverage=coverage))
    for delta,hue,coverage in product(design_cfg["green_offsets"],design_cfg["hue_thresholds"],design_cfg["alternate_coverage"]):
        designs.append(replace(Settings(),min_solidity=design_cfg["alternate_solidity"],green_offset=delta,hue_threshold=hue,prior_coverage=coverage))
    write_json(path,dict(settings=[asdict(s) for s in designs],
               reason='F18 had 0.929 contour IoU before guidance and occupied 39% of an older merged outline.'))
    return designs


def register_balanced_round(out):
    """Expand around the first balanced, guidance-sensitive development result."""
    design_cfg = settings("search")["balanced"]
    path=out/'boundary_design.json'
    suite=json.loads(path.read_text())
    if 'balanced_followup' in suite:return suite['balanced_followup']
    board=ranked(out,False)
    eligible=board[board.qualifies]
    if eligible.empty:raise ValueError('A balanced development candidate is required')
    leader=Settings.from_key(eligible.iloc[0].trial)
    values=design_cfg["individual"]
    local=[replace(leader,**{k:v}) for k,levels in values.items() for v in levels]
    rng=random.Random(design_cfg["random_seed"])
    upstream=list(product(design_cfg["seeds"],design_cfg["septa"],design_cfg["offsets"],design_cfg["hue"]))
    rng.shuffle(upstream)
    for seed,ridge,delta,hue in upstream:
        for i,coverage in enumerate(design_cfg["coverage"]):
            local.append(replace(leader,seed_prominence=seed,septum_threshold=ridge,green_offset=delta,
                                 hue_threshold=hue,prior_coverage=coverage,min_solidity=design_cfg["solidity"][i],
                                 merge_support=rng.choice(design_cfg["merge"]),split_support=rng.choice(design_cfg["split"]),
                                 closing_um=rng.choice(design_cfg["closing"])))
    original=[Settings(**v) for v in suite['settings']]
    new=[v for v in dict.fromkeys(local) if v not in original and v!=leader]
    suite['balanced_followup']=dict(leader=leader.key(),registered_epoch=time.time(),count=len(new),
                                 reason='Probe the stability of actual balanced recovery with stronger tissue and boundary constraints.')
    suite['settings'] += [asdict(v) for v in new]
    write_json(path,suite)
    return suite['balanced_followup']


def register_seed_round(out):
    """Test lower seed prominence and sharper septal contrast in dense tissue."""
    design_cfg = settings("search")["dense_markers"]
    path=out/'boundary_design.json'
    suite=json.loads(path.read_text())
    if 'dense_field_followup' in suite:return suite['dense_field_followup']
    board=ranked(out,False)
    good=board[board.qualifies]
    if good.empty:raise ValueError('This round follows a balanced development candidate')
    base=Settings.from_key(good.iloc[0].trial)
    new=[]
    for seed,ridge,delta in product(design_cfg["seeds"],design_cfg["septa"],design_cfg["offsets"]):
        for j,(merge,hue) in enumerate(design_cfg["merge_hue_pairs"]):
            new.append(replace(base,seed_prominence=seed,septum_threshold=ridge,green_offset=delta,
                               hue_threshold=hue,merge_support=merge,min_solidity=design_cfg["solidities"][j]))
    for seed,ridge,delta in product(design_cfg["secondary_seeds"],design_cfg["secondary_septa"],design_cfg["secondary_offsets"]):
        new.append(replace(base,seed_prominence=seed,septum_threshold=ridge,green_offset=delta,
                           hue_threshold=design_cfg["secondary_hue"],merge_support=design_cfg["secondary_merge_support"]))
    old=[Settings(**v) for v in suite['settings']]
    new=[v for v in dict.fromkeys(new) if v not in old]
    suite['dense_field_followup']=dict(leader=base.key(),registered_epoch=time.time(),count=len(new),
        reason='Lower-prominence markers and a lower hue threshold separated F18 and F24 in the native raw watershed; test final acceptance and errors over the entire pilot.')
    suite['settings']=[asdict(v) for v in new]+suite['settings']
    write_json(path,suite)
    return suite['dense_field_followup']


def register_recovery_round(out):
    """Test stain and shape support for unclaimed outlines from denser native markers."""
    design_cfg = settings("search")["recovery"]
    path=out/'boundary_design.json'
    suite=json.loads(path.read_text())
    if 'recovery_followup' in suite:return suite['recovery_followup']
    board=ranked(out,False)
    good=board[board.qualifies]
    if good.empty:raise ValueError('This round follows a balanced development candidate')
    base=Settings.from_key(good.iloc[0].trial)
    new=[replace(anchor,recovery_solidity=solidity,recovery_contrast=contrast)
         for anchor in (base,Settings(),replace(base,min_solidity=design_cfg["alternate_solidity"]))
         for solidity,contrast in product(design_cfg["solidity"],design_cfg["contrast"])]
    old={Settings(**v) for v in suite['settings']}
    new=[v for v in dict.fromkeys(new) if v not in old]
    suite['recovery_followup']=dict(leader=base.key(),registered_epoch=time.time(),count=len(new),
        reason='The dense watershed recovered intact missed fibers but split others. Compare recovered profiles only where a primary segmentation left an unclaimed, rim-bounded area.')
    suite['settings']=[asdict(v) for v in new]+suite['settings']
    write_json(path,suite)
    return suite['recovery_followup']


def register_agreement_round(out):
    """Check that the novel perimeter is stable across two tissue-support thresholds."""
    design_cfg = settings("search")["agreement"]
    path=out/'boundary_design.json'
    suite=json.loads(path.read_text())
    if 'agreement_followup' in suite:return suite['agreement_followup']
    base=Settings.from_key(suite['recovery_followup']['leader'])
    new=[replace(anchor,recovery_solidity=solidity,recovery_contrast=contrast,recovery_agreement=agreement)
         for anchor in (base,Settings())
         for solidity,contrast in design_cfg["solidity_contrast_pairs"]
         for agreement in design_cfg["iou"]]
    suite['agreement_followup']=dict(leader=base.key(),registered_epoch=time.time(),count=len(new),
        reason='Several correct dense-pass outlines remained stable after perturbing the support cutoff. Require full native mask agreement before adding an unclaimed fiber.')
    suite['settings']=[asdict(v) for v in new]+suite['settings']
    write_json(path,suite)
    return suite['agreement_followup']


def register_joint_round(out):
    """Combine stable recovered outlines with distinct low-error primary masks."""
    design_cfg = settings("search")["joint"]
    path=out/'boundary_design.json'
    suite=json.loads(path.read_text())
    if 'joint_followup' in suite:return suite['joint_followup']
    board=ranked(out,False)
    previous=board[board.trial==Settings().key()].iloc[0]
    primary=board[(board.recovery_solidity==0)&(board.single>=previous.single-design_cfg["max_single_loss"])
                  &(board[ERRORS]<=previous[ERRORS].to_numpy(dtype=int)).all(axis=1)]
    if primary.empty:raise ValueError('No primary masks available')
    # Represent each different set of correctly separated landmarks before repeating a pattern.
    groups={}
    for trial in primary.trial:
        signatures=single_marks(out/'trials'/trial/'visual_audit.csv')
        groups.setdefault(signatures,[]).append(trial)
    ordered=[group[i] for i in range(max(map(len,groups.values()))) for group in groups.values() if i<len(group)]
    bases=[Settings.from_key(key) for key in ordered[:design_cfg["max_candidates"]]]
    new=[replace(base,recovery_solidity=solidity,recovery_contrast=contrast,recovery_agreement=overlap)
         for base in bases for solidity,contrast,overlap in design_cfg["solidity_contrast_iou"]]
    old={Settings(**v) for v in suite['settings']}
    new=[v for v in dict.fromkeys(new) if v not in old]
    suite['joint_followup']=dict(registered_epoch=time.time(),count=len(new),primary=[k.key() for k in bases],
        reason='Test whether different low-error primary masks benefit from the same stability-based recovery.')
    # This round follows the registered single-stage comparisons.
    suite['settings'] += [asdict(v) for v in new]
    write_json(path,suite)
    return suite['joint_followup']


def register_local_stability_round(out):
    """Probe the primary watershed around the leading two-pass configuration."""
    design_cfg = settings("search")["stability"]
    path=out/'boundary_design.json'
    suite=json.loads(path.read_text())
    if 'local_stability' in suite:return suite['local_stability']
    board=ranked(out,False)
    best=board[board.qualifies & (board.recovery_agreement>0)].iloc[0]
    base=Settings.from_key(best.trial)
    upstream=list(product(design_cfg["seeds"],design_cfg["septa"],design_cfg["offsets"],design_cfg["hue"]))
    random.Random(design_cfg["random_seed"]).shuffle(upstream)
    candidates=[]
    for seed,threshold,offset,hue in upstream[:design_cfg["upstream_candidates"]]:
        for j,(solidity,coverage) in enumerate(design_cfg["solidity_coverage_pairs"]):
            candidates.append(replace(base,seed_prominence=seed,septum_threshold=threshold,green_offset=offset,
                hue_threshold=hue,min_solidity=solidity,prior_coverage=coverage,
                merge_support=design_cfg["merge"][j],split_support=design_cfg["split"][j]))
    for solidity,coverage in product(design_cfg["solidities"],design_cfg["coverage"]):
        candidates.append(replace(base,min_solidity=solidity,prior_coverage=coverage))
    old={Settings(**v) for v in suite['settings']}
    new=[v for v in dict.fromkeys(candidates) if v not in old]
    suite['local_stability']=dict(registered_epoch=time.time(),leader=base.key(),count=len(new),
        reason='Resolve the response to primary native markers and prior coverage while retaining the confirmed dense recovery setting.')
    suite['settings'] += [asdict(v) for v in new]
    write_json(path,suite)
    return suite['local_stability']


def extended(leader,sequence):
    # Deterministic local perturbations after the predefined design has been tested.
    design_cfg = settings("search")["extended"]
    rng=random.Random(design_cfg["random_seed"]+sequence)
    values=asdict(leader)
    for k,jitter,lower,upper in zip(NAMES,design_cfg["jitter"],design_cfg["lower"],design_cfg["upper"]):
        if rng.random()<design_cfg["mutation_probability"]:
            values[k]=round(min(upper,max(lower,values[k]+rng.uniform(-jitter,jitter))),3)
    return Settings(**values)


def coordinate(root,out):
    runtime = settings("runtime")
    workers = min(runtime["native_workers"], len(os.sched_getaffinity(0)), runtime["cpu_limit"])
    start=json.loads((out/'start.json').read_text())['started_epoch']
    stop=start+settings("search")["target_hours"]*3600
    hard=start+settings("search")["max_hours"]*3600
    slack = hard - stop
    shutdown_reserve = min(runtime["shutdown_reserve_seconds"], slack)
    extension_reserve = min(runtime["extension_reserve_seconds"], slack)
    preferred,remaining=design()
    # Restrict the controller and every descendant, including TIFF and BLAS threads.
    allowed=sorted(os.sched_getaffinity(0))[:settings("runtime")["cpu_limit"]]
    os.sched_setaffinity(0,allowed)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',BLIS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    running={}
    skipped=set()
    failures={}
    old_progress=json.loads((out/'progress.json').read_text()) if (out/'progress.json').exists() else {}
    rss_history=[old_progress.get('sampled_max_rss_gb',0.)]
    logs=out/'logs'
    logs.mkdir(exist_ok=True)
    records=out/'dispatch.jsonl'
    def event(kind,**data):
        with records.open('a') as f:f.write(json.dumps(dict(epoch=time.time(),event=kind,**data))+'\n')
    def start_worker(slot,s):
        cores=allowed[workers*slot:workers*(slot+1)]
        cmd=['taskset','-c',','.join(map(str,cores)),sys.executable,'-u','-m','experiments.search_native_fast_myo',str(root.resolve()),'--config',str(config().filename),'--trial',s.key(),'--output',str(out.resolve())]
        with (logs/(s.key()+'.log')).open('a') as log:
            proc=subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                  cwd=Path(__file__).resolve().parents[1])
        running[slot]=(s,proc)
        event('start',trial=s.key(),pid=proc.pid,cores=cores)
    attempts=0
    baseline=Settings()
    with (out/'coordinator.lock').open('a') as locking:
        import fcntl
        fcntl.flock(locking,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for slot,(s,proc) in list(running.items()):
                code=proc.poll()
                if code is None:continue
                del running[slot]
                event('finish',trial=s.key(),code=code)
                if code:
                    failures[s]=failures.get(s,0)+1
                    if failures[s]>=runtime["max_trial_attempts"]:skipped.add(s)
                    if s==baseline and s in skipped: raise RuntimeError('Baseline exhausted its configured attempts. See its log.')
            elapsed=time.time()-start
            board=ranked(out, root=root)
            done=set(board.trial) if len(board) else set()
            if time.time()>=hard-shutdown_reserve:
                for s,proc in running.values():proc.terminate()
                for s,proc in running.values():proc.wait()
                break
            if time.time()>=stop and not running:
                if active_seconds(out,board)>=settings("search")["min_active_hours"]*3600:break
                stop=min(hard-extension_reserve,time.time()+runtime["extension_seconds"])
                if time.time()>=stop:raise RuntimeError('The available window cannot accommodate the configured active testing time')
            baseline_ready=baseline.key() in done and (out/'baseline'/'benchmark.json').is_file()
            busy={s for s,_ in running.values()}|skipped
            peak=max([runtime["trial_peak_floor_gb"],*(board.peak_gb if len(board) else [])])
            slots=min(runtime["native_jobs"],int(runtime["memory_gb"]/(peak*runtime["trial_memory_factor"])),len(allowed)//workers) if baseline_ready else 1
            if baseline_ready and not slots:
                raise MemoryError("No native trial fits the configured CPU and memory budget")
            if rss_history and rss_history[-1]>runtime["rss_throttle_gb"]:slots=min(slots,len(running))
            free=[i for i in range(slots) if i not in running]
            for slot in free:
                if time.time()>=stop:break
                options=[s for s in preferred if s.key() not in done and s not in busy]
                if not baseline_ready:options=[baseline] if baseline.key() not in done and baseline not in busy else []
                elif not options:
                    leader=Settings(**{k:float(board.iloc[0][k]) for k in ALL_NAMES})
                    initial_complete=all(s.key() in done or s in skipped for s in preferred)
                    local=[]
                    if initial_complete:
                        local=local_design(out,board)+guidance_design(out)
                        boundary=boundary_design(out)
                        if board.qualifies.any():
                            register_balanced_round(out)
                            boundary=boundary_design(out)
                        local+=boundary
                    options=[s for s in local if s.key() not in done and s not in busy]
                    unseen=[s for s in remaining if s.key() not in done and s not in busy]
                    if not options and unseen: options=neighbors(leader,unseen)[:1]
                    if not options:
                        while not options:
                            attempts+=1;s=extended(leader,attempts)
                            if s.key() not in done and s not in busy:options=[s]
                if not options:break
                s=options[0]
                start_worker(slot,s); busy.add(s)
            used=0
            for s,p in running.values():
                try:used+=psutil.Process(p.pid).memory_info().rss
                except psutil.NoSuchProcess:pass
            rss_history.append(used/1e9)
            write_json(out/'progress.json',dict(elapsed_hours=elapsed/3600,completed=len(done),
                       running=[s.key() for s,_ in running.values()],current_rss_gb=used/1e9,
                       sampled_max_rss_gb=max(rss_history),failures={s.key():n for s,n in failures.items()}))
            time.sleep(settings("search")["poll_seconds"])
    board=ranked(out, root=root)
    if len(board)<2:raise RuntimeError('The experiment has no completed comparison.')
    chosen=board.iloc[0] if board.qualifies.any() else board[board.trial==baseline.key()].iloc[0]
    write_json(out/'finalist.json',dict(trial=chosen.trial,parameters={k:float(chosen[k]) for k in ALL_NAMES},
                                       frozen_epoch=time.time(),pilot_hours=(time.time()-start)/3600,
                                       completed=len(board),qualifying=int(board.qualifies.sum())))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs="?", type=Path)
    parser.add_argument('--refine-balanced',action='store_true',help='register the sensitivity round around a qualifying development setting')
    parser.add_argument('--refine-seeds',action='store_true',help='register dense-field seed and boundary sensitivity comparisons')
    parser.add_argument('--refine-recovery',action='store_true',help='register secondary native marker recovery with strict shape and stain checks')
    parser.add_argument('--refine-agreement',action='store_true',help='register native outline stability comparisons')
    parser.add_argument('--refine-joint',action='store_true',help='check interaction between primary watershed choices and dense recovery')
    parser.add_argument('--refine-stability',action='store_true',help='perturb the primary watershed around the best agreement-based setting')
    parser.add_argument('--output',type=Path,help='alternate fresh experiment directory for a trial replay')
    parser.add_argument('--trial',help='underscore-separated values in the documented parameter order')
    args = parse_args(parser)
    args.root = args.root or study_path("study")
    out=args.output or study_path("search", args.root)
    if args.output and not args.trial:
        parser.error('--output requires --trial')
    bind_run(out, "search", args.root)
    if args.refine_stability:
        print(register_local_stability_round(out));sys.exit(0)
    if args.refine_joint:
        print(register_joint_round(out));sys.exit(0)
    if args.refine_agreement:
        print(register_agreement_round(out));sys.exit(0)
    if args.refine_recovery:
        print(register_recovery_round(out));sys.exit(0)
    if args.refine_seeds:
        print(register_seed_round(out));sys.exit(0)
    if args.refine_balanced:
        print(register_balanced_round(out));sys.exit(0)
    if args.trial:
        _,hard=resource.getrlimit(resource.RLIMIT_AS)
        limit=int(settings('runtime')['trial_memory_gb'] * 1e9) if hard==resource.RLIM_INFINITY else min(hard,int(settings('runtime')['trial_memory_gb'] * 1e9))
        resource.setrlimit(resource.RLIMIT_AS,(limit,hard))
        if len(args.trial.split('_')) not in (len(NAMES),8,9,11,len(ALL_NAMES)):parser.error('expected six, eight, nine, eleven or twelve parameter values')
        run_trial(args.root,out,Settings.from_key(args.trial),settings('runtime')['native_workers'])
    else:
        reproduce_baseline(args.root,out)
        coordinate(args.root,out)
