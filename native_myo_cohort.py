"""Prepare, review and type native Fast Myo masks selected by the C1 experiment."""

import argparse
from base64 import b64decode, b64encode
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import os
from pathlib import Path
import resource
import shutil
import time
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pandas as pd
import tifffile

from atpase.config import bind_run, parse_args, pilot_id, pool_config, section_crop, settings, study_path
from atpase.analysis import fast_myo_images, image_id, mask_digest, read_level
from color_fast_myo import comparison_table
from atpase.figures import result_figures, section_overviews, type_codes
from atpase.native_geometry import check_geometry
from atpase.native import Settings, populate, read_masks, section_candidate, write_json
from atpase.native_review import cohort_fields, review_sheets, reviewed
from experiments.native_workflow import follow_experiment, frozen_trial, review_finalist
from atpase.typing import CENTROIDS, color_calls, review_panel, summarize, write_report


def prepare_section(root,crop,selection,workers):
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    ident=image_id(crop)
    out=study_path("native", root)
    work=out/'work'/ident
    target=work/'candidate'
    now=time.time()
    with populate(target) as stage:
        if stage:
            if ident==pilot_id():
                source=(study_path('search', root) / selection['source'])
                for name in ('fibers.ome.tif','exclusions.ome.tif','section.json','measurements.csv'):
                    os.link(source/name,stage/name)
            else:
                params=Settings.from_key(selection['selected'])
                section_candidate(root,crop,work/'cache',params,workers,stage)
    if ident!=pilot_id():
        with populate(work/'review') as stage:
            if stage:review_sheets(target,stage,root=root)
    return dict(image_id=ident,seconds=time.time()-now,peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/1e9)


def projected_calls(rgb,mask,table,scales,factors):
    """Sample the native label at the exact source position of each level-2 stain pixel."""
    if list(mask.shape)!=list(rgb.shape[:2]):
        raise ValueError('Projected native labels and level-2 stain dimensions differ')
    # Contiguous IDs in the classifier include accepted fibers that might not hit a sampling point.
    # Such objects receive the existing missing_intensity outcome without borrowing another outline.
    return color_calls(rgb,mask,table,scales,factors)


def type_section(root,crop,selection,workers):
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    out=study_path("native", root)
    ident=image_id(crop)
    work=out/'work'/ident
    prior=study_path("color", root)/'images'/ident
    stage_info=json.loads((prior/'section.json').read_text())
    target=out/'images'/ident
    now=time.time()
    with populate(target) as dest:
        if dest:
            source=work/'candidate'
            if ident==pilot_id():
                for file in ('fibers.ome.tif','exclusions.ome.tif','measurements.csv','section.json'):
                    os.link(source/file,dest/file)
                shutil.copyfile((study_path('search', root) / selection['source'])/'adjudications.csv',dest/'adjudications.csv')
            else:
                reviewed(source,work/'review',dest)
            info=json.loads((dest/'section.json').read_text())
            if (ident!=info['image_id'] or info['level']!=0 or info['stain']!='Fast Myo'
                    or section_crop(info, root).resolve()!=crop.resolve()):
                raise ValueError(f'Native section metadata mismatch for {ident}')
            mask,ex=read_masks(dest,('fibers','exclusions'))
            table=pd.read_csv(dest/'measurements.csv')
            check_geometry(mask,ex,table,info['pixel_size_xy_um'])
            rgb,scales,factors=read_level(crop,stage_info["level"])
            rx,ry=factors
            np.testing.assert_allclose(np.array(info['pixel_size_xy_um'])*factors,scales)
            cohort_fields(crop,mask,prior,stage_info['review_windows_xy_size'],rx,dest)
            projected=mask[::ry,::rx].copy()
            excluded=ex[::ry,::rx].copy()
            del mask,ex
            typed=projected_calls(rgb,projected,table,scales,factors)
            if not np.array_equal(typed.label,table.label) or not typed.image_id.eq(ident).all():
                raise ValueError('Native label identity changed in typing')
            windows=stage_info['review_windows_xy_size']
            centers=typed[CENTROIDS].to_numpy()/factors
            codes=type_codes(typed)
            panel,displayed=review_panel(rgb,projected,typed,codes,centers,windows,scales[0])
            section_overviews(rgb,projected,excluded,codes,displayed,len(windows),ident,dest)
            (dest/'typing_fields.jpg').write_bytes(b64decode(panel))
            typed.to_csv(dest/'typed_fibers.csv',index=False)
            info.update(typing_signal='blue_minus_red',typing_level=stage_info["level"],typing_pixel_size_xy_um=scales,
                        selected_settings=selection['selected'],review_level=stage_info["level"],review_windows_xy_size=windows)
            write_json(dest/'section.json',info)
            if ident==pilot_id():
                notes='Native C1 landmark and boundary audit. See the pilot report for independent-field results.'
            else:
                matches=pd.read_csv(source/'prior_matches.csv')
                decisions=pd.read_csv(dest/'adjudications.csv')
                notes=(f'{sum(matches.iou>=settings("review")["carry_iou"])} near-identical previous exclusions carried forward. '
                       f'{len(decisions)} candidates reviewed on native stain for changed prior exclusion overlap or newly recovered outlines.')
                shutil.copyfile(source/'prior_matches.csv',dest/'previous_exclusions.csv')
            row=dict(image_id=ident,source_slide=crop.parent.name,crop=crop.name,n_fibers=len(table),
                     mask_digest=mask_digest(dest,info),status='C1 pilot audit' if ident==pilot_id() else 'targeted visual review',
                     review_notes=notes)
            write_json(dest/'section_row.json',row)
            pd.DataFrame(summarize(typed,row)).to_csv(dest/'image_type_summary.csv',index=False)
    return dict(image_id=ident,seconds=time.time()-now,peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/1e9)


def bounded_job(callback,root,crop,selection,budget_gb):
    """Each worker has its own address-space allowance inside the shared memory budget."""
    _,hard=resource.getrlimit(resource.RLIMIT_AS)
    limit=int(budget_gb*1e9)
    if hard!=resource.RLIM_INFINITY:limit=min(limit,hard)
    resource.setrlimit(resource.RLIMIT_AS,(limit,hard))
    return callback(root,crop,selection,settings('runtime')['native_workers'])


def sized_jobs(root,crops,selection,callback):
    out=study_path("native", root)
    out.mkdir(exist_ok=True)
    runtime = settings('runtime')
    usage=json.loads((study_path("search", root)/'baseline'/'benchmark.json').read_text())
    with tifffile.TiffFile(next(c for c in crops if image_id(c)==pilot_id())) as tif:
        pilot_pixels=np.prod(tif.series[0].shape[:2])
    resource_file=out/(callback.__name__+'_resources.csv')
    records=pd.read_csv(resource_file).to_dict('records') if resource_file.is_file() else []
    previous={row['image_id'] for row in records}
    jobs=[]
    for crop in crops:
        ident=image_id(crop)
        work=out/'work'/ident
        ready=((work/'candidate'/'section.json').is_file() and (ident==pilot_id() or (work/'review'/'pending.csv').is_file())
               if callback is prepare_section else (out/'images'/ident/'section_row.json').is_file())
        if ready and ident in previous:continue
        with tifffile.TiffFile(crop) as tif:
            pixels=np.prod(tif.series[0].shape[:2])
        gb=runtime["base_memory_gb"]+runtime["memory_factor"]*usage['peak_rss_gb']*pixels/pilot_pixels
        jobs.append((float(gb),crop))
    jobs.sort(reverse=True)
    if not jobs:return
    if jobs[0][0]>runtime["memory_gb"]: raise MemoryError('Largest section exceeds the measured work budget')
    retry=[]
    def record(result,estimate,allowance):
        records[:]=[row for row in records if row['image_id']!=result['image_id']]
        records.append(dict(result,estimated_peak_gb=estimate,address_space_allowance_gb=allowance))
        print(result,flush=True)
        temporary=resource_file.with_suffix('.tmp')
        pd.DataFrame(records).to_csv(temporary,index=False)
        temporary.replace(resource_file)
    with ProcessPoolExecutor(max_workers=runtime["native_jobs"],max_tasks_per_child=1, **pool_config()) as pool:
        running={}
        while running or jobs:
            used=sum(gb for gb,_ in running.values())
            while len(running)<runtime["native_jobs"]:
                idx=next((i for i,(gb,_) in enumerate(jobs) if gb+used<=runtime["memory_gb"]),None)
                if idx is None:break
                gb,crop=jobs.pop(idx)
                f=pool.submit(bounded_job,callback,root,crop,selection,gb)
                running[f]=(gb,crop);used+=gb
            completed,_=wait(running,return_when=FIRST_COMPLETED)
            for future in completed:
                estimate,crop=running.pop(future)
                try:
                    record(future.result(),estimate,estimate)
                except (MemoryError,cv2.error) as error:
                    if not isinstance(error,MemoryError) and 'memory' not in str(error).lower():raise
                    retry.append((estimate,crop))
                    print(f'{image_id(crop)} will retry with a dedicated memory allocation.',flush=True)
    if retry:
        with ProcessPoolExecutor(max_workers=1,max_tasks_per_child=1, **pool_config()) as pool:
            for estimate,crop in retry:
                result=pool.submit(bounded_job,callback,root,crop,selection,runtime["memory_gb"]).result()
                record(result,estimate,runtime["memory_gb"])


def verify_section_files(folder,typed):
    info=json.loads((folder/'section.json').read_text())
    for name in ('fibers','exclusions'):
        with tifffile.TiffFile(folder/(name+'.ome.tif')) as tif:
            if list(tif.series[0].shape)!=info['shape_yx']:
                raise ValueError(f'Incorrect native mask dimensions for {folder.name}')
            pixels=ET.fromstring(tif.ome_metadata).find('.//{*}Pixels')
            if any(pixels.get(f'PhysicalSize{a}Unit')!='µm' for a in ('X','Y')):
                raise ValueError('Expected native mask calibration in micrometers')
            observed=[float(pixels.get(f'PhysicalSize{a}')) for a in ('X','Y')]
            np.testing.assert_allclose(observed,info['pixel_size_xy_um'],rtol=1e-12)
    native=pd.read_csv(folder/'measurements.csv').set_index('label')
    typed=typed.set_index('label')
    np.testing.assert_array_equal(native.index,typed.index)
    geometry=[*CENTROIDS,'area_um2','min_feret_um']
    np.testing.assert_allclose(native[geometry],typed[geometry],rtol=1e-12,atol=1e-8)
    if not native.image_id.eq(info['image_id']).all() or not typed.image_id.eq(info['image_id']).all():
        raise ValueError('A fiber row belongs to another section')


def verify_links(page):
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for key,val in attrs:
                if key not in ('href','src') or val is None:continue
                url=urlsplit(val)
                if url.scheme or not url.path:continue
                if not (page.parent/unquote(url.path)).is_file():
                    raise FileNotFoundError(f'{page.name}: {val}')
    Links().feed(page.read_text())


def cohort_report(root, crops, selection):
    out=study_path("native", root)
    previous=study_path("color", root)
    rows=[];tables=[];groups=[];reviews=[];panels={}
    for crop in crops:
        ident=image_id(crop);folder=out/'images'/ident
        rows.append(json.loads((folder/'section_row.json').read_text()))
        tables.append(pd.read_csv(folder/'typed_fibers.csv'))
        verify_section_files(folder,tables[-1])
        groups.append(pd.read_csv(folder/'image_type_summary.csv'))
        decisions=pd.read_csv(folder/'adjudications.csv').assign(image_id=ident)
        if 'decision_source' not in decisions:
            decisions['decision_source']='reviewed native C1 pilot'
            decisions['label_stage']='before final visual review'
        reviews.append(decisions)
        previous_file=folder/'previous_exclusions.csv'
        if previous_file.exists():
            carried=pd.read_csv(previous_file)
            carried=carried[carried.iou>=settings("review")["carry_iou"]].copy()
            carried['image_id']=ident
            carried['decision']='Carried the previous exclusion on near-identical geometry.'
            carried['decision_source']=f'prior mask IoU at least {settings("review")["carry_iou"]:.2f}'
            carried['label_stage']='before overlap matching'
            reviews.append(carried.drop(columns='current_label'))
        panels[ident]=b64encode((folder/'typing_fields.jpg').read_bytes()).decode('ascii')
    sections=pd.DataFrame(rows)
    typed=pd.concat(tables,ignore_index=True)
    groups=pd.concat(groups,ignore_index=True)
    if typed.duplicated(['image_id','label']).any() or set(sections.image_id)!=set(panels):
        raise ValueError('Duplicate fiber IDs or missing sections')
    individual=typed.groupby(['image_id','fiber_type']).size().reindex(
        pd.MultiIndex.from_frame(groups[['image_id','fiber_type']]),fill_value=0)
    np.testing.assert_array_equal(individual,groups.n)
    comparison=comparison_table(groups,pd.read_csv(previous/'image_type_summary.csv'))
    totals=typed.groupby('image_id').size().reindex(sections.image_id,fill_value=0)
    np.testing.assert_array_equal(totals,sections.n_fibers)
    np.testing.assert_array_equal(comparison.set_index('image_id').loc[sections.image_id,'accepted'],sections.n_fibers)
    typed.to_csv(out/'typed_fibers.csv',index=False)
    groups.to_csv(out/'image_type_summary.csv',index=False)
    sections.to_csv(out/'sections.csv',index=False)
    pd.concat(reviews,ignore_index=True).to_csv(out/'adjudications.csv',index=False)
    comparison.to_csv(out/'section_comparison.csv',index=False)
    result_figures(groups,typed,out)
    write_report(groups,panels,out/'report.html',color=True,comparison=comparison,native=True,
                 search_report=study_path("search", root)/"report.html")
    verify_links(out/'report.html')
    write_json(out/'completed.json',dict(selection=selection['selected'],sections=len(sections),
                                         accepted=len(typed),finished_epoch=time.time()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs="?", type=Path)
    parser.add_argument('action',choices=['prepare-finalist','select','prepare-cohort','finish-cohort','follow'])
    args = parse_args(parser);root=args.root or study_path('study')
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:settings("runtime")["cpu_limit"]])
    cv2.setNumThreads(settings("runtime")["opencv_threads"])
    bind_run(study_path('search', root), 'search', root)
    if args.action in ('prepare-cohort', 'finish-cohort'):
        bind_run(study_path('native', root), 'native', root)
    if args.action=='follow':
        follow_experiment(root)
        return
    trial = frozen_trial(root)
    if args.action in ("prepare-finalist", "select"):
        review_finalist(root, trial, args.action)
        return
    search = study_path("search", root)
    selection=json.loads((search/'selection.json').read_text())
    crops=fast_myo_images(study_path("processed", root))
    expected=pd.read_csv(study_path("color", root)/'sections.csv')
    if set(map(image_id,crops))!=set(expected.image_id) or len(crops)!=len(expected):
        raise ValueError('Fast Myo source crops and reviewed inputs differ')
    if args.action=='prepare-cohort':
        sized_jobs(root,crops,selection,prepare_section)
    else:
        sized_jobs(root,crops,selection,type_section)
        cohort_report(root,crops,selection)


if __name__=='__main__':main()
