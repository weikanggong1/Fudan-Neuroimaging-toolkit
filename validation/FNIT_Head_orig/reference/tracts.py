"""Parallel Oxford AutoPtx for one HEAD visit. Densities feed dwi_idp.extract."""
import os
for _var in ('OMP_NUM_THREADS','OMP_THREAD_LIMIT','MKL_NUM_THREADS',
             'OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_var]='1'
import csv
import json
import queue
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
import nibabel as nb
import numpy as np
from dwi_inputs import acquisition_from_output,active_maps

MAPS = ('FA','MD','MO','L1','L2','L3','AD','RD','ICVF','OD','ISOVF')
PROTOCOLS = set('ar_l ar_r atr_l atr_r cgc_l cgc_r cgh_l cgh_r cst_l cst_r fma fmi ifo_l ifo_r ilf_l ilf_r mcp ml_l ml_r ptr_l ptr_r slf_l slf_r str_l str_r unc_l unc_r'.split())
STATUS_COLUMNS = ('tract','status','waytotal','waytotal_forward','waytotal_reverse',
                  'samples_per_seed','duration_s','reason')


def save_json(path, row):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def assert_grid(im, ref):
    if im.shape != ref.shape or not np.allclose(im.affine, ref.affine, atol=.001):
        raise ValueError('Image does not match the 1 mm tracking grid')


def protocol_rows(source):
    rows=[]
    for line in (source/'structureList').read_text().splitlines():
        line=line.split('#',1)[0].strip()
        if not line:
            continue
        tract,mult,_=line.split()
        count=300*Decimal(mult)
        if count<=0 or count!=int(count):
            raise ValueError('Invalid sample multiplier for '+tract)
        rows.append((tract,int(count)))
    if len(rows)!=27 or {s[0] for s in rows}!=PROTOCOLS:
        raise ValueError('Expected exactly 27 distinct Oxford AutoPtx protocols')
    return rows


def run_tract(index, tract, nsamples, out, source, reference, maps, engine, slots):
    """One worker per tract. Forward and reverse paths use the same worker."""
    start_time=time.monotonic()
    dest=out/'autoptx'/tract
    dest.mkdir()
    protocol=source/'protocols'/tract
    tb=out/'tbss'
    row=dict(tract=tract,status='failed',waytotal=None,waytotal_forward=None,
             waytotal_reverse=None,samples_per_seed=nsamples,reason='',duration_s=None)
    row.update({m:None for m in MAPS})
    gpu=None
    try:
        seed,target,avoid=[protocol/(k+'.nii.gz') for k in ('seed','target','exclude')]
        stop=protocol/'stop.nii.gz'
        for f in [seed,target,avoid]+([stop] if stop.exists() else []):
            assert_grid(nb.load(f),reference)
        env=os.environ.copy()
        if slots is not None:
            gpu=slots.get()
            env['CUDA_VISIBLE_DEVICES']=gpu
        pairs=[(seed,target)]
        if (protocol/'invert').exists():
            pairs.append((target,seed))
        density=None
        total=0.
        for repeat,(start,end) in enumerate(pairs):
            wd=dest/str(repeat)
            wd.mkdir()
            cmd=[engine,'-s',str(out/'bedpost/input.bedpostX/merged'),
                 '-m',str(out/'dwi/brain_mask.nii.gz'),'-x',str(start),
                 '--waypoints='+str(end),'--dir='+str(wd),'-o','density','--opd',
                 '--forcedir','-l','--nsamples='+str(nsamples),'--sampvox=0.5',
                 '--rseed='+str(1977+index*2+repeat),'--avoid='+str(avoid),
                 '--xfm='+str(tb/'MNI_to_FA_warp.nii.gz'),
                 '--invxfm='+str(tb/'FA_to_MNI_warp.nii.gz')]
            if stop.exists():cmd.append('--stop='+str(stop))
            with (wd/'track.log').open('x') as log:
                subprocess.run(cmd,check=True,cwd=wd,env=env,
                               stdout=log,stderr=subprocess.STDOUT)
            way=float((wd/'waytotal').read_text().strip())
            if not np.isfinite(way) or way<0:
                raise ValueError('Invalid waytotal')
            row[('waytotal_forward','waytotal_reverse')[repeat]]=way
            total+=way
            if way==0:
                continue
            tracks=nb.load(wd/'density.nii.gz')
            assert_grid(tracks,reference)
            x=tracks.get_fdata(dtype=np.float32,caching='unchanged')
            if not np.isfinite(x).all() or x.min()<0 or x.max()<=0:
                raise ValueError('Invalid density with positive waytotal')
            if density is None:
                density=x.copy()
            else:
                density+=x
            del x
        row['waytotal']=total
        if total==0:
            row['status']='empty'
            row['reason']='no accepted paths'
        else:
            density/=total
            mass=density.sum(dtype=np.float64)
            if not (mass>0 and np.isfinite(mass)):
                raise ValueError('Invalid normalized density')
            # Plain weighted means retained for inspection only. The UKB IDP extractor
            # reweights these images at P99, with a separate erosion rule for MCP.
            valid=np.flatnonzero(density)
            weights=density.ravel()[valid]
            for k,values in maps.items():
                value=np.sum(weights*values[valid],dtype=np.float64)/mass
                if not np.isfinite(value):
                    raise ValueError('Nonfinite mean on '+k)
                row[k]=float(value)
            tmp=dest/'tractsNorm.partial.nii.gz'
            nb.save(nb.Nifti1Image(density,reference.affine),tmp)
            tmp.replace(dest/'tractsNorm.nii.gz')
            row['status']='ok'
    except subprocess.CalledProcessError as exc:
        row['reason']=f'{Path(engine).name} exit {exc.returncode}. See direction track.log'
    except Exception as exc:
        row['reason']=type(exc).__name__+' '+str(exc).replace(str(out),'$OUT').replace(str(source),'$PROTOCOLS').replace('\n',' ')[:180]
    finally:
        if gpu is not None:slots.put(gpu)
    row['duration_s']=round(time.monotonic()-start_time,3)
    save_json(dest/'status.json',row)
    return row


def tsv(path,columns,rows):
    tmp=path.with_suffix('.partial')
    with tmp.open('w',newline='') as f:
        tab=csv.writer(f,delimiter='\t',lineterminator='\n')
        tab.writerow(columns)
        for row in rows:
            tab.writerow([row[k] if row[k] is not None else ('nan' if k in MAPS else 'NA') for k in columns])
    tmp.replace(path)


def main():
    os.umask(0o077)
    out=Path(os.environ['OUT']).resolve()
    source=Path(os.environ['TOOLS']).resolve()/'ukb_diff/bb_autoPtx'
    root=out/'autoptx'
    engine=os.environ['ENGINE']
    if engine not in ('cpu','cuda'):raise ValueError('Expected cpu or cuda')
    threads=int(os.environ['NTHREADS'])
    if threads<1:raise ValueError('NTHREADS must be positive')
    rows=protocol_rows(source)
    for name,_ in rows:
        if (root/name).exists():raise FileExistsError('Retain existing results and use a new output directory')
    workers=min(threads,len(rows))
    slots=None
    if engine=='cuda':
        devices=[d.strip() for d in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if d.strip()]
        if not devices or len(set(devices))!=len(devices) or '-1' in devices:
            raise ValueError('Set distinct CUDA_VISIBLE_DEVICES for GPU tracking')
        slots=queue.Queue()
        for gpu in devices:slots.put(gpu)
        workers=min(workers,len(devices))
    tool='probtrackx2_gpu' if engine=='cuda' else 'probtrackx2'
    ref=nb.load(out/'tbss/FA_MNI.nii.gz')
    acq=acquisition_from_output(out)
    maps={}
    for key in active_maps(MAPS,acq):
        if key=='AD' and 'L1' in maps:
            maps['AD']=maps['L1']
            continue
        path=out/'tbss'/(key+'_MNI.nii.gz')
        im=nb.load(path)
        assert_grid(im,ref)
        v=im.get_fdata(dtype=np.float32,caching='unchanged')
        if not np.isfinite(v).all():raise ValueError('Invalid map '+key)
        maps[key]=v.ravel()
    done={}
    def progress():
        ordered=[done[k] for k,_ in rows if k in done]
        tsv(root/'tract_status.tsv',STATUS_COLUMNS,ordered)
        info=dict(engine=engine,workers=workers,threads_per_worker=1,total=len(rows),completed=len(done),
                  acquisition=acq,measured_maps=list(maps),not_applicable=[k for k in MAPS if k not in maps],
                  success=sum(r['status']=='ok' for r in ordered),
                  empty=sum(r['status']=='empty' for r in ordered),
                  failed=sum(r['status']=='failed' for r in ordered),
                  missing_tracts=[r['tract'] for r in ordered if r['status']!='ok'],
                  means='Untrimmed tract-density weighted means for QC. UKB fields use dwi_idp.py.')
        info['status']=('running' if len(done)<len(rows) else
                        'complete' if info['success']==len(rows) else
                        'partial' if info['success'] else 'no_valid_tracts')
        save_json(root/'summary.json',info)
        return ordered,info
    progress()
    print(f'AutoPtx: {workers} local workers, 1 thread per worker, {tool}',flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(run_tract,i,name,n,out,source,ref,maps,tool,slots):name
                 for i,(name,n) in enumerate(rows)}
        for task in as_completed(futures):
            name=futures[task]
            result=task.result()
            done[name]=result
            ordered,summary=progress()
            print(f"{len(done):02d}/{len(rows)} {name} {result['status']} {result['reason']}",flush=True)
    tsv(root/'tracts.tsv',('tract','waytotal',*MAPS,'status'),ordered)
    print(json.dumps(summary),flush=True)
    if not summary['success']:
        raise SystemExit('No valid tract. Check tract_status.tsv before retrying.')


if __name__=='__main__':
    main()
