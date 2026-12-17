"""Independent post-hoc scoring, never an input to the imaging pipeline."""
import argparse, csv, json, os
from pathlib import Path
import numpy as np
import nibabel as nb

KEYS=('FA','MD','MO','L1','L2','L3')


def array(path, ref=None):
    image=nb.load(path)
    if ref is not None:
        assert image.shape[:3]==ref.shape[:3] and np.allclose(image.affine,ref.affine,atol=2e-4,rtol=0), path
    x=np.asarray(image.dataobj,np.float32).squeeze()
    assert x.ndim==3 and np.isfinite(x).all(), path
    return x


def compare(a,b,support):
    x=a[support].astype(np.float64)
    y=b[support].astype(np.float64)
    assert x.size>1000
    d=x-y
    xa=x-x.mean()
    ya=y-y.mean()
    den=np.linalg.norm(xa)*np.linalg.norm(ya)
    return dict(n=x.size,fnit_mean=x.mean(),fsl_mean=y.mean(),
                r=np.dot(xa,ya)/den if den>0 else None,
                mae=np.abs(d).mean(),rmse=np.sqrt(np.mean(d*d)),bias=d.mean())


def write(table,path):
    with path.open('w',newline='') as file:
        output=csv.DictWriter(file,fieldnames=table[0].keys())
        output.writeheader()
        output.writerows(table)


def dice(a,b):
    return 2*(a&b).sum()/(a.sum()+b.sum())


def pair(base, subject, ref1, ref2, template):
    local=base/'native'/subject
    ref=base/'reference'/subject
    folder=local/'registration'
    receipt=json.loads((local/'receipt.json').read_text())
    hashes={Path(x.split()[1]).name:x.split()[0] for x in (ref/'inputs.sha256').read_text().splitlines()}
    assert all(hashes[key]==value for key,value in receipt['input_sha256'].items())
    report=json.loads((folder/'tbss_report.json').read_text())['fnirt']
    assert report['process_stages']==[1,1,1,1,2,3]
    assert report['optimizer']==['lm']*4+['scg']*2
    assert all((ref/f'stage{i}.log').exists() for i in (1,2,3))
    assert all(np.allclose(nb.load(p).header.get_zooms()[:3],2) for p in (folder/'dti_FA_to_MNI_warp.nii.gz',ref/'warp.nii.gz'))
    for name,tag in [('fa','dti_FA_preprocessed'),('mask','dti_FA_registration_weight')]:
        a=folder/(tag+'.nii.gz')
        b=ref/(name+'.nii.gz')
        assert np.array_equal(array(a),array(b,nb.load(a))), f'{subject} {name} mismatch'
    fnit_mask=array(folder/'skeleton_mask.nii.gz',ref1)>0
    fsl_mask=array(ref/'skeleton.nii.gz',ref1)>0
    rows=[]
    for space,template_image,fixed in [('standard',ref1,template),
                                      ('skeleton',ref1,None),
                                      ('voxel',ref2,template[::2,::2,::2])]:
        if space=='skeleton':
            selections={'fsl':fsl_mask,'common':fnit_mask&fsl_mask}
        else:
            selections={'template':fixed>0,'FAge02':fixed>=2000}
        for key in KEYS:
            x=local/(key+'_2.nii.gz') if space=='voxel' else folder/space/(key+'.nii.gz')
            y=ref/(key+{'voxel':'_2','standard':'_1','skeleton':'_skel'}[space]+'.nii.gz')
            a,b=array(x,template_image),array(y,template_image)
            for name,selection in selections.items():
                rows.append(dict(subject=subject,space=space,mask=name,parameter=key,
                                 **compare(a,b,selection)))
    times=np.diff(np.loadtxt(ref/'times'))
    assert len(times)==7 and np.all(times>0)
    stats=dict(subject=subject,mask_dice=dice(fnit_mask,fsl_mask),n_fnit=fnit_mask.sum(),
               n_fsl=fsl_mask.sum(),n_common=(fnit_mask&fsl_mask).sum(),
               fnit_seconds=receipt['total_s'],fnit_tbss=receipt['tbss_s'],
               fnit_apply2=receipt['apply_s'],fnit_max_bytes=receipt['peak_bytes'],
               reference_seconds=times.sum(),reference_prep=times[0],flirt=times[1],
               stage1=times[2],stage2=times[3],stage3=times[4],
               reference_tbss_maps=times[5],reference_apply2=times[6],
               speedup=times.sum()/receipt['total_s'])
    return stats,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    ref1=nb.load(args.assets/'FMRIB58_FA_1mm.nii.gz')
    ref2=nb.load(args.assets/'MNI152_T1_2mm.nii.gz')
    assert np.allclose(ref1.affine@np.diag([2,2,2,1]),ref2.affine,atol=.0001)
    tpl=array(args.assets/'FMRIB58_FA_1mm.nii.gz')
    timing,metrics=[],[]
    results=args.root/'accuracy'
    results.mkdir(exist_ok=True)
    todo={p.parent.name for p in (args.root/'native').glob('*/receipt.json')}
    assert len(todo)==10
    while todo:
        import time
        done=[i for i in sorted(todo) if (args.root/'reference'/i/'COMPLETE').is_file()]
        if not done:
            if args.wait:
                if (args.root/'reference.exit').is_file():
                    raise RuntimeError(f'Reference incomplete {sorted(todo)}')
                time.sleep(15)
                continue
            raise RuntimeError(f'Missing references {sorted(todo)}')
        for subject in done:
            stats,rows=pair(args.root,subject,ref1,ref2,tpl)
            timing.append(stats)
            metrics.extend(rows)
            write(timing,results/'times.csv')
            write(metrics,results/'values.csv')
            print(subject,stats['speedup'],stats['mask_dice'],flush=True)
            todo.remove(subject)
    summary=[]
    for space,mask,key in sorted({(r['space'],r['mask'],r['parameter']) for r in metrics}):
        pool=[r for r in metrics if (r['space'],r['mask'],r['parameter'])==(space,mask,key)]
        assert len(pool)==10
        fields=['r','mae','rmse','bias','n']
        summary.append(dict(space=space,mask=mask,parameter=key,
                            **{k:np.median([r[k] for r in pool]) for k in fields},
                            min_r=min(r['r'] for r in pool),max_r=max(r['r'] for r in pool)))
    write(summary,results/'medians.csv')
    print({k:float(np.median([r[k] for r in timing])) for k in timing[0] if k!='subject'})


if __name__=='__main__':
    main()
