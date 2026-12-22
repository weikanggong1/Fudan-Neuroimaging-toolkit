"""UKB diffusion fields for one HEAD session, using verified Field IDs.

Sources
https://biobank.ndph.ox.ac.uk/ukb/refer.cgi?id=2006
https://biobank.ndph.ox.ac.uk/ukb/label.cgi?id=107 (also 134, 135)
https://git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5/-/tree/41a97c95cdabbddcd10b3f398e7e48d7764c6209/bb_IDP
https://git.fmrib.ox.ac.uk/fsl/bip/-/tree/1.9.2/bip/pipelines/confound_gen

The companion table joins the original 2006 headers to 675 entries of bb_IDP/list.txt
and 14 QC/auxiliary fields. Excludes UKB bulk imaging and raw acquisition metadata.
New visits use the BIP three-stage FA registration. Prior visits retain their recorded transforms.
"""
from reference_config import private_file, field_number, field_text, schema
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import nibabel as nb
import numpy as np
from dwi_inputs import acquisition_from_output, active_maps


PARAMS = ('FA', 'MD', 'MO', 'L1', 'L2', 'L3', 'ICVF', 'OD', 'ISOVF')
MAP = private_file('dwi_field_map.tsv')
_DWI_MAP_SHA256 = schema()['sha256']['dwi_field_map.tsv']


def _bindings():
    digest = hashlib.sha256(MAP.read_bytes()).hexdigest()
    if digest != _DWI_MAP_SHA256:
        raise ValueError('dwi_field_map.tsv does not match the verified UKB mapping')
    with MAP.open(encoding='utf-8') as f:
        return {r['field_id']:(r['ukb_category'],r['parameter'],r['jhu_label_or_tract'])
                for r in csv.DictReader(f,delimiter='\t')}


def _stamp(path):
    try:
        s=path.stat()
        return [str(path.resolve()),s.st_size,s.st_mtime_ns,s.st_ino]
    except OSError:
        return [str(path.resolve()),None]


def _image(file, ref=None):
    obj=nb.load(file)
    if obj.ndim != 3 or (ref is not None and
            (obj.shape != ref.shape or not np.allclose(obj.affine,ref.affine,atol=.001))):
        raise ValueError('grid mismatch')
    a=obj.get_fdata(dtype=np.float32,caching='unchanged')
    if not np.isfinite(a).all():
        raise ValueError('nonfinite image')
    return obj,a


def _oxford_labels(file,ref):
    """Match Oxford BIP 1.9.2 JHU labels voxel-for-voxel before computing an IDP.

    https://git.fmrib.ox.ac.uk/fsl/bip/-/blob/1.9.2/bip/data/dMRI/TBSS/JHU-ICBM-labels-1mm.nii.gz
    Git LFS: 52093 bytes, SHA256 3c2bc4a2aab93d388afc8387a2c0af9c20c92beefb6f28030fb4e8c1ffa8989d.
    The digest below is of uint8 C-order voxels, independent of gzip headers.
    """
    im,a=_image(file,ref)
    affine=np.array([[-1,0,0,90],[0,1,0,-126],[0,0,1,-72],[0,0,0,1]])
    if a.shape!=(182,218,182) or not np.allclose(im.affine,affine,atol=1e-4):
        raise ValueError('grid mismatch')
    labels=a.astype('u1')
    if not np.array_equal(a,labels): raise ValueError('bad atlas')
    if labels.max()==50:
        # In the old atlas inferior fronto-occipital fasciculi are included
        # in external capsule. The uncinate and tapetum shift by two.
        labels[labels==45]=33
        labels[labels==46]=34
        labels[labels>46]-=2
    if hashlib.sha256(labels.tobytes()).hexdigest()!='99ba6fe3839e9ab63edb883f8454393c83e7e259cfd568caae54a61b105a3ef9':
        raise ValueError('JHU-48 voxel hash mismatch')
    return labels


def _bad(exc):
    if isinstance(exc,subprocess.CalledProcessError):
        return f'{Path(exc.cmd[0]).name} 退出码 {exc.returncode}'
    if isinstance(exc,FileNotFoundError) and exc.filename:
        return '缺少 '+Path(exc.filename).name
    if type(exc) is ValueError and exc.args and exc.args[0] in ('grid mismatch','nonfinite image','empty tract','empty mask','bad acquisition table','empty warped map','invalid weight','bad atlas','JHU-48 voxel hash mismatch'):
        return str(exc)
    return type(exc).__name__


def _eddy(dwi):
    """Same EDDY columns and NaN conventions as BIP 1.9.2 confound_gen."""
    values={}
    n=None
    try:
        n=int(np.loadtxt(dwi/'bvals').size)
    except (ValueError,OSError):
        pass
    def load(name,minimum):
        f=dwi/('eddy.eddy_'+name)
        if not f.exists():
            return None,'缺少 '+f.name
        try:
            x=np.loadtxt(f,ndmin=2)
            if x.shape[1]<minimum or (n and len(x)!=n) or len(x)<2 or np.isinf(x).any():
                return None,'EDDY 行列数或数值异常'
            return x,None
        except (ValueError,OSError):
            return None,'EDDY 文件未完整写入'
    x,why=load('movement_rms',2)
    for j in (0,1):
        ids=[str(field_number('diffusion_rigid')+3*j+k) for k in range(3)]
        if x is None or not np.isfinite(x[:,j]).any():
            values.update({i:(None,why or '运动列无有效数值') for i in ids})
        else:
            a=x[:,j]
            stats=[np.nanmean(a),np.nanpercentile(a,50),np.nanpercentile(a,90)]
            for idx,v in zip(ids,stats):
                values[idx]=(float(v),'EDDY movement_rms 第%d列，含首卷，mm'%(j+1))
    x,why=load('parameters',9)
    for idx,j in [(field_text('eddy_x'),6),(field_text('eddy_y'),7),(field_text('eddy_z'),8),(field_text('diffusion_translation'),1)]:
        if x is None or not np.isfinite(x[:,j]).any():
            values[idx]=(None,why or 'EDDY 参数列无有效数值')
        else:
            values[idx]=(float(np.nanstd(x[:,j],ddof=0)),f'EDDY parameters 第{j+1}列，SD，ddof=0')
    f=dwi/'eddy.eddy_outlier_report'
    if f.is_file():
        with f.open('rb') as stream:
            row=(float(sum(1 for _ in stream)), 'EDDY outlier_report 行数，两个 UKB 字段共用此计数')
    else:
        row=(None,'缺少 eddy.eddy_outlier_report')
        binary=dwi/'eddy.eddy_outlier_map'
        if binary.is_file():
            try:
                a=np.loadtxt(binary,skiprows=1,ndmin=2)
                if a.size and (not n or a.shape[0]==n) and np.isin(a,[0,1]).all():
                    row=(float(a.sum()),'EDDY outlier_map，按卷与层统计异常标记')
            except (ValueError,OSError):
                pass
    values[field_text('diffusion_spikes')]=values[field_text('outlier_count')]=row
    values[field_text('eddy_build')]=(None,'版本字典仅定义 eddy_cuda 6.0、8.0、10.2，未认定 HEAD 版本对应编码')
    return values


def _alignment(out, run, work, fsl):
    """HEAD TOPUP includes several b0s. Give the two polarities equal weight."""
    dwi,anat=out/'dwi',out/'anat'
    if (dwi/'b0_to_T1.nii.gz').is_file() and (dwi/'mask_source.txt').is_file():
        info=run('flirt','-ref',anat/'T1_brain.nii.gz','-in',dwi/'b0_to_T1.nii.gz',
                 '-schedule',fsl/'etc/flirtsch/measurecost1.sch','-refweight',anat/'T1_mask.nii.gz')
        number=float(info.split()[0])
        if not np.isfinite(number):raise ValueError('invalid number')
        return number,'BIP 双向代表 b0，Jacobian 校正与非零均值，T1 BBR 后加权 FLIRT measurecost1'
    im=nb.load(dwi/'topup_corrected.nii.gz')
    acq=np.loadtxt(dwi/'acqparams.txt',ndmin=2)
    pe,groups=np.unique(acq[:,:3],axis=0,return_inverse=True)
    groups=groups.reshape(-1)
    if (im.ndim!=4 or acq.shape!=(im.shape[3],4) or pe.shape!=(2,3)
            or not np.allclose(pe.sum(axis=0),0) or not np.allclose(acq[:,3],acq[0,3],rtol=.005)):
        raise ValueError('bad acquisition table')
    x=im.get_fdata(dtype=np.float32)
    if not np.isfinite(x).all():raise ValueError('nonfinite image')
    def nonzero_mean(a):
        count=(a!=0).sum(axis=-1)
        return np.divide(a.sum(axis=-1),count,out=np.zeros(a.shape[:3],np.float32),where=count>0)
    sides=np.stack([nonzero_mean(x[...,groups==side]) for side in (0,1)],axis=-1)
    ref=work/'b0.nii.gz'
    nb.save(nb.Nifti1Image(nonzero_mean(sides),im.affine),ref)
    run('epi_reg','--epi='+str(ref),'--t1='+str(anat/'T1.nii.gz'),
        '--t1brain='+str(anat/'T1_brain.nii.gz'),'--wmseg='+str(anat/'wmseg.nii.gz'),
        '--out='+str(work/'b0_T1'))
    info=run('flirt','-ref',anat/'T1_brain.nii.gz','-in',work/'b0_T1.nii.gz',
             '-schedule',fsl/'etc/flirtsch/measurecost1.sch','-refweight',anat/'T1_mask.nii.gz')
    number=float(info.split()[0])
    if not np.isfinite(number):raise ValueError('invalid number')
    return number,'HEAD 适配，TOPUP 各极性非零均值再等权，epi_reg 后 FLIRT measurecost1'


def _weights(tract, density, refpath, ref, work, run):
    """Oxford bb_IDP_diff_autoPtx. Never modify the original tractsNorm."""
    path=density
    if tract=='mcp':
        path=work/'mcp_masked.nii.gz'
        run('fslmaths',refpath,'-thr','1000','-bin','-ero','-ero','-mul',density,path,'-odt','float')
    # Use FSL's nonzero percentile including its CLI rounding, as in bb_IDP_diff_autoPtx.
    cap=run('fslstats',path,'-P','99').strip().split()[0]
    if not (np.isfinite(float(cap)) and float(cap)>0):
        raise ValueError('empty tract')
    weight_path=work/(tract+'_weighted.nii.gz')
    run('fslmaths',path,'-min',cap,'-mul','1e6','-div',cap,'-thr','1e5',weight_path,'-odt','float')
    _,w=_image(weight_path,ref)
    if np.any(w<0):raise ValueError('invalid weight')
    idx=np.flatnonzero(w)
    if not idx.size:raise ValueError('empty tract')
    return idx,w.ravel()[idx]


def _weighted(x, idx, weights):
    # The native FSL commands multiply in float32 and sum over the complete 1mm grid.
    # Zeros in a parameter map must remain in the weight denominator.
    num=np.multiply(x.ravel()[idx],weights,dtype=np.float32).sum(dtype=np.float64)
    den=weights.sum(dtype=np.float64)
    if not np.isfinite(num) or not np.isfinite(den) or den<=0:
        raise ValueError('invalid weight')
    return float(num/den)
def extract(out,resources,fields):
    """Return {UKB Field ID: (scalar or None, method or missing reason)} for one session."""
    out=Path(out).resolve()
    resources=Path(resources).resolve()
    mapping=_bindings()
    wanted=set(fields)&set(mapping)
    if not wanted:return {}
    dwi,tb,aptx,anat=out/'dwi',out/'tbss',out/'autoptx',out/'anat'
    fsl=Path(os.environ.get('FSLDIR') or resources/'fsl').resolve()
    refpath=fsl/'data/standard/FMRIB58_FA_1mm.nii.gz'
    jhu=fsl/'data/atlases/JHU/JHU-ICBM-labels-1mm.nii.gz'
    warp=tb/'FA_to_MNI_warp.nii.gz'
    skeleton=tb/'skeleton.nii.gz'
    results={k:v for k,v in _eddy(dwi).items() if k in wanted}
    for k in wanted-results.keys():results[k]=(None,'尚无对应派生图')
    # Use the original acquisition receipt. Never infer NODDI eligibility
    # from an unrelated map or an earlier session cache.
    receipt=dwi/'inputs.json'
    acq=acquisition_from_output(out) if receipt.is_file() else None
    maps=active_maps(PARAMS,acq) if acq else ()
    inputs=json.loads(receipt.read_text()) if receipt.is_file() else {}
    paired=inputs.get('topup',True)
    tractography=inputs.get('fit_tractography',True)
    for idx in wanted:
        category,metric,_=mapping[idx]
        if category == '135' and not tractography:
            results[idx]=(None,'本次未运行 AutoPtx')
        elif category in ('134','135') and metric not in maps:
            results[idx]=(None,'单壳未拟合 NODDI，'+metric+' 不适用' if acq=='DTI64'
                          else '缺少 dwi/inputs.json，无法核对采集协议')
    # Only cache successfully computed numbers. Interrupted stages are retried automatically.
    cachefile=out/'idp/dwi_cache.json'
    tmpbase=out/'idp/tmp'
    tmpbase.mkdir(mode=0o700,parents=True,exist_ok=True)
    try:
        old=json.loads(cachefile.read_text(encoding='utf8'))
        if not isinstance(old,dict):old={}
    except (ValueError,OSError):
        old={}
    saved={}
    src=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    common=[src,_DWI_MAP_SHA256,acq,_stamp(receipt),_stamp(fsl/'etc/fslversion')]
    def stamp(paths):
        return hashlib.sha256(json.dumps([common,[_stamp(x) for x in paths]]).encode()).hexdigest()
    def restore(idx,key):
        val=old.get(idx)
        if isinstance(val,list) and len(val)==3 and val[0]==key and isinstance(val[1],(float,int)) and np.isfinite(val[1]):
            saved[idx]=val
            results[idx]=(float(val[1]),val[2])
            return True
        return False
    def commit(idx,key,v,note):
        if np.isfinite(v):
            saved[idx]=[key,float(v),note]
            results[idx]=(float(v),note)
        else:results[idx]=(None,'未得到有限数值')
    with tempfile.TemporaryDirectory(prefix='dmri-',dir=tmpbase) as tmp:
        work=Path(tmp)
        env=dict(os.environ,FSLOUTPUTTYPE='NIFTI_GZ',FSLDIR=str(fsl),
                 OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 TMPDIR=tmp,PATH=str(fsl/'bin')+os.pathsep+os.environ.get('PATH',''))
        def run(cmd,*args):
            argv=[str(fsl/'bin'/cmd)]+[str(s) for s in args]
            return subprocess.run(argv,cwd=tmp,env=env,check=True,capture_output=True,
                                  text=True,timeout=480).stdout
        if field_text('alignment_diffusion') in wanted and not paired:
            results[field_text('alignment_diffusion')]=(None,'无反向 b0，缺少 TOPUP 校正的双向配准参考')
        elif field_text('alignment_diffusion') in wanted:
            files=[dwi/'topup_corrected.nii.gz',dwi/'acqparams.txt',fsl/'etc/flirtsch/measurecost1.sch',
                   fsl/'bin/epi_reg',fsl/'bin/flirt']+[anat/(s+'.nii.gz') for s in ('T1','T1_brain','wmseg','T1_mask')]
            sig=stamp(files+[dwi/'b0_to_T1.nii.gz',dwi/'mask_source.txt'])
            if not restore(field_text('alignment_diffusion'),sig):
                missing=next((p for p in files if not p.is_file()),None)
                if missing:results[field_text('alignment_diffusion')]=(None,'缺少 '+missing.name)
                else:
                    try:commit(field_text('alignment_diffusion'),sig,*_alignment(out,run,work,fsl))
                    except Exception as exc:results[field_text('alignment_diffusion')]=(None,'b0→T1 配准或测量失败，'+_bad(exc))
        ref=nb.load(refpath) if refpath.is_file() else None
        labels=None
        support=None
        weights={}
        def make_volume(k,source,standard):
            if standard.is_file() and not (k=='FA' and source.is_file() and warp.is_file() and ref is not None):
                _,x=_image(standard,ref)
            else:
                if not (source.is_file() and warp.is_file() and ref is not None):
                    raise FileNotFoundError(2,'missing',str(standard))
                tmpfile=work/(k+'_warp.nii.gz')
                run('applywarp','--rel','-i',source,'-r',refpath,'-w',warp,'-o',tmpfile)
                _,x=_image(tmpfile,ref)
            if not np.any(x):raise ValueError('empty warped map')
            if k=='FA' and ref is not None:
                x=np.where((ref.get_fdata(dtype=np.float32)>0)&(x>0),x,0)
            return x
        for k in maps:
            alias='AD' if k=='L1' else k
            standard=tb/(alias+'_MNI.nii.gz')
            if k=='L1' and not standard.exists():standard=tb/'L1_MNI.nii.gz'
            source=((out/'noddi'/(k+'.nii.gz')) if k in ('ICVF','ISOVF','OD') else
                    (tb/'fa.nii.gz' if k=='FA' else dwi/('dti_'+k+'.nii.gz')))
            paths=[standard,source,warp,refpath,fsl/'bin/applywarp']
            skey=stamp(paths+[skeleton,jhu])
            needs={}
            tracks={}
            for idx in sorted(wanted):
                cat,metric,region=mapping[idx]
                if metric!=k:continue
                if cat=='134':
                    if not restore(idx,skey):needs[idx]=int(region)
                elif cat=='135' and tractography:
                    density=aptx/region/'tractsNorm.nii.gz'
                    key=stamp(paths+[density,fsl/'bin/fslstats',fsl/'bin/fslmaths'])
                    if not restore(idx,key):
                        if not density.is_file():
                            results[idx]=(None,'缺少 AutoPtx '+region+' 归一化密度图')
                        elif ref is None:
                            results[idx]=(None,'缺 FMRIB58_FA_1mm 标准模板')
                        else:tracks[idx]=(region,density,key)
            # Never reuse JHU_*.txt: a 50-label atlas has changed membership
            # as well as numbering. Arithmetic averaging of ROI means is biased.
            if not needs and not tracks:continue
            try:
                x=make_volume(k,source,standard)
            except Exception as exc:
                for idx in [*needs,*tracks]:
                    results[idx]=(None,'标准空间 '+k+' 图不可用，'+_bad(exc))
                continue
            if needs:
                try:
                    if ref is None:raise FileNotFoundError(2,'missing',str(refpath))
                    if labels is None:labels=_oxford_labels(jhu,ref)
                    if support is None:
                        _,a=_image(skeleton,ref)
                        support=a>.5
                        if not support.any():raise ValueError('empty mask')
                    valid=support & (x!=0) & (labels>0)
                    n=np.bincount(labels[valid],minlength=49)
                    sums=np.bincount(labels[valid],weights=x[valid],minlength=49)
                    for idx,j in needs.items():
                        if n[j]:
                            commit(idx,skey,sums[j]/n[j],f'HEAD TBSS，Oxford JHU48 标签 {j}，骨架内 {n[j]} 个非零体素均值，{k}')
                        else:results[idx]=(None,f'JHU {j} 无可用非零骨架体素')
                except Exception as exc:
                    for idx in needs:results[idx]=(None,'骨架提取失败，'+_bad(exc))
            for idx,(tract,density,key) in tracks.items():
                if tract not in weights:
                    try:weights[tract]=_weights(tract,density,refpath,ref,work,run)
                    except Exception as exc:weights[tract]='AutoPtx '+tract+' 权重不可用，'+_bad(exc)
                w=weights[tract]
                if isinstance(w,str):results[idx]=(None,w)
                else:
                    try:
                        note=f'HEAD AutoPtx {tract}，{k}，非零 P99 封顶，保留≥10% P99'
                        if tract=='mcp':note+='，FMRIB58 ≥1000 后两次侵蚀'
                        commit(idx,key,_weighted(x,*w),note)
                    except Exception as exc:results[idx]=(None,'加权失败，'+_bad(exc))
            del x
        if saved:
            merged={**old,**saved}
            dest=work/'cache.json'
            dest.write_text(json.dumps(merged,ensure_ascii=False,allow_nan=False),encoding='utf8')
            os.replace(dest,cachefile)
    return results
