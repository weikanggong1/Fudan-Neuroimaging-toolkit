"""GRE scalar measures with validated ppb susceptibility and millisecond T2*."""
from reference_config import CONFIGURED, field_number, field_text
from pathlib import Path
import json,sys,os,subprocess
import nibabel as nb
import numpy as np
from scipy import ndimage as ndi
from finish_mni import resolve

FIRST=(10,49,11,50,12,51,13,52,17,53,18,54,26,58)
T2IDS=(list(range(field_number('decay_begin'),field_number('task_region_begin')))+[field_number('decay_extra'),field_number('decay_extra_partner')]) if CONFIGURED else []
QIDS=(list(range(field_number('chi_begin'),field_number('decay_extra')))) if CONFIGURED else []

def acquisition(out):
    echoes=json.loads((out/'gre/susceptibility.json').read_text())['echoes']
    return len(echoes),float(echoes[0]['field_T'])

def alignment_cost(out):
    """BIP GRE registration. Older registration_cost.txt was a different, native RMS cost."""
    reg=out/'gre_reg'
    cache=reg/'registration_cost_bip.txt'
    note='已配准至 T1 的首回波幅度，FLIRT measurecost1，T1 脑掩膜加权'
    if cache.is_file():
        text=cache.read_text()
    else:
        src=reg/'magnitude_echo1_to_T1.nii.gz'
        t1=out/'anat/T1_brain.nii.gz'
        mask=out/'anat/T1_mask.nii.gz'
        fsl=os.environ.get('FSLDIR')
        if not fsl or not all(p.is_file() for p in (src,t1,mask)):
            return None,'重算配准质量需要 FSLDIR、已配准首回波、T1 脑图及其掩膜'
        cmd=[str(Path(fsl)/'bin/flirt'),'-in',str(src),'-ref',str(t1),'-refweight',str(mask),
             '-schedule',str(Path(fsl)/'etc/flirtsch/measurecost1.sch')]
        try:
            text=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=300,
                                env=dict(os.environ,LC_ALL='C',OMP_NUM_THREADS='1')).stdout
        except (OSError,subprocess.SubprocessError) as exc:
            return None,'FLIRT 无法重算首回波配准质控，'+type(exc).__name__
    for line in text.splitlines():
        try:value=float(line.split()[0])
        except (IndexError,ValueError):continue
        if np.isfinite(value):return value,note
    return None,'FLIRT 没有输出有效配准代价'


def csf_source(out):
    """Do not read a stale vendor map or orphaned CSF derivatives as new data."""
    from qsm_csf import sha
    raw=out/'gre/QSM_vendor.nii.gz'
    record=out/'gre_reg/csf_reference.json'
    if not raw.is_file():
        if record.exists():raise ValueError('CSF record without its source QSM')
        return None
    if not record.is_file():raise ValueError('CSF-referenced QSM missing')
    info=json.loads(record.read_text())
    from gre_scanner import ppb_proof
    ppb_proof(raw.parent)
    if (info.get('units')!='ppb' or info.get('physical_units_confirmed') is not True
            or info['source_sha256'].get('QSM_vendor.json')!=sha(raw.parent/'QSM_vendor.json')):
        raise ValueError('Missing or stale ppb provenance for CSF-referenced QSM')
    offset=float(info['reference_value'])
    if not np.isfinite(offset) or sha(raw)!=info['source_sha256'][raw.name]:
        raise ValueError('Invalid CSF reference or changed input QSM')
    for name in ('QSMcsf','QSMcsfCoverage'):
        for space in ('T1','MNI1'):
            p=resolve(out,f'gre_reg/{name}_to_{space}.nii.gz')
            if sha(p)!=info['output_sha256'][p.name]:
                raise ValueError('Changed CSF output '+p.name)
    return offset

def img(path,ref=None):
    n=nb.load(str(path))
    if ref is not None and (n.shape!=ref.shape or not np.allclose(n.affine,ref.affine,atol=.001)):
        raise ValueError(f"geometry mismatch {path.name}")
    a=n.get_fdata(dtype=np.float32)
    if a.ndim!=3 or not np.isfinite(a).all(): raise ValueError(path)
    return n,a

def check(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reg=out/'gre_reg'
    anat=out/'anat'
    t,b=img(anat/'T1_brain.nii.gz')
    m=img(anat/'T1_mask.nii.gz',t)[1]>0
    valid=img(reg/'valid_brain_to_T1.nii.gz',t)[1]>.5
    g=img(reg/'magnitude_rms_to_T1.nii.gz',t)[1]
    z=img(reg/'T2star_ms_to_T1.nii.gz',t)[1]
    use=valid & m & (z>0)
    if not use.any():raise ValueError('No valid registered T2* voxels in T1 brain')
    ne,field=acquisition(out)
    h=np.loadtxt(reg/'header.mat')
    M=np.loadtxt(reg/'gre_to_t1.mat')
    R=M@np.linalg.inv(h)
    shift=np.linalg.norm(((R-np.eye(4))@np.r_[np.array(t.shape)*nb.affines.voxel_sizes(t.affine)/2,1])[:3])
    angle=np.degrees(np.arccos(np.clip((np.trace(R[:3,:3])-1)/2,-1,1)))
    qc={'echo_count':ne,'field_T':field,'t1_coverage':float(use.sum()/m.sum()),'center_shift_mm':float(shift),'rotation_deg':float(angle),
        'valid_brain_voxels_T1':int(use.sum()),'median_T2star_ms':float(np.median(z[use]))}
    qa=reg/'QSM_vendor_to_T1.nii.gz'
    q=img(qa,t)[1] if qa.exists() else None
    limits=(0,1)
    if q is not None:
        from gre_scanner import ppb_proof
        ppb_proof(out/'gre')
        qc['QSM_units']='ppb'
        qc['QSM_nonzero_in_T1_mask']=int((m & (q!=0)).sum())
        qc['QSM_nonzero_inside_fraction']=float((m & (q!=0)).sum()/max((q!=0).sum(),1))
        if qc['QSM_nonzero_in_T1_mask']:
            limits=np.percentile(q[m & (q!=0)],[.5,99.5])
            qc['QSM_ppb_percentiles_0p5_99p5']=limits.tolist()
    swi=reg/'SWI_vendor_to_T1.nii.gz'
    if swi.is_file():
        s=img(swi,t)[1]
        qc['SWI_nonzero_in_T1_mask']=int((m & (s!=0)).sum())
        if not qc['SWI_nonzero_in_T1_mask']:raise ValueError('No scanner SWI coverage in T1 brain')
        del s
    fig,axs=plt.subplots(4,4,figsize=(10,10),facecolor='black',layout='constrained')
    center=ndi.center_of_mass(m)
    for j,offset in enumerate([-22,-7,8,23]):
        k=int(np.clip(center[2]+offset/t.header.get_zooms()[2],0,t.shape[2]-1))
        for i,(v,name,l,u) in enumerate([(b,'T1w',0,np.percentile(b[m],99)),(g,'GRE RMS',0,np.percentile(g[m],99)),
            (z,'T2* ms',5,90),(q,'QSM vendor (ppb)',*limits)]):
            ax=axs[i,j];ax.axis('off')
            if v is None:continue
            sl=np.where(m[:,:,k],v[:,:,k],np.nan).T
            ax.imshow(sl,cmap='gray' if i!=2 else 'magma',origin='lower',vmin=l,vmax=u)
            if i in (0,1):ax.contour(m[:,:,k].T,[.5],colors='cyan',linewidths=.45)
            ax.set_title(f'{name}   z={k}',fontsize=9,color='white')
    fig.savefig(reg/'gre_qc.png',dpi=125);plt.close(fig)
    qc['pass']=bool(qc['t1_coverage']>.55 and shift<15 and angle<12 and qc.get('QSM_nonzero_inside_fraction',1)>.75)
    (reg/'qc.json').write_text(json.dumps(qc,indent=2,allow_nan=False)+'\n')
    print(qc)
    if not qc['pass']: raise ValueError('GRE alignment needs review')

def extract(out,resources,fields):
    out,resources=Path(out),Path(resources)
    reg=out/'gre_reg'
    a=out/'anat'
    result={str(i):(None,'未取得对应区域的有效图像') for i in T2IDS+QIDS+[field_number('alignment_echo')]}
    result[field_text('sequence_flag')]=(None,'UKB 暂时变更扫描协议的标记不适用于 HEAD')
    if not (reg/'qc.json').exists() or not json.loads((reg/'qc.json').read_text()).get('pass'):
        return {k:(None,'等待 GRE 配准或配准质控未通过') for k in result}
    ne,field=acquisition(out)
    if field_text('alignment_echo') in fields:result[field_text('alignment_echo')]=alignment_cost(out)
    offset=csf_source(out) if any(str(i) in fields for i in QIDS) else None
    audit={}
    def region(fid,data,roi,valid,method):
        n=int(roi.sum())
        keep=roi&valid
        k=int(keep.sum())
        fid=str(fid)
        audit[fid]={'voxels':n,'valid_voxels':k,'valid_fraction':k/max(n,1),'method':method,
                    'echo_count':ne,'field_T':field}
        if k<10 or k<.7*n:
            result[fid]=(None,f'有效覆盖不足 {k}/{n}')
        else:
            result[fid]=(float(np.median(data[keep])),f'{method}，有效体素 {k}/{n}')
    for space in ('T1','MNI1'):
        label=a/'first/T1_first_all_fast_firstseg.nii.gz'
        if space=='T1' and not label.is_file():continue
        def mapped(name):return resolve(out,f'gre_reg/{name}_to_{space}.nii.gz')
        t,z=img(mapped('T2star_ms'))
        valid=(img(mapped('valid_brain'),t)[1]>.5)&(z>0)
        f=mapped('QSMcsf')
        q=img(f,t)[1] if offset is not None else None
        # A measured zero inside the QSM volume is a valid number. Ignore exterior padding only.
        if q is not None:
            covered=img(mapped('QSMcsfCoverage'),t)[1]>.5
            if space=='T1': covered &= img(a/'T1_mask.nii.gz',t)[1]>.5
        if space=='T1':
            lab=img(label,t)[1]
            rois=((i,lab==code,'FIRST '+str(code)) for i,code in enumerate(FIRST))
        else:
            rois=((14+i,img(resources/'idp/gre'/f'SN_mask_{side}.nii.gz',t)[1]>0,'Oxford SN '+side) for i,side in enumerate(['Left','Right']))
        for i,roi,name in rois:
            region(T2IDS[i],z,roi,valid,name+f'，{field:g} T，{ne} 回波 T2* 中位数，ms'+('，完整解剖掩膜' if i>=14 else ''))
            if q is not None:
                if i<14:roi=ndi.binary_erosion(roi,structure=np.ones((3,3,1),bool))
                region(QIDS[i],q,roi,covered,name+f'，{field:g} T，{ne} 回波，侧脑室 CSF 归零后中位数，减去 {offset:.8g} ppb，保留厂商方向，物理极性未独立核实'+('，无正值筛选' if i>=14 else '，平面内腐蚀 1 次'))
                audit[str(QIDS[i])]['units']='ppb'
            else:result[str(QIDS[i])]=(None,'无扫描仪 QSM 图')
    (out/'idp'/'gre_regions.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    return {k:v for k,v in result.items() if k in fields}

if __name__=='__main__':
    if sys.argv[1]!='--qc':raise ValueError('Usage: --qc SESSION')
    check(Path(sys.argv[2]))
