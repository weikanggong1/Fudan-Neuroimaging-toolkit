"""Read HEAD structural derivatives, return UKB Field IDs without altering derivatives.

Label keys: UKB Showcase resource 2006 and Oxford FBP v1.5 bb_IDP/list.txt.
The row number of a participant is never used to associate the input files.
"""
from reference_config import private_file, field_number, field_text
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nb
import numpy as np
from scipy.ndimage import binary_erosion


ATLAS = {"aparc-Desikan":"aparc", "aparc-DKTatlas":"aparc.DKTatlas",
         "aparc-a2009s":"aparc.a2009s", "aparc-pial":"aparc.pial",
         "wg":"w-g.pct", "BA-exvivo":"BA_exvivo"}


def _number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def _key(s):
    # Oxford's fix_headers changes separators and ampersands, preserving case.
    return s.strip().replace("_and_", "&").replace("_", "-").replace("&", "+")


def _read_stats(file):
    """Parse native FreeSurfer Measure and ColHeaders lines without positional guesses."""
    measures, table, columns = {}, {}, []
    if not file.is_file():
        return measures, table
    for line in file.read_text(errors="replace").splitlines():
        line = line.strip()
        if line.startswith("# Measure "):
            parts = [p.strip() for p in line[10:].split(",")]
            if len(parts) >= 5:
                val = _number(parts[-2])
                for token in set(parts[:2]):
                    # Cortex, for instance, is reused for area, thickness and vertex count.
                    measures[token] = val if token not in measures else None
        elif line.startswith("# ColHeaders"):
            columns = line.split()[2:]
        elif line and not line.startswith("#") and "StructName" in columns:
            row = line.split()
            if len(row) != len(columns):
                continue
            entry = dict(zip(columns,row))
            name = _key(entry["StructName"])
            if name in table:
                table[name] = {}
            else:
                table[name] = {col:_number(val) for col,val in entry.items() if col != "StructName"}
    return measures, table


def _aseg(header, rows, hemi, measure, label):
    if measure == "number" and label == "HolesBeforeFixing":
        return header.get(hemi+"SurfaceHoles")
    if measure == "volume-ratio":
        return header.get(label)
    if measure == "volume":
        names = {"BrainSeg":"BrainSegVol","BrainSegNotVent":"BrainSegVolNotVent",
                 "BrainSegNotVentSurf":"BrainSegVolNotVentSurf",
                 "SubCortGray":"SubCortGrayVol","TotalGray":"TotalGrayVol",
                 "SupraTentorial":"SupraTentorialVol",
                 "SupraTentorialNotVent":"SupraTentorialVolNotVent",
                 "EstimatedTotalIntraCranial":"eTIV","VentricleChoroid":"VentricleChoroidVol",
                 "Cortex":hemi+"CortexVol","CerebralWhiteMatter":hemi+"CerebralWhiteMatterVol"}
        if label in names:
            return header.get(names[label])
    prefix = {"lh":"Left-","rh":"Right-","global":""}[hemi]
    row = rows.get(prefix+label,{})
    if label=="Thalamus-Proper" and not row:
        # Same FreeSurfer label, 10 on left and 49 on right, renamed in 7.x.
        alt = rows.get(prefix+"Thalamus",{})
        if alt.get("SegId")=={"lh":10,"rh":49}[hemi]:
            row = alt
    if measure == "volume":
        return row.get("Volume_mm3")
    if measure == "intensity":
        return row.get("normMean",row.get("Mean"))
    return None


def _surface(header, rows, atlas, hemi, measure, label):
    if label == "TotalSurface":
        return header.get("PialSurfArea" if atlas=="aparc-pial" else "WhiteSurfArea")
    if label == "GlobalMeanThickness":
        return header.get("MeanThickness")
    if atlas == "wg":
        for name in (label, "ctx-"+hemi+"-"+label, hemi+"-"+label):
            if name in rows:
                return rows[name].get("Mean",rows[name].get("PctMean"))
        return None
    if atlas == "BA-exvivo" and label+"-exvivo" in rows:
        label += "-exvivo"
    return rows.get(label,{}).get({"area":"SurfArea","volume":"GrayVol","thickness":"ThickAvg"}[measure])


def _subvolume(mri, extra, atlas, hemi, cache, label):
    if atlas in ("HippSubfield","AmygNuclei"):
        stage = "hippoamyg"
        part = "hippoSfVolumes" if atlas=="HippSubfield" else "amygNucVolumes"
        names = [f"{hemi}.{part}-T1{suffix}.v{v}.txt" for v in (22,21) for suffix in ("-AN","")]
    elif atlas=="ThalamNuclei":
        stage = "thalamus"
        names = [f"ThalamicNuclei.v{v}.T1.volumes.txt" for v in (13,12,10)]
        label = ("Left-" if hemi=="lh" else "Right-")+label
    elif atlas=="Brainstem":
        stage = "brainstem"
        names = ["brainstemSsVolumes.v13.txt","brainstemSsVolumes.v12.txt"]
    else:
        return None, "未识别的分区"
    # A running segmentation may already have opened its volume tables. Only consume
    # the independently validated copy when its matching stage marker is present.
    if extra.is_dir():
        if not (extra/"scripts"/("head_"+stage+".ok")).is_file():
            return None,"等待该亚区的独立校验 "+stage
        mri = extra/"mri"
        if stage=="hippoamyg" and (extra/"scripts/head_mode").is_file():
            flavor=(extra/"scripts/head_mode").read_text().strip()
            names=[s for s in names if "-"+flavor+".v" in s]
    name = next((s for s in names if (mri/s).is_file()), None)
    if name is None:
        return None, "缺少独立亚区分割文件 " + " 或 ".join(names)
    if name not in cache:
        values = {}
        for line in (mri/name).read_text(errors="replace").splitlines():
            row = line.split()
            if len(row)==2:
                key = _key(row[0])
                values[key] = _number(row[1]) if key not in values else None
        cache[name] = values
    val = cache[name].get(label)
    if val is None and label=="Corticoamygdaloid-transitio":
        val = cache[name].get("Corticoamygdaloid-transition")
    note = ("FreeSurfer 亚区 " if val is not None else "缺少对应标签 ")+name
    if name.startswith("ThalamicNuclei.v12."):
        note += "，按分区名称对应 FBP v10，使用 FS7.1.1 的 v12 分割"
    return val, note


def _fs(entries, out, add):
    subject = out/"subjects"/(out.parent.name+"_"+out.name)
    extra = out/"fs_extra"/"subjects"/subject.name
    stats, mri = subject/"stats", subject/"mri"
    cache, subcache = {}, {}
    complete = (subject/"scripts/recon-all.done").is_file()
    for fid, name, _ in entries:
        if not complete:
            add(fid,None,"本次访视没有 FreeSurfer 完成标记")
            continue
        if str(fid)==field_text('reconstruction_begin'):
            if (mri/"FLAIR.mgz").is_file():
                add(fid,1,"FreeSurfer 已输出 FLAIR.mgz")
            else:
                log = subject/"scripts/recon-all.log"
                if log.is_file() and "-FLAIR" not in log.read_text(errors="ignore"):
                    add(fid,0,"FreeSurfer 已完成，日志无 FLAIR 参数且无 FLAIR.mgz")
                else:
                    add(fid,None,"FreeSurfer 未见 FLAIR.mgz，使用状态需核实")
            continue
        atlas, hemi, measure, label = name.split("_",3)
        try:
            if atlas=="aseg" or atlas in ATLAS:
                filename = "aseg.stats" if atlas=="aseg" else hemi+"."+ATLAS[atlas]+".stats"
                if filename not in cache:
                    cache[filename] = _read_stats(stats/filename)
                header, rows = cache[filename]
                if not header and not rows:
                    add(fid,None,"统计文件缺失或不可读 "+filename)
                    continue
                value = (_aseg(header,rows,hemi,measure,label) if atlas=="aseg"
                         else _surface(header,rows,atlas,hemi,measure,label))
                if value is None and atlas=='aseg' and label=='BrainSegNotVentSurf' and measure=='volume':
                    # Some FreeSurfer releases keep this exact Measure only in brainvol.stats.
                    filename='brainvol.stats'
                    measures,_=_read_stats(stats/filename)
                    value=measures.get('BrainSegVolNotVentSurf')
                add(fid,value,("FreeSurfer " if value is not None else "分区或统计列缺失 ")+filename+" "+label)
            else:
                add(fid,*_subvolume(mri,extra,atlas,hemi,subcache,label))
        except (OSError, ValueError, KeyError) as exc:
            add(fid,None,"FreeSurfer 统计读取失败 "+type(exc).__name__)


def _digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def _path(anat,rel):
    from finish_mni import resolve
    return resolve(anat.parent,'anat/'+rel)


def sienax_report(anat):
    """Never silently mix the prior standalone FSL SIENAX and UKB branch."""
    folder='sienax_ukb' if (anat/'sienax_ukb').exists() else 'sienax'
    root=anat/folder
    proof=json.loads((root/'ukb_reference.json').read_text())
    report=root/'report.sienax'
    if (proof.get('method')!='BIP_pairreg_FAST_v1' or proof.get('report_sha256')!=_digest(report)
        or proof.get('matrix_sha256')!=_digest(_path(anat,folder+'/I2std.mat'))):
        raise ValueError('Unverified SIENAX report')
    paths=['T1_iso.nii.gz','T1_brain_pre.nii.gz','MNI_to_T1_warp.nii.gz']+[
            'fast/T1_brain_pve_%d.nii.gz'%i for i in range(3)]
    if proof['sources']!={Path(p).name:_digest(_path(anat,p)) for p in paths}:
        raise ValueError('SIENAX input mismatch')
    return report


def _sienax(anat, add):
    f=sienax_report(anat)
    rows = {}
    if f.is_file():
        for line in f.read_text(errors="replace").splitlines():
            record = line.split()
            if record and record[0] in ("VSCALING","pgrey","vcsf","GREY","WHITE","BRAIN"):
                rows[record[0]] = record[1:] if record[0] not in rows else []
    pairs = [("VSCALING",0)] + [(k,i) for k in ("pgrey","vcsf","GREY","WHITE","BRAIN") for i in (0,1)]
    for idx,(key,pos) in enumerate(pairs,field_number('size_begin')):
        row = rows.get(key,[])
        v = _number(row[pos]) if pos<len(row) else None
        if v is None or v<=0:
            add(idx,None,"缺少有效 SIENAX 报告项 "+key)
        else:
            add(idx,v,"Oxford BIP SIENAX "+key+"，复用 FAST 和逆向非线性配准，pairreg 缩放")


def _first(anat, entries, add):
    img = nb.load(anat/"first/T1_first_all_fast_firstseg.nii.gz")
    x = np.asanyarray(img.dataobj)
    if x.ndim!=3 or not np.isfinite(x).all() or not np.all(x==np.rint(x)):
        raise ValueError("FIRST segmentation")
    mm3 = abs(float(np.linalg.det(img.affine[:3,:3])))
    labels, counts = np.unique(x,return_counts=True)
    freq = dict(zip(labels,counts))
    for fid,_,label in entries:
        n = int(freq.get(label,0))
        add(fid,n*mm3 if n else None,("FIRST 标签 " if n else "FIRST 缺少标签 ")+str(label))


def _wmh(out, add):
    base=out/'bianca'
    f=base/'pwmh_dwmh_output/WMH_tot_pvent_deep_10mm.txt'
    cols = ((field_text('lesion_total'),"total"),(field_text('lesion_inner'),"periventricular"),(field_text('lesion_outer'),"deep"))
    if f.is_file():
        volumes=np.loadtxt(f)
    else:
        # Legacy HEAD sessions have only the probability and two native masks.
        with tempfile.TemporaryDirectory(prefix='wmh-') as tmp:
            _fsl('bianca_perivent_deep',base/'WMH_mask.nii.gz',
                 base/'T1_unbiased_ventmask.nii.gz','0','2',tmp)
            volumes=np.loadtxt(Path(tmp)/'pwmh_dwmh_output'/f.name)
    if volumes.shape!=(3,) or not np.isfinite(volumes).all() or np.any(volumes<0):
        raise ValueError("WMH table")
    values=dict(zip([k for _,k in cols],volumes))
    if not math.isclose(values["total"],values["periventricular"]+values["deep"],abs_tol=.001,rel_tol=1e-6):
        raise ValueError("WMH total")
    for fid,k in cols:
        add(fid,values[k],"T1 与 FLAIR 的 BIANCA，概率阈值 0.8，脑室周围界限 10 mm，单位 mm³")


def _fsl(tool, *args):
    fsldir = os.environ.get("FSLDIR")
    binary = str(Path(fsldir)/"bin"/tool) if fsldir else shutil.which(tool)
    if not binary:
        raise FileNotFoundError(tool)
    env = dict(os.environ,FSLOUTPUTTYPE="NIFTI_GZ",LC_ALL="C")
    if fsldir:
        env['PATH']=str(Path(fsldir)/'bin')+os.pathsep+env.get('PATH','')
    return subprocess.run([binary,*map(str,args)],check=True,env=env,capture_output=True,
                          text=True,timeout=900).stdout


def _fast(anat, resources, entries, add):
    choices = [resources/"templates/GMatlas/GMatlas.nii.gz",
               resources/"GMatlas/GMatlas.nii.gz", resources/"GMatlas.nii.gz"]
    if os.environ.get("HEAD_GMATLAS"):
        choices.insert(0, Path(os.environ["HEAD_GMATLAS"]))
    atlas = next((p for p in choices if p.is_file()),None)
    if atlas is None:
        for fid,_,_ in entries:
            add(fid,None,"缺少牛津 UKB GMatlas 139 区模板")
        return
    a = nb.load(atlas)
    lab = np.asanyarray(a.dataobj)
    if lab.ndim!=3 or not np.array_equal(np.unique(lab),np.arange(140)):
        raise ValueError("Expected Oxford labels 0 to 139")
    pve = nb.load(anat/"fast/T1_brain_pve_1.nii.gz")
    with tempfile.TemporaryDirectory(prefix="head_gm_") as tmp:
        native = Path(tmp)/"gm_to_t1.nii.gz"
        _fsl("applywarp","--rel","--interp=nn","-i",atlas,"-r",anat/"T1.nii.gz",
             "-w",_path(anat,"MNI_to_T1_warp.nii.gz"),"-o",native)
        im = nb.load(native)
        if im.shape!=pve.shape or not np.allclose(im.affine,pve.affine,atol=.001):
            raise ValueError("FAST geometry")
        atlas_t1 = np.asarray(im.dataobj,dtype=np.int16)
        gm = np.asarray(pve.dataobj,dtype=np.float32)
        if not np.isfinite(gm).all() or gm.min()<-.001 or gm.max()>1.001:
            raise ValueError("Invalid GM PVE")
        sums = np.bincount(atlas_t1.ravel(),weights=gm.ravel(),minlength=140)
        counts = np.bincount(atlas_t1.ravel(),minlength=140)
        mm3 = abs(float(np.linalg.det(pve.affine[:3,:3])))
        for fid,_,region in entries:
            add(fid, mm3*sums[region] if counts[region] else None,
                ("FAST 灰质部分容积求和，UKB GMatlas " if counts[region] else "回投后分区为空 ")+str(region))


def _nonlinear_cost(anat,ref,mask,schedule,fsl,tools):
    # This is a QC resampling of the pre-bias image, not the publication map.
    # Keep the 1 mm image transient. Never reuse the archived legacy 2 mm cost.
    source=anat/'T1_iso.nii.gz'
    warp=_path(anat,'T1_to_MNI_warp.nii.gz')
    # BIP uses its own mask for skull stripping, then FSL's for -refweight.
    # Retain the original cost convention for the legacy 2 mm fit.
    extraction=(tools/'ukb_oxford_1_9_2/MNI152_T1_1mm_brain_mask.nii.gz'
                if nb.load(warp).shape[:3]==(182,218,182) else mask)
    folder=anat.parent/'idp/tmp'
    folder.mkdir(parents=True,exist_ok=True)
    cache=folder/'struct_alignment_1mm.json'
    paths=[source,warp,ref,mask,extraction,schedule,fsl/'bin/applywarp',fsl/'bin/flirt',Path(__file__)]
    signature=[_digest(p) for p in paths]
    if cache.is_file():
        old=json.loads(cache.read_text())
        if old.get('signature')==signature and _number(old.get('value')) is not None:
            return old['value']
    with tempfile.TemporaryDirectory(prefix='t1cost-',dir=folder) as tmp:
        p=Path(tmp)/'mapped.nii.gz'
        _fsl('applywarp','--rel','--interp=spline','-i',source,'-w',warp,'-r',ref,'-o',p)
        _fsl('fslmaths',p,'-mas',extraction,p)
        value=_number(_fsl('flirt','-in',p,'-ref',ref,'-refweight',mask,'-schedule',schedule).split()[0])
        if value is None:raise ValueError('Invalid non-linear registration cost')
        staged=Path(tmp)/'cache.json'
        staged.write_text(json.dumps(dict(signature=signature,value=value)))
        staged.replace(cache)
    return value


def _jacobian_cost(anat, fsl):
    """The deformation statistic uses the standard FSL brain mask on the actual FNIRT grid."""
    jac=_path(anat,'T1_to_MNI_jac.nii.gz')
    warp=_path(anat,'T1_to_MNI_warp.nii.gz')
    grids={(182,218,182):1,(91,109,91):2}
    fitting=None
    if warp.is_file():
        w=nb.load(warp)
        fitting=grids.get(w.shape[:3])
        if fitting is None or w.shape[3:]!=(3,):
            raise ValueError('Unexpected T1 warp grid')
    provenance=anat/'affine_qc.json'
    if provenance.is_file():
        recorded=json.loads(provenance.read_text()).get('registration',{}).get('resolution_mm')
        if recorded is not None:
            if recorded not in (1,2) or (fitting and fitting!=recorded):
                raise ValueError('FNIRT grid differs from its registration record')
            fitting=recorded
    if not jac.is_file():
        # Only the old 2 mm scalar maps were eligible for removal. Never
        # substitute a legacy cached value for a lost 1 mm measurement.
        cache=anat.parent/'mni/structural_qc.json'
        if fitting!=1 and cache.is_file():
            row=json.loads(cache.read_text()).get(field_text('deformation'),{})
            value=_number(row.get('value'))
            if value is not None and value>=0:
                return value,'MNI 2 mm 脑掩膜内 FNIRT Jacobian 与 1 的均方差缓存'
        raise ValueError('Missing FNIRT Jacobian')
    j=nb.load(jac)
    mm=grids.get(j.shape)
    if mm is None or (fitting is not None and fitting!=mm):
        raise ValueError('Jacobian and warp grids differ')
    m=nb.load(fsl/f'data/standard/MNI152_T1_{mm}mm_brain_mask.nii.gz')
    if (m.shape!=j.shape or not np.allclose(j.affine,m.affine,rtol=0,atol=.001)
        or (warp.is_file() and not np.allclose(w.affine,j.affine,rtol=0,atol=.001))):
        raise ValueError('Jacobian grid')
    v=np.asanyarray(j.dataobj)[np.asanyarray(m.dataobj)>0].astype(np.float64)
    if not v.size or not np.isfinite(v).all():raise ValueError('Invalid Jacobian')
    return float(np.mean((v-1.)**2)),f'MNI {mm} mm 脑掩膜内 FNIRT Jacobian 与 1 的均方差'


def _quality(anat, add, resources):
    fsl = Path(os.environ.get("FSLDIR","/nonexistent"))
    mask = fsl/"data/standard/MNI152_T1_1mm_brain_mask.nii.gz"
    ref = fsl/"data/standard/MNI152_T1_1mm_brain.nii.gz"
    schedule = fsl/"etc/flirtsch/measurecost1.sch"
    for fid,source,target,weight in [
        (field_text('alignment_linear'),anat/"T1_brain_pre.nii.gz",ref,mask),
        (field_text('alignment_secondary'),anat/"FLAIR_brain_pre.nii.gz",anat/"T1_brain_pre.nii.gz",anat/"T1_mask.nii.gz")]:
        if not all(p.is_file() for p in (source,target,weight,schedule)):
            add(fid,None,"缺少 FLIRT 配准质控图像、模板或 measurecost1.sch")
            continue
        args = ["-in",source,"-ref",target,"-refweight",weight,"-schedule",schedule]
        if fid==field_text('alignment_linear'):
            args.extend(["-init",_path(anat,"T1_to_MNI_linear.mat")])
        try:
            q = _number(_fsl("flirt",*args).split()[0])
            add(fid,q,"FLIRT measurecost1，"+("原工作网格 FLAIR 对 T1" if fid==field_text('alignment_secondary') else "MNI 1 mm 参考"))
        except (OSError,subprocess.SubprocessError,IndexError):
            add(fid,None,"FLIRT measurecost1 未完成")
    try:
        add(field_number('alignment_nonlinear'),_nonlinear_cost(anat,ref,mask,schedule,fsl,resources),"FLIRT measurecost1，校正偏场前 T1 到 MNI 1 mm")
    except (OSError,ValueError,subprocess.SubprocessError,IndexError):
        add(field_number('alignment_nonlinear'),None,"缺少 1 mm 参考或非线性配准复算失败")
    try:
        add(field_number('deformation'),*_jacobian_cost(anat,fsl))
    except (OSError,ValueError,nb.filebasedimages.ImageFileError):
        add(field_number('deformation'),None,"缺少原拟合网格的 FNIRT Jacobian 或对应 MNI 脑掩膜")
    im=nb.load(anat/"T1_iso.nii.gz")
    seg=nb.load(anat/"fast/T1_brain_pveseg.nii.gz")
    if im.shape!=seg.shape or not np.allclose(im.affine,seg.affine,atol=.001):
        raise ValueError("FAST tissue mismatch")
    data=np.asarray(im.dataobj,dtype=np.float32)
    labels=np.asanyarray(seg.dataobj)
    means=[]
    for lab in (2,3):
        mask=binary_erosion(labels==lab,structure=np.ones((3,3,3),bool))
        if not mask.any():
            return
        means.append(float(np.mean(data[mask],dtype=np.float64)))
    grey,white=means
    # BIP reproduces the original integer rounding with round(), not truncation.
    grey,white=round(grey,6),round(white,6)
    brain,contrast=int(round((grey+white)/2)),int(round(white-grey))
    noise=data[(data>.001)&(data<int(round(brain/10)))]
    if noise.size<2:
        return
    sd=round(float(noise.std(ddof=1,dtype=np.float64)),6)
    for fid,denom in ((field_number('noise_signal'),brain),(field_number('noise_contrast'),contrast)):
        if denom>0:
            add(fid,sd/denom,"BIP 低强度背景及腐蚀后灰白质估计，HEAD T1 工作网格，未去面部")


def extract(out, resources, fields):
    """Return only IDs present in both the supplied Showcase dictionary and resource 2006."""
    out = Path(out).resolve()
    resources = Path(resources).resolve()
    keys = set(map(str,fields))
    with private_file("struct_fields.tsv").open(encoding="utf-8") as f:
        rows = [(r["field_id"],r["fmrib_name"],int(r["roi_label"] or 0))
                for r in csv.DictReader(f,delimiter="\t") if r["field_id"] in keys]
    result = {}
    def add(fid,value,remark):
        fid=str(fid)
        if fid in keys:
            result[fid]=(_number(value),str(remark))
    def part(low,high):
        return [r for r in rows if low<=int(r[0])<=high]
    a = out/"anat"
    first,fast,fs=part(field_number('subcortical_begin'),field_number('subcortical_end')),part(field_number('atlas_begin'),field_number('atlas_end')),part(field_number('reconstruction_begin'),field_number('reconstruction_end'))
    jobs=[
        ("SIENAX",part(field_number('size_begin'),field_number('tissue_native')),lambda:_sienax(a,add)),
        ("FIRST",first,lambda:_first(a,first,add)),
        ("BIANCA",part(field_number('lesion_inner'),field_number('lesion_outer'))+part(field_number('lesion_total'),field_number('lesion_total')),lambda:_wmh(out,add)),
        ("FAST",fast,lambda:_fast(a,resources,fast,add)),
        ("FreeSurfer",fs,lambda:_fs(fs,out,add)),
        ("T1/FLAIR 质控",part(field_number('alignment_linear'),field_number('alignment_secondary')),lambda:_quality(a,add,resources))]
    for name,entries,fn in jobs:
        if not entries:
            continue
        why = name+" 无有效输出"
        try:
            fn()
        except (OSError,ValueError,EOFError,IndexError,KeyError,subprocess.SubprocessError,
                nb.filebasedimages.ImageFileError) as exc:
            why=name+" 缺少输入或未通过一致性检查 "+type(exc).__name__
        for fid,_,_ in entries:
            result.setdefault(fid,(None,why))
    return result
