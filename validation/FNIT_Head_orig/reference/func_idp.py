"""Resting-state UKB-matched scalar IDPs and separate multivariate networks.

Method references: UKB Resource 2006, categories 111, 106, 198; Oxford
uk_biobank_pipeline_v_1.5 (41a97c95) and ukb_unconfound_v2 generate_initial_data.
The HEAD inputs use ICA-AROMA, high-pass filtering and joint WM/CSF/12-motion regression.
"""
from reference_config import field_number, field_text
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import linalg

TASK = ({field_number('task_source'),field_number('alignment_task'),field_number('motion_task'),field_number('temporal_task'),field_number('task_acquisition'),field_number('task_gain')} | set(range(field_number('task_rigid'),field_number('diffusion_rigid'))) |
        set(range(field_number('task_region_begin'),field_number('task_region_stop'),2)) | set(range(field_number('contrast_begin'),field_number('contrast_stop'))) | set(range(field_number('surface_task_begin'),field_number('surface_small_corr'))))
REST = (set(range(field_number('temporal_raw'),field_number('task_rigid'))) | set(range(field_number('rest_displacement'),field_number('chi_begin'))) |
        {field_number('alignment_rest'),field_number('motion_rest'),field_number('temporal_before'),field_number('temporal_after'),field_number('rest_acquisition'),field_number('rest_gain'),field_number('rest_source'),field_number('surface_source')} |
        set(range(field_number('volume_small_corr'),field_number('volume_stop'))) | set(range(field_number('surface_small_corr'),field_number('surface_stop'))))
GROUP = Path(os.environ['HEAD_GROUP_DIR']) if os.getenv('HEAD_GROUP_DIR') else None


def js(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(value, msg):
    if not value:
        raise ValueError(msg)


def triple(x):
    return [float(np.mean(x)),float(np.percentile(x,50)),float(np.percentile(x,90))]


def put(row, start, values, note):
    for i, value in enumerate(values):
        check(np.isfinite(value),"non-finite IDP")
        row[str(start+i)] = (float(value),note)


def motion(mats, ref, mask):
    # MCFLIRT::decompose_mats and MISCMATHS::rms_deviation. 80 mm sphere
    # centered at the geometric midpoint in FSL's scaled-mm coordinate system.
    require_shape = len(mats) > 1 and mats.shape[1:] == (4,4)
    check(require_shape and np.isfinite(mats).all(), "运动矩阵缺失或形状异常")
    zoom = np.asarray(ref.header.get_zooms()[:3],float)
    centre = (np.array(ref.shape[:3])-1)*zoom/2.
    inv = np.linalg.inv(mats)
    check(np.max(np.abs(np.einsum("nij,njk->nik",mats,inv)-np.eye(4)))<1e-8,
          "运动矩阵求逆残差异常")
    def rms(m):
        a = (m-np.eye(4))[:,:3,:3]
        t = a @ centre + m[:,:3,3]
        return np.sqrt((t*t).sum(axis=1) + (80**2/5.)*(a*a).sum(axis=(1,2)))
    absolute, relative = rms(inv), rms(mats[:-1]@inv[1:])
    # UKB_UNCONFOUND_v2/gen_HEADMOTIONST measures displacements in voxels,
    # not mm. Reference voxels are mapped to positions in consecutive frames.
    v = np.diag(np.r_[zoom,1.])
    if np.linalg.det(ref.affine[:3,:3])>0:
        v[0,0] = -zoom[0]
        v[0,3] = centre[0]*2
    delta = np.diff(np.linalg.inv(v)@inv@v,axis=0)[:,:3,:]
    pts = np.argwhere(mask==1)
    check(len(pts)>0, "功能掩膜为空")
    # Block spatial calculations to limit memory even for high resolution data.
    sums = np.zeros((2,len(delta)))
    space = np.empty((2,len(pts)))
    for i in range(0,len(pts),2048):
        xyz = np.c_[pts[i:i+2048],np.ones(len(pts[i:i+2048]))]
        offset = (delta.reshape(-1,4)@xyz.T).reshape(len(delta),3,-1)
        # Cross-check the blocked product independently of the selected BLAS kernel.
        direct = np.einsum('tab,vb->tav',delta,xyz,optimize=False)
        if not np.allclose(offset,direct,atol=1e-11,rtol=1e-12):
            offset=direct
        del direct
        for j,z in enumerate((np.hypot(offset[:,0],offset[:,1]),np.abs(offset[:,2]))):
            sums[j] += z.sum(axis=1)
            space[j,i:i+len(xyz)] = z.mean(axis=0)
    spatial = triple(sums[0]/len(pts)) + triple(sums[1]/len(pts))
    spatial += triple(space[0])[1:] + triple(space[1])[1:]
    return triple(absolute)+triple(relative), spatial


def dse(n):
    """Afyouni/Nichols DSEvars, then Oxford DVARS_SD and script_DVARS_process."""
    nt = n.shape[-1]
    y = np.asarray(n.dataobj).reshape(-1,nt)
    s = np.zeros(nt-1)
    d = np.zeros(nt-1)
    energy = 0.
    for start in range(0,len(y),8192):
        x = y[start:start+8192].astype(np.float64)
        x = x[np.isfinite(x).all(axis=1) & (x.sum(axis=1)!=0)]
        if not len(x):
            continue
        x -= x.mean(axis=1,keepdims=True)
        energy += np.sum(x*x)
        s += np.sum((x[:,1:]+x[:,:-1])**2,axis=0)
        d += np.sum((x[:,1:]-x[:,:-1])**2,axis=0)
    check(energy>0, "无可用的时间方差信号")
    # Oxford's dlmwrite defaults to five significant digits for S and D.
    denom = 4.*energy/nt
    s,d = (np.array([float(f"{u:.5g}") for u in a/denom]) for a in (s,d))
    return triple(s)+triple(d)+triple(abs(s-d))


def fsl_call(fsl, tool, *args, cwd):
    env = dict(os.environ,FSLDIR=str(fsl),FSLOUTPUTTYPE="NIFTI_GZ",
               PATH=str(fsl/"bin")+":"+os.environ.get("PATH",""),LC_ALL="C")
    cmd = [str(fsl/"bin"/tool)] + [str(x) for x in args]
    p = subprocess.run(cmd,env=env,cwd=cwd,text=True,capture_output=True)
    if p.returncode:
        raise RuntimeError(f"{tool} exit {p.returncode}: {p.stderr.strip()[:180]}")
    return p.stdout.strip()


def score_runs(out, run, fsl, temp, q):
    row = {}
    def f(tool,*args):
        return fsl_call(fsl,tool,*args,cwd=temp)
    native = out/"func/clean_native.nii.gz"
    sigma = 50./float(q["tr_s"])
    correction = "运动校正后，未作畸变校正" if q.get("sdc") == "none" else "运动和畸变校正后"
    # AROMA precedes the high-pass filter. Recreate the matching pre-clean
    # branch from the unsmoothed, motion-corrected, normalized time series.
    for cleaned in (True,False):
        im = native if cleaned else temp/"preclean.nii.gz"
        note = ("HEAD，ICA-AROMA 非激进回归、高通、WM 与 CSF 及 12 项运动参数联合回归" if cleaned else
                f"HEAD，{correction}、AROMA 前，按 σ=50 s 重建高通序列")
        try:
            if not cleaned:
                f("fslmaths",run/"scaled.nii.gz","-Tmean","mu","-odt","float")
                f("fslmaths",run/"scaled.nii.gz","-bptf",f"{sigma:.9f}","-1","-add","mu",
                  "-mas",out/"func/func_mask.nii.gz",im,"-odt","float")
            n = nib.load(str(im))
            check(n.shape[-1]==int(q["n_volumes"]),"时序长度与 QC 不一致")
            idx = field_number('temporal_clean') if cleaned else field_number('temporal_raw')
            put(row,idx,dse(n),note+"，S、D 按平均 A 归一，SD=|S−D|")
            f("fslmaths",im,"-Tstd","std")
            f("fslmaths",im,"-Tmean","-div","std","tsnr")
            t = float(f("fslstats","tsnr","-l",".1","-p","50").split()[0])
            check(t>0,"tSNR 非正")
            put(row,field_number('temporal_after') if cleaned else field_number('temporal_before'),[1./t],note+"，tSNR>0.1 的中位数取倒数")
        except Exception as exc:
            ix = field_number('temporal_clean') if cleaned else field_number('temporal_raw')
            for k in [*range(ix,ix+9),field_number('temporal_after') if cleaned else field_number('temporal_before')]:
                row.setdefault(str(k),(None,"功能时序计算失败 "+str(exc)[:180]))
    try:
        z = f("flirt","-ref",out/"anat/T1_brain.nii.gz","-in",run/"func2t1.nii.gz",
              "-schedule",fsl/"etc/flirtsch/measurecost1.sch","-refweight",out/"anat/T1_mask.nii.gz")
        reference = {"bold_motion_corrected_mean":"BOLD 第 11 至 30 卷运动校正均值",
                     "acquired_sbref":"实采 SBRef"}.get(q.get("reference_source"),"BOLD 参考像")
        geometry = "未去畸变" if q.get("sdc") == "none" else "去畸变后"
        put(row,field_number('alignment_rest'),[float(z.split()[0])],f"UKB FLIRT measurecost1，{reference} {geometry}对齐 T1，在 T1 脑掩膜内评估")
    except Exception as exc:
        row[field_text('alignment_rest')] = (None,"缺少已对齐参考像或 FLIRT 代价计算失败 "+str(exc)[:160])
    return row

def select_components(dim, good_path):
    # Oxford bb_netmats.m uses MATLAB indexing, exclude known nuisance components.
    bad = ({4,23,24,25} if dim==25 else
           {1,44,47,51,54,55,56,59,61,62,*range(65,93),*range(94,101)})
    keep = np.array(sorted(set(range(1,dim+1))-bad))
    if good_path.is_file():
        s = good_path.read_text().replace(","," ").replace("["," ").replace("]"," ")
        vals = np.array([float(v) for v in s.split() if v.strip()])
        check(np.isfinite(vals).all() and np.array_equal(vals,vals.astype(int)),"GoodComponents 不是整数")
        vals = vals.astype(int)
        if len(vals)==dim and np.isin(vals,[0,1]).all():
            vals = np.flatnonzero(vals)+1
        check(np.array_equal(np.sort(vals),keep) or np.array_equal(np.sort(vals)+1,keep),
              "GoodComponents 与 v1.5 的成分列表不符，请核对模板版本")
    return keep


def networks(ts, good, rho):
    # nets_load(...,varnorm=0), nets_tsclean(...,1), nets_netmats('corr','ridgep').
    x = np.asarray(ts,dtype=float)
    check(np.isfinite(x).all() and x.shape[0]>x.shape[1],"时间点过少或含非有限值")
    x = x-x.mean(axis=0)
    noise = np.delete(x,good-1,axis=1)
    x = x[:,good-1]
    if noise.shape[1]:
        # Pivoted QR and an independent contraction avoid unsafe inverse and
        # least-squares kernels in the local NumPy 1.23.5 build.
        beta=linalg.lstsq(noise,x,lapack_driver="gelsy")[0]
        x-=np.einsum("ij,jk->ik",noise,beta)
        error=np.max(abs(np.einsum("ki,kj->ij",noise,x)))
        check(error<1e-8*max(1.,np.linalg.norm(noise)*np.linalg.norm(x)),
              "噪声回归正交性检查失败")
    amp = x.std(axis=0,ddof=1)
    check((amp>0).all(),"恒定节点时序")
    x-=x.mean(axis=0)
    cov = np.einsum("ki,kj->ij",x,x)/(len(x)-1)
    norm = np.sqrt(np.mean(np.diag(cov)**2))
    eye=np.eye(len(amp))
    gram=cov/norm+rho*eye
    precision=linalg.cho_solve(linalg.cho_factor(gram),eye)
    residual=np.max(abs(np.einsum("ij,jk->ik",gram,precision)-eye))
    check(residual<1e-8 and (np.diag(precision)>0).all(),"偏相关矩阵残差或对角线异常")
    full = cov/np.outer(amp,amp)
    partial = -precision/np.sqrt(np.outer(np.diag(precision),np.diag(precision)))
    # Upper triangle traversed down each column, as in MATLAB linear indexing.
    j,i = np.tril_indices(len(amp),-1)
    return x,amp,full[i,j],partial[i,j],good[i],good[j]


def fold_cifti(img, temp, tag):
    # FSL pydr folds brainordinates into a padded 3D lattice for fsl_glm.
    v = img.get_fdata(dtype=np.float32,caching="unchanged").T
    check(np.isfinite(v).all(),"CIFTI 含 NaN/Inf")
    n,d = v.shape
    m = (n+99)//100
    pad = np.zeros((100*m,d),np.float32)
    pad[:n] = v
    p = temp/(tag+".nii")
    nib.save(nib.Nifti1Image(pad.reshape(10,10,m,d),np.eye(4)),str(p))
    if tag=="design":
        mask=(np.arange(100*m)<n).astype(np.int16).reshape(10,10,m)
        nib.save(nib.Nifti1Image(mask,np.eye(4)),str(temp/"mask.nii"))
    return p


def bulk(out, fsl, dest, temp, dim, surf, img_path, tpl, good_file, nt, tr):
    ref, group = [nib.load(str(z)) for z in (img_path,tpl)]
    run_qc = js(out/"func/qc.json")
    scaling = run_qc.get("intensity_scaling", {"method":"legacy_fslmaths_ing"})
    if surf:
        check(ref.shape==(nt,91282) and group.shape==(dim,91282),"CIFTI 尺寸不符")
        check(ref.header.get_axis(1)==group.header.get_axis(1),"CIFTI BrainModelAxis 不同")
        check(np.isclose(ref.header.get_axis(0).step,tr),"CIFTI TR 不符")
        if not (temp/"series.nii").exists():
            fold_cifti(ref,temp,"series")
        src = temp/"series.nii"
        design = fold_cifti(group,temp,"design")
        mask = temp/"mask.nii"
        good = np.arange(1,dim+1)
        ids = (field_number('surface_small_corr'),field_number('surface_small_partial'),field_number('surface_small_amp')) if dim==25 else (field_number('surface_large_corr'),field_number('surface_large_partial'),field_number('surface_large_amp'))
        constants = (8.9849,9.1613) if dim==25 else (10.1170,10.4806)
        rho = .1
        prefix = "surface_d"+str(dim)
        reg = js(out/"surface/qc.json")
        note = "HEAD，AROMA，表面 "+str(reg.get("method","fsLR"))+"，未使用 UKB MSMAll/DeDrift"
    else:
        mask = fsl/"data/standard/MNI152_T1_2mm_brain_mask.nii.gz"
        std = nib.load(str(mask))
        for image,count in ((ref,nt),(group,dim)):
            check(image.shape==std.shape+(count,) and np.allclose(image.affine,std.affine,atol=.001),
                  "体积数据或 ICA 模板的 MNI 网格不符")
        check(np.isclose(ref.header.get_zooms()[3],tr),"MNI TR 不符")
        src,design = img_path,tpl
        good = select_components(dim,good_file)
        ids = (field_number('volume_small_corr'),field_number('volume_small_partial'),field_number('volume_small_amp')) if dim==25 else (field_number('volume_large_corr'),field_number('volume_large_partial'),field_number('volume_large_amp'))
        constants = (10.6484,10.6707) if dim==25 else (19.7177,18.8310)
        rho = .5
        prefix = "volume_d"+str(dim)
        note = "HEAD，AROMA，UKB 组 ICA 空间回归并回归坏成分"
    design_out = temp/(prefix+".txt")
    fsl_call(fsl,"fsl_glm","-i",src,"-d",design,"-o",design_out,"--demean","-m",mask,cwd=temp)
    ts = np.loadtxt(design_out,ndmin=2)
    check(ts.shape==(nt,dim),"fsl_glm 输出维度错误")
    x,amp,r,p,i,j = networks(ts,good,rho)
    check(np.max(abs(r))<1 and np.max(abs(p))<1,"网络矩阵退化")
    dest.mkdir(parents=True,exist_ok=True)
    summary = {}
    files = []
    for fid,values,mult in zip(ids,(r,p,amp),(*constants,None)):
        target = dest/f"{fid}_{prefix}.tsv"
        if mult is None:
            np.savetxt(target,np.c_[good,values],delimiter="\t",header="component_1based\tamplitude",
                       comments="",fmt=["%d","%.10g"])
            desc = f"{len(values)} 个节点的样本标准差，输入强度缩放 {scaling['method']}"
        else:
            # z_fixed is supplied only as a reference convention. Its UKB
            # autocorrelation multiplier is NOT a calibrated HEAD statistic.
            z = np.arctanh(values)
            np.savetxt(target,np.c_[i,j,values,z,z*mult],delimiter="\t",comments="",
                       header="component_i_1based\tcomponent_j_1based\tr\tfisher_z\tukb_fixed_scale_reference_only",
                       fmt=["%d","%d","%.10g","%.10g","%.10g"])
            desc = f"{len(values)} 条边；UKB 固定倍率仅供格式参考，非 HEAD 校准 Z 值"
        summary[str(fid)] = (None,f"{note}。多值文件 {target.relative_to(out)}，{desc}")
        files.append(target.name)
    tsout = dest/(prefix+"_timeseries.tsv")
    np.savetxt(tsout,x,delimiter="\t",comments="",fmt="%.10g",header="\t".join("IC%d"%g for g in good))
    info = dict(input=str(img_path.relative_to(out)),template=str(tpl),network_ids=list(ids),
                nuisance=run_qc["nuisance"],input_sha256=reg.get("cifti_sha256") if surf else run_qc["nuisance"]["mni_sha256"],
                components_1based=good.tolist(),tr_s=tr,n_volumes=nt,amplitude_ddof=1,
                ridge_lambda=rho,ukb_reference_only_r_to_z_multipliers=list(constants),
                calibration="UKB fixed multipliers are for 490 time points, TR 0.735 s. Use r and unscaled Fisher z for HEAD.",
                files=files+[tsout.name],method=note,bold_run=run_qc["work_dir"],intensity_scaling=scaling)
    (dest/(prefix+"_metadata.json")).write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    return summary


def cached(cache_file, dependencies, calculation, required=()):
    def capture(p):
        try:
            st = p.stat()
            return [str(p.resolve()),st.st_size,st.st_mtime_ns]
        except FileNotFoundError:
            return [str(p.resolve()),None,None]
    sig = [capture(p) for p in dependencies]+[hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    if cache_file.exists() and all(p.is_file() and p.stat().st_size>0 for p in required):
        data = js(cache_file)
        if data.get("signature")==sig:
            return {k:tuple(v) for k,v in data["rows"].items()}
    rows = calculation()
    if required or all(v[0] is not None for v in rows.values()):
        tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"signature":sig,"rows":rows},ensure_ascii=False,allow_nan=False),
                       encoding="utf-8")
        tmp.replace(cache_file)
    return rows

def extract(out, resources, fields):
    out, resources = Path(out).resolve(),Path(resources).resolve()
    wanted = set(map(str,fields)) & {str(k) for k in TASK|REST}
    rows={str(k):(None,"本访视仅有静息态 BOLD，缺任务态采集和刺激设计") for k in TASK}
    def result():
        return {k:rows.get(k,(None,"缺少已完成的静息态 BOLD 输出")) for k in wanted}
    if not wanted.intersection(map(str,REST)):
        return result()
    f = out/"func"
    log = out/"logs/bold.binding.json"
    if not log.is_file():
        log = out/"logs/binding.json"
    try:
        binding = js(log) if log.is_file() else {}
        check(isinstance(binding,dict),"绑定内容不是 JSON 对象")
    except (ValueError,OSError) as exc:
        for k in REST:
            rows[str(k)]=(None,"静息态绑定未就绪 "+str(exc)[:120])
        return result()
    fsl = Path(os.environ.get("FSLDIR") or binding.get("FSL") or resources/"fsl").resolve()
    if field_text('rest_acquisition') in wanted and binding.get("session"):
        matches = list((Path(binding["session"])/"func").glob("*_task-rest_bold.json"))
        if len(matches)==1:
            meta = js(matches[0])
            if 0<float(meta.get("EchoTime",0))<1:
                put(rows,field_number('rest_acquisition'),[1000.*meta["EchoTime"]],"BIDS EchoTime 转为毫秒")
    rows[field_text('rest_gain')]=(None,"缺 UKB 原采集强度缩放记录，不能用预处理归一化倍率代替")
    # bold.sh publishes qc.json last. Never scan run.* or select by modification time.
    def ready(p):
        return p.is_file() and p.stat().st_size>0
    try:
        for name in ("qc.json","clean_native.nii.gz","clean_mni.nii.gz","func_mask.nii.gz",
                     "sbref_unwarped.nii.gz","func2t1.mat","motion.par","confounds.tsv"):
            check(ready(f/name),"缺正式体积输出 "+name)
        q = js(f/"qc.json")
        from bold_regression import verify, verify_surface
        verify(f,q)
        check(re.fullmatch(r"run\.[A-Za-z0-9]+",q["work_dir"]),"无效 BOLD 工作目录")
        run = f/q["work_dir"]
        check(run.is_dir() and run.resolve().parent==f.resolve(),"运行目录不在正式 func 路径下")
        check(js(run/"qc.json")==q,"工作目录与发布 QC 不一致")
        nt, tr = int(q["n_volumes"]),float(q["tr_s"])
        check(nt>1 and np.isfinite(tr) and tr>0,"无效的 BOLD 卷数或 TR")
        for name in ("clean_native.nii.gz","clean_mni.nii.gz"):
            n=nib.load(str(f/name))
            check(len(n.shape)==4 and n.shape[3]==nt and np.isclose(n.header.get_zooms()[3],tr),
                  name+" 与体积 QC 的卷数或 TR 不符")
    except Exception as exc:
        for k in REST:
            rows.setdefault(str(k),(None,"静息态体积未完成或未通过核验 "+str(exc)[:160]))
        return result()
    rows[field_text('rest_source')]=(None,"体积序列为多值影像，见 func/clean_native.nii.gz 和 func/clean_mni.nii.gz")
    cifti = out/"surface/rest.91k.dtseries.nii"
    surface_ready=False
    try:
        # surface.py builds under .surface-* and only renames after QC.
        sq=out/"surface/qc.json"
        check(not (out/"surface").is_symlink() and ready(sq) and ready(cifti),"等待正式 surface/qc.json 和 91k CIFTI")
        surfq=js(sq)
        verify_surface(out/"surface",surfq,q)
        # Legacy surfaces can only be paired with legacy volumes. With the
        # FEAT intensity reference even identical frame counts are insufficient.
        if "bold_run" in surfq or "intensity_scaling" in q:
            check(surfq.get("bold_run")==q["work_dir"] and
                  surfq.get("intensity_scaling")==q.get("intensity_scaling",{"method":"legacy_fslmaths_ing"}),
                  "表面结果与当前 BOLD 运行或强度缩放不匹配，需重新执行表面投影")
        check(int(surfq["frames"])==nt and np.isclose(float(surfq["TR_s"]),tr)
              and int(surfq["grayordinates"]["total"])==91282,"表面与体积 QC 不一致")
        ci=nib.load(str(cifti))
        check(ci.shape==(nt,91282) and np.isclose(ci.header.get_axis(0).step,tr),"表面 CIFTI 卷数、灰坐标或 TR 不符")
        surface_ready=True
        rows[field_text('surface_source')]=(None,"表面多值时序见 surface/rest.91k.dtseries.nii，非 UKB 完整打包")
    except Exception as exc:
        for k in (field_number('surface_source'),*range(field_number('surface_small_corr'),field_number('surface_stop'))):
            rows[str(k)]=(None,"静息态表面未完成或未通过核验 "+str(exc)[:160])
    dest = out/"idp/func_bulk"
    cache = out/"idp/tmp/func_cache"
    cache.mkdir(parents=True,exist_ok=True)
    base = [f/"qc.json",f/"nuisance.tsv",f/"nuisance.json",log]
    mats = [run/"motion.mat"/f"MAT_{i:04d}" for i in range(nt)]
    def score_motion():
        ref = nib.load(str(f/"sbref_unwarped.nii.gz"))
        mask = nib.load(str(f/"func_mask.nii.gz"))
        check(ref.shape==mask.shape and np.allclose(ref.affine,mask.affine),"运动参考和掩膜不匹配")
        absrel, spatial = motion(np.stack([np.loadtxt(p) for p in mats]),ref,np.asarray(mask.dataobj))
        ans = {}
        put(ans,field_number('rest_rigid'),absrel,"按 MCFLIRT 半径 80 mm 球内均方根位移，基于逐卷刚体矩阵重建，单位 mm")
        put(ans,field_number('rest_displacement'),spatial,"牛津 HEADMOTIONST 脚本定义，逐体素相邻帧位移，单位为体素")
        put(ans,field_number('motion_rest'),[absrel[3]],"MCFLIRT 相邻帧平均 RMS，单位 mm，对应 v1.5 的 rel_mean.rms")
        return ans
    try:
        rows.update(cached(cache/"motion.json",base+mats+[f/"sbref_unwarped.nii.gz",f/"func_mask.nii.gz"],score_motion))
    except Exception as e:
        for key in [*range(field_number('rest_rigid'),field_number('task_rigid')),*range(field_number('rest_displacement'),field_number('chi_begin')),field_number('motion_rest')]:
            rows[str(key)]=(None,"逐卷配准矩阵或掩膜不可用 "+str(e)[:160])
    with tempfile.TemporaryDirectory(dir=cache,prefix="calc-") as work:
        temp=Path(work)
        deps=base+[f/"clean_native.nii.gz",run/"scaled.nii.gz",f/"func_mask.nii.gz",run/"func2t1.nii.gz",
                   out/"anat/T1_brain.nii.gz",out/"anat/T1_mask.nii.gz",fsl/"bin/fslmaths",fsl/"bin/flirt"]
        rows.update(cached(cache/"timeseries.json",deps,lambda:score_runs(out,run,fsl,temp,q)))
        for surf,dim,ids in [(False,25,[field_number('volume_small_corr'),field_number('volume_small_partial'),field_number('volume_small_amp')]),(False,100,[field_number('volume_large_corr'),field_number('volume_large_partial'),field_number('volume_large_amp')]),
                             (True,25,[field_number('surface_small_corr'),field_number('surface_small_partial'),field_number('surface_small_amp')]),(True,50,[field_number('surface_large_corr'),field_number('surface_large_partial'),field_number('surface_large_amp')])]:
            if (surf and not surface_ready) or not set(map(str,ids)) & wanted:
                continue
            prefix=("surface" if surf else "volume")+f"_d{dim}"
            img=cifti if surf else f/"clean_mni.nii.gz"
            if surf:
                subpath=Path("groupICA_surf_d"+str(dim))/"melodic_IC.dscalar.nii"
                candidates=[resources/t/subpath for t in ("idp/func","bb_data","bb_pipeline_v_2.5/bb_data","templates","")]
                tpl=next((z for z in candidates if z.exists()),candidates[0])
            else:
                tpl=resources/"templates/group"/f"melodic_IC_{dim}.nii.gz"
                if not tpl.is_file() and GROUP is not None:
                    tpl=GROUP/f"rfMRI_ICA_d{dim}.nii.gz"
            good=tpl.parent/f"rfMRI_GoodComponents_d{dim}_v1.txt"
            filedeps=base+[img,tpl,good,fsl/"bin/fsl_glm",out/"surface/qc.json" if surf else fsl/"data/standard/MNI152_T1_2mm_brain_mask.nii.gz"]
            outputs=[dest/f"{k}_{prefix}.tsv" for k in ids]+[dest/f"{prefix}_timeseries.tsv",dest/f"{prefix}_metadata.json"]
            try:
                check(img.is_file(),"缺已处理时序 "+img.name)
                check(tpl.is_file(),"缺少模板 "+str(tpl.relative_to(resources) if resources in tpl.parents else tpl.name))
                compute=lambda: bulk(out,fsl,dest,temp,dim,surf,img,tpl,good,nt,tr)
                rows.update(cached(cache/f"{prefix}.json",filedeps,compute,outputs))
            except Exception as exc:
                for k in ids:
                    rows[str(k)]=(None,"多值网络未生成 "+str(exc)[:220])
    return result()
