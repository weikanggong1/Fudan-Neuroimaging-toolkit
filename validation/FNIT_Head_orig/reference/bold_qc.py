#!/usr/bin/env python3
"""Additional read-only QC for one completed HEAD BOLD run.

python bold_qc.py --out /path/to/derivatives/sub-.../ses-01 --qc /path/to/QA
The QA folder receives JSON, per-frame TSV and two inspection plots only.
"""
import argparse
import gzip
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage as ndi


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grid(a, b):
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, rtol=0, atol=.002)


def data3(path, reference):
    n = nib.load(str(path))
    require(grid(n, reference) and len(n.shape) == 3, "Unexpected grid in "+path.name)
    a = n.get_fdata(dtype=np.float32, caching="unchanged")
    require(np.isfinite(a).all(), "Non-finite volume "+path.name)
    return a


def percentile(a):
    v = np.asarray(a)
    v = v[np.isfinite(v)]
    return np.percentile(v, [5, 50, 95]).tolist() if len(v) else None


def corr(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def overlap(a, b, affine):
    require(a.any() and b.any(), "Empty overlap mask")
    common = int((a & b).sum())
    shift = np.subtract(ndi.center_of_mass(a), ndi.center_of_mass(b))
    return dict(n_a=int(a.sum()), n_b=int(b.sum()), n_common=common,
                dice=float(2*common/(a.sum()+b.sum())),
                fraction_of_a=float(common/a.sum()), fraction_of_b=float(common/b.sum()),
                center_delta_mm=float(np.linalg.norm(affine[:3,:3]@shift)))


def fsl_scaled(n):
    vox = np.array(n.header.get_zooms()[:3], dtype=float)
    a = np.diag(np.r_[vox, 1.])
    if np.linalg.det(n.affine[:3, :3]) > 0:
        a[0, 0] = -vox[0]
        a[0, 3] = (n.shape[0]-1) * vox[0]
    return a


def volumes(path, n):
    """Single forward pass over gzip, one volume at a time, with NIfTI scaling."""
    p = n.dataobj
    require(isinstance(n, nib.Nifti1Image) and p.order == "F", "Need regular NIfTI-1")
    dt = np.dtype(p.dtype)
    bytes_per = int(np.prod(n.shape[:3])) * dt.itemsize
    with gzip.open(path, "rb") as stream:
        stream.seek(p.offset)
        for i in range(n.shape[3]):
            raw = stream.read(bytes_per)
            require(len(raw) == bytes_per, "Truncated "+path.name)
            x = np.frombuffer(raw, dtype=dt).reshape(n.shape[:3], order="F").astype(np.float32)
            x *= float(p.slope)
            x += float(p.inter)
            require(np.isfinite(x).all(), "Nonfinite frame %d of %s"%(i,path.name))
            yield x
        require(not stream.read(1), "Unexpected tail in "+path.name)


def stats(path, ref, mask, fd, sample=None):
    n = nib.load(str(path))
    require(n.shape == ref.shape and grid(n,ref), "Grid mismatch "+path.name)
    nt = len(fd)
    require(n.shape[3] == nt and np.isclose(n.header.get_zooms()[3],ref.header.get_zooms()[3]),
            "Time axis mismatch "+path.name)
    mean = np.zeros(mask.shape,np.float64)
    ss = np.zeros_like(mean)
    global_signal = np.empty(nt)
    dvars = np.full(nt,np.nan)
    stack = np.empty((nt,len(sample)),np.float32) if sample is not None else None
    previous = None
    for i,x in enumerate(volumes(path,n)):
        delta = x-mean
        mean += delta/(i+1)
        ss += delta*(x-mean)
        y = x[mask]
        if stack is not None:
            stack[i] = y[sample]
        global_signal[i] = y.mean(dtype=np.float64)
        if previous is not None:
            dvars[i] = np.sqrt(np.mean((y-previous)**2,dtype=np.float64))
        previous = y
    std = np.sqrt(np.maximum(ss/nt,0))
    valid = mask & (std>0)
    require(valid.any(),"No variable signal: "+path.name)
    tsnr = np.divide(mean,std,out=np.zeros_like(mean),where=valid)
    med = float(np.median(mean[valid]))
    require(med > 0,"Nonpositive median mean: "+path.name)
    report = dict(n_signal_voxels=int(valid.sum()),n_mask_voxels=int(mask.sum()),
                  tSNR_p05_p50_p95=percentile(tsnr[valid]),
                  time_mean_p05_p50_p95=percentile(mean[valid]),
                  fraction_mask_below_half_median=float(np.mean(mean[mask]<med/2)),
                  dvars_p05_p50_p95=percentile(dvars[1:]),
                  dvars_pct_signal_p05_p50_p95=percentile(dvars[1:]*100/med),
                  global_signal_cv_pct=float(100*np.std(global_signal)/np.mean(global_signal))
                      if np.mean(global_signal)!=0 else None,
                  fd_dvars_pearson=corr(fd[1:],dvars[1:]),
                  dvars_zero_transitions=int((dvars[1:]==0).sum()))
    return report, mean, tsnr, dvars, global_signal, stack


def aroma_qc(run, baseline, denoised, q):
    scores = np.loadtxt(run/"aroma/feature_scores.txt",ndmin=2)
    mix = np.loadtxt(run/"ica/melodic_mix",ndmin=2)
    require(mix.shape==(baseline.shape[0],len(scores)) and scores.shape[1]==4
            and np.isfinite(scores).all() and np.isfinite(mix).all(),"ICA model dimensions")
    text = (run/"aroma/classified_motion_ICs.txt").read_text().strip()
    bad = np.array([int(v)-1 for v in text.split(",")] if text else [],int)
    require(len(set(bad))==len(bad) and ((bad>=0)&(bad<len(scores))).all(),"Invalid IC label")
    require(q["ica_components"]==len(scores) and q["aroma_motion_ics"]==(bad+1).tolist(),
            "ICA labels differ from qc.json")
    # finish_mni.view mirrors directories but preserves the referenced files.
    require(all((run/"aroma/melodic.ica"/name).samefile(run/"ica"/name)
                for name in ("melodic_mix", "melodic_IC.nii.gz", "melodic_FTmix")),
            "Different MELODIC decomposition")
    # Independent check of fsl_regfilt's nonaggressive fit on the unsmoothed copy.
    design = mix-mix.mean(axis=0)
    y = baseline.astype(np.float64)
    y -= y.mean(axis=0)
    actual = denoised.astype(np.float64)
    actual -= actual.mean(axis=0)
    from scipy.linalg import lstsq
    coeff,_,rank,_ = lstsq(design,y,lapack_driver='gelsy')
    predicted = y-np.einsum('ij,jk->ik',design[:,bad],coeff[bad])
    scale = np.linalg.norm(y)
    require(scale>0,"Empty ICA comparison sample")
    return dict(components=len(scores), motion_components=len(bad), design_rank=int(rank),
                same_melodic_directory=True, sample_voxels=baseline.shape[1],
                rms_changed_divided_by_input_rms=float(np.linalg.norm(actual-y)/scale),
                partial_regression_discrepancy_divided_by_input_rms=float(np.linalg.norm(actual-predicted)/scale))


def spatial_plot(plt, qc, rows):
    fig,axes = plt.subplots(len(rows),5,figsize=(13,2.6*len(rows)),facecolor="#0d1724")
    for j,(title,bg,boundary,mask,cmap) in enumerate(rows):
        zz = np.where(mask.any(axis=(0,1)))[0]
        cuts = np.rint(np.linspace(zz[0],zz[-1],7)[1:-1]).astype(int)
        lo, hi = np.percentile(bg[mask],[1,99])
        for ax,k in zip(axes[j],cuts):
            ax.set_facecolor("#0d1724")
            ax.imshow(bg[:,:,k].T,origin="lower",cmap=cmap,vmin=lo,vmax=hi,interpolation="nearest")
            edge=boundary[:,:,k].T
            if edge.any() and not edge.all():
                ax.contour(edge.astype(float),levels=[.5],colors=["#33e7b5"],linewidths=.5)
            ax.text(.01,.96,f"k={k}",ha="left",va="top",transform=ax.transAxes,
                    color="white",fontsize=9,bbox=dict(facecolor="black",alpha=.5,pad=1))
            ax.axis("off")
        axes[j,0].text(0.,1.05,title,transform=axes[j,0].transAxes,fontsize=11,color="white",weight="bold")
    fig.tight_layout(pad=1.2,h_pad=1.8,w_pad=.15)
    fig.savefig(qc/"bold_registration.png",dpi=145,facecolor=fig.get_facecolor())
    plt.close(fig)


def plots(plt,qc,tr,fd,series,carpet):
    fig,axes=plt.subplots(3,1,figsize=(12,7.5),sharex=True,gridspec_kw={"height_ratios":[1.,1.,1.7]})
    t=tr*np.arange(len(fd))
    axes[0].plot(t[1:],fd[1:],color="#113f67",lw=1.2)
    axes[0].set_ylabel("Power FD (mm)")
    for label,color in zip(("scaled","aroma","clean_native"),("#a1a9b3","#d66b2e","#076758")):
        dv,med=series[label]
        axes[1].plot(t[1:],dv[1:]*100/med,label=label,color=color,lw=1.1)
    axes[1].set_ylabel("DVARS (% signal)")
    axes[1].legend(loc="upper right",frameon=False,ncol=3)
    x=carpet.T
    x=x[x.std(axis=1)>0]
    x=(x-x.mean(axis=1,keepdims=True))/x.std(axis=1,keepdims=True)
    axes[2].imshow(x,aspect="auto",cmap="gray",vmin=-2,vmax=2,
                   extent=[-tr/2,t[-1]+tr/2,len(x),0],interpolation="nearest")
    axes[2].set_ylabel("Clean voxel sample")
    axes[2].set_xlabel("Time (s)")
    for ax in axes[:2]:
        ax.grid(axis="y",alpha=.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Resting BOLD   |   Motion and temporal quality",ha="left",x=.075,fontsize=15,weight="bold")
    fig.tight_layout()
    fig.savefig(qc/"bold_temporal.png",dpi=140)
    plt.close(fig)

def feat_scaling(run, fsldir, scratch):
    """FEAT 2201.9 featlib.tcl lines 5551-5570 and 5596-5606, norm_yn=0.

    Only the *estimate* of the common intensity multiplier uses the strict
    temporal minimum mask. HEAD's analysis mask retains the T1 constraint.
    All intermediate writes go to scratch, never to an existing run.
    """
    run, fsldir, scratch = (Path(x).resolve() for x in (run, fsldir, scratch))
    src = run/"realigned.nii.gz"
    image = nib.load(src)
    require(len(image.shape) == 4 and image.shape[-1] > 1, "Missing 4D realigned BOLD")
    env = dict(os.environ, FSLDIR=str(fsldir), FSLOUTPUTTYPE="NIFTI_GZ",
               LC_ALL="C", OMP_NUM_THREADS="1")
    def call(name, *argv):
        cmd = [str(fsldir/"bin"/name)] + [str(x) for x in argv]
        proc = subprocess.run(cmd, cwd=scratch, env=env, text=True, capture_output=True)
        if proc.returncode:
            raise RuntimeError(f"{name} failed: {(proc.stderr or proc.stdout)[-400:]}")
        return proc.stdout.strip()
    call("fslmaths", src, "-Tmean", "mean_func", "-odt", "float")
    call("bet2", "mean_func", "bet", "-f", "0.3", "-n", "-m")
    call("fslmaths", src, "-mas", "bet_mask", "masked", "-odt", "float")
    p02, p98 = map(float, call("fslstats", "masked", "-p", 2, "-p", 98).split())
    require(np.isfinite([p02, p98]).all() and p98 > p02, "Degenerate FEAT intensity range")
    threshold = p02 + .1 * (p98 - p02)
    call("fslmaths", "masked", "-thr", threshold, "-Tmin", "-bin", "strict", "-odt", "char")
    nvox = int(call("fslstats", "strict", "-V").split()[0])
    require(nvox > 0, "No voxels in the FEAT intensity reference mask")
    median = float(call("fslstats", src, "-k", "strict", "-p", 50))
    require(np.isfinite(median) and median > 0, "Invalid FEAT intensity reference median")
    return dict(method="FEAT_10000_over_strict_mask_median", n_volumes=image.shape[-1],
                threshold_percent=10, p02=p02, p98=p98, threshold=threshold,
                strict_mask_voxels=nvox, median=median, multiplier=10000./median)


def scaling_report(root):
    """Estimate the FEAT factor without modifying existing HEAD data."""
    func = root/"func"
    qc = read_json(func/"qc.json")
    require(re.fullmatch(r"run\.[A-Za-z0-9]+", qc["work_dir"]), "Unexpected run directory")
    run = func/qc["work_dir"]
    require((run/"qc.json").samefile(func/"qc.json"), "Mismatched BOLD run")
    binding = root/"logs/bold.binding.json"
    fsl = os.environ.get("FSLDIR") or (read_json(binding).get("FSL") if binding.is_file() else None)
    require(fsl, "Supply FSLDIR")
    with tempfile.TemporaryDirectory(prefix="head-feat-") as tmp:
        report = feat_scaling(run, fsl, tmp)
    require(report["n_volumes"] == qc["n_volumes"], "BOLD run length mismatch")
    report["existing_method"] = qc.get("intensity_scaling", {}).get("method", "legacy_fslmaths_ing")
    if report["existing_method"] == report["method"]:
        require(np.isclose(qc["intensity_scaling"]["multiplier"], report["multiplier"], rtol=1e-6),
                "Recomputed scaling differs from the saved run")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument("--qc",type=Path)
    action.add_argument("--check-scaling",action="store_true",help="Read the original realigned series and print the FEAT multiplier only")
    args=p.parse_args()
    if args.check_scaling:
        # finish_mni retains the motion-corrected native run in place.
        print(json.dumps(scaling_report(args.out.resolve()), allow_nan=False))
        return
    from finish_mni import view
    with view(args.out) as root:report_visit(args,root)

def report_visit(args,root):
    qc=args.qc.resolve()
    os.umask(0o077)
    f=root/"func"
    a=root/"anat"
    require(not any(d==qc or d in qc.parents for d in (f,a)), "Keep QC outside func and anat")
    q=read_json(f/"qc.json")
    if "nuisance" in q:
        from bold_regression import verify
        verify(f,q)
    require(re.fullmatch(r"run\.[A-Za-z0-9]+",q["work_dir"]), "Unexpected run directory")
    run=f/q["work_dir"]
    require(run.is_dir() and (f/"qc.json").samefile(run/"qc.json"),"Run and published QC do not match")
    for filename in ("motion.par","clean_native.nii.gz","clean_mni.nii.gz","func_mask.nii.gz","func2t1.mat"):
        require((f/filename).samefile(run/filename),"Mismatched work directory: "+filename)
    binding=root/"logs/bold.binding.json"
    fsldir=os.environ.get("FSLDIR") or (read_json(binding).get("FSL") if binding.is_file() else None)
    require(fsldir,"No FSL directory in binding.json or FSLDIR")
    native=nib.load(str(f/"clean_native.nii.gz"))
    mni=nib.load(str(f/"clean_mni.nii.gz"))
    t1=nib.load(str(a/"T1_brain.nii.gz"))
    nt=native.shape[3]
    tr=float(native.header.get_zooms()[3])
    require(nt==q["n_volumes"]==mni.shape[3] and nt>1 and np.isclose(tr,q["tr_s"])
            and np.isclose(mni.header.get_zooms()[3],tr),"Wrong frame count or TR")
    par=np.loadtxt(f/"motion.par",ndmin=2)
    conf=np.loadtxt(f/"confounds.tsv",skiprows=1,ndmin=2)
    require(par.shape==(nt,6) and conf.shape==(nt,8) and np.isfinite(par).all(),"Motion dimensions")
    fd=np.r_[0.,np.abs(np.diff(par,axis=0)*[50.,50.,50.,1.,1.,1.]).sum(axis=1)]
    require(np.allclose(conf[:,:6],par,atol=1e-7) and np.allclose(conf[:,6],fd,atol=1e-6)
            and np.isclose(q["motion_fd_mean_mm"],fd[1:].mean()),"FD or confounds mismatch")
    mask=data3(f/"func_mask.nii.gz",native)>0
    sb=data3(f/"sbref_unwarped.nii.gz",native)
    sbmask=data3(run/"sbref_brain_mask.nii.gz",native)>0
    native_t1=data3(run/"mask_from_t1.nii.gz",native)>0
    mat=np.loadtxt(f/"func2t1.mat")
    xform=np.linalg.inv(fsl_scaled(t1))@mat@fsl_scaled(native)
    def in_epi(name):
        src=data3(a/name,t1)
        return ndi.affine_transform(src,xform[:3,:3],offset=xform[:3,3],
                                    output_shape=mask.shape,order=0,prefilter=False)>0
    wm=in_epi("wmseg.nii.gz")
    tmask=in_epi("T1_mask.nii.gz")
    standard=Path(fsldir)/"data/standard/MNI152_T1_2mm_brain.nii.gz"
    atlas=data3(standard,mni)>0
    projected=data3(run/"mni_mask.nii.gz",mni)>0
    if (a/"T1_brain_to_MNI.nii.gz").is_file():
        mni_t1=data3(a/"T1_brain_to_MNI.nii.gz",mni)
    else:
        from nibabel.processing import resample_from_to
        brain=next((root/'mni/anat').glob('*_desc-T1w_T1w.nii.gz'))
        mni_t1=resample_from_to(nib.load(brain),(mni.shape[:3],mni.affine),order=1).get_fdata(dtype=np.float32)
    corrected=q.get("sdc")!="none"
    if not corrected:
        require(q.get("sdc_applied") is False and q.get("abs_shift_voxels_p95") is None,
                "Inconsistent uncorrected BOLD metadata")
    shift=data3(run/"func2t1_fieldmaprads2epi_shift.nii.gz",native) if corrected else None
    checkmask=projected&atlas
    registration=dict(sbref_bet_vs_t1=overlap(sbmask,native_t1,native.affine),
                      reconstructed_t1mask_vs_fsl=overlap(tmask,native_t1,native.affine),
                      transformed_mask_vs_mni=overlap(projected,atlas,mni.affine),
                      rotation_singular_values=np.linalg.svd(mat[:3,:3],compute_uv=False).tolist(),
                      shift_voxels_p05_p50_p95=percentile(shift[mask]) if corrected else None,
                      absolute_shift_voxels_p95=float(np.percentile(abs(shift[mask]),95)) if corrected else None,
                      mask_support_in_sbref=float(np.mean(sbmask[mask])))
    # The T1-derived mask and its projection are not independent registration tests.
    require(np.isclose(registration["transformed_mask_vs_mni"]["dice"],q["mni_mask_dice"])
            and np.isclose(registration["sbref_bet_vs_t1"]["dice"],q["mask_dice_sbref_t1"]),
            "Mask Dice does not reproduce pipeline QC")
    nvox=int(mask.sum())
    sample=np.sort(np.random.default_rng(2026).choice(nvox,size=min(2048,nvox),replace=False))
    quality={}
    records={}
    samples={}
    names=("scaled","aroma","clean_native","clean_mni")
    files=(run/"scaled.nii.gz",run/"aroma/denoised_func_data_nonaggr.nii.gz",
           f/"clean_native.nii.gz",f/"clean_mni.nii.gz")
    for name,path in zip(names,files):
        print("Measuring",name,flush=True)
        is_mni=name=="clean_mni"
        rep,avg,ts,dv,gs,rows=stats(path,mni if is_mni else native,
                                   checkmask if is_mni else mask,fd,None if is_mni else sample)
        quality[name]=rep
        records[name]=(dv,rep["time_mean_p05_p50_p95"][1],gs)
        samples[name]=rows
        if name=="clean_native":
            native_mean,native_tsnr=avg,ts
        elif is_mni:
            standard_mean=avg
    require(np.allclose(conf[1:,7],records["clean_native"][0][1:],rtol=5e-5,atol=1.e-4),
            "Clean DVARS differs from confounds.tsv")
    partial=aroma_qc(run,samples["scaled"],samples["aroma"],q)
    notes=["Inspect SDC direction and cortical boundaries visually." if corrected else
           "No susceptibility distortion correction. Check residual distortion and cortical alignment.",
           "The MNI support mask includes a T1 prior and does not independently validate BOLD alignment.",
           "FD and DVARS ignore the first frame. No time point is censored.",
           "DVARS percent uses the median of temporal means on each analysis mask.",
           "AROMA and final high-pass effects are reported separately. Magnitude changes alone do not prove signal preservation."]
    if partial["motion_components"] in (0,partial["components"]):
        notes.append("All or no ICA components labelled noise. Review the classification.")
    if partial["design_rank"]<partial["components"]:
        notes.append("The ICA design is rank deficient.")
    if partial["partial_regression_discrepancy_divided_by_input_rms"]>.01:
        notes.append("Nonaggressive regression differs by >1% RMS in a voxel sample. Inspect fsl_regfilt.")
    summary=dict(pipeline_qc=q,fd=dict(n_transitions=nt-1,p05_p50_p95_mm=percentile(fd[1:]),
                n_above_0p2_mm=int((fd[1:]>.2).sum()),n_above_0p5_mm=int((fd[1:]>.5).sum())),
                registration=registration,temporal=quality,aroma=partial,notes=notes)
    qc.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(qc/".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spatial_plot(plt,qc,[
        (("Unwarped BOLD reference" if corrected else "Native BOLD reference (no SDC)")+"   /   T1 white matter",sb,wm,native_t1,"gray"),
        ("Mean native BOLD   /   T1 white matter",native_mean,wm,native_t1,"gray"),
        ("Temporal SNR   /   BOLD reference mask",native_tsnr,sbmask,mask,"magma"),
        ("Mean MNI BOLD   /   template brain",standard_mean,atlas,checkmask,"gray"),
        ("Subject T1 in MNI   /   functional coverage",mni_t1,projected,atlas,"gray")])
    summary["nuisance"]=q.get("nuisance")
    plots(plt,qc,tr,fd,{k:(v[0],v[1]) for k,v in records.items()},samples["clean_native"])
    vals=[np.arange(nt),np.arange(nt)*tr,np.r_[np.nan,fd[1:]]]
    header=["volume_0based","time_seconds","fd_mm"]
    for name in names:
        dv,med,gs=records[name]
        vals.extend((dv,dv*(100/med),gs))
        header.extend([name+"_dvars",name+"_dvars_pct",name+"_global_signal"])
    np.savetxt(qc/"bold_framewise.tsv",np.column_stack(vals),delimiter="\t",
               fmt="%.9g",comments="",header="\t".join(header))
    (qc/"bold_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("BOLD QC complete",nt,"frames; FD mean",fd[1:].mean(),"clean median tSNR",
          quality["clean_native"]["tSNR_p05_p50_p95"][1],flush=True)


if __name__=="__main__":
    main()
