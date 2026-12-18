"""Individualized WRN connectivity, T1w/FLAIR architecture and topography for HEAD."""
from pathlib import Path
from types import SimpleNamespace
import json
import math
import time
import nibabel as nb
import numpy as np
import torch
import torch.nn.functional as F
from fnit.msm.features import _regression, _save_metric
from fnit.msm._native_repair import repair_native_sphere
from fnit.msm._ordered_sparse import adaptive_values
from fnit.recon_all.mesh_metrics_gpu import _areas
from bip_msmall_runtime import msm, sha, write
from func import D, check, reads, grid
from func_surface import geometry, gifti, radial_map, transfer, transform, smooth_surface
from func_idps import networks


def unique(directory, pattern):
    items = list(directory.glob(pattern))
    check(len(items)==1, f"Expected one {pattern} in {directory}")
    return items[0]


def verify(hcp, output):
    catalog = json.loads((Path(msm.__file__).parent.parent/"_release_asset_catalog.json").read_text())
    files = {}
    for record in catalog["assets"]:
        rel = record.get("relative","")
        if record.get("group")!="hcp" or not any(term in rel for term in
                  ("MSMAll", "MSMConfig/", "standard_mesh_atlases")):
            continue
        f = hcp/rel
        check(f.stat().st_size == record["size"] and sha(f)==record["sha256"],
              f"HCP asset differs from FNIT {catalog['release']}: {f}")
        files[rel] = dict(bytes=record["size"], sha256=record["sha256"])
    check(files, "Missing HCP release manifest")
    write(output/"hcp_verified.json",dict(release=catalog["release"],files=files))


def scalar(f):
    return torch.as_tensor(nb.load(f).darrays[0].data.astype(np.float32),device=D)


def metric(f,x):
    a = x.float().cpu().numpy()
    if a.ndim == 1:
        a = a[:,None]
    check(np.isfinite(a).all(),f"Nonfinite feature {f}")
    _save_metric(f,a,[f"map_{j+1}" for j in range(a.shape[1])])
    return f


def repair(output,h,xyz,faces,base):
    fixed, report = repair_native_sphere(xyz,faces.cpu().numpy(),base.cpu().numpy())
    write(output/f"{h}.repair.json",report)
    check(report["success"], f"Unrepaired folds in {output}/{h}")
    path = output/f"{h}.sphere.checked.surf.gii"
    gifti(path,fixed,h,faces=faces)
    return fixed,path


def load_hemi(h, anat, func, templates, out, use_a):
    src = func / "surface/native"
    native = SimpleNamespace(h=h)
    native.mid, native.faces = geometry(src/f"{h}.mid.surf.gii")
    native.valid = scalar(src/f"{h}.valid.shape.gii")>.5
    native.bold = torch.as_tensor(np.stack([a.data for a in nb.load(src/f"{h}.rest.func.gii").darrays],1),
                                   device=D,dtype=torch.float32)
    native.rot_path = out/f"MSMSulc/prep/{h}.sphere_rot.surf.gii"
    native.rot,faces = geometry(native.rot_path)
    check(torch.equal(faces,native.faces) and len(native.valid)==len(native.bold)==len(native.rot),
          f"{h}: native data and surfaces differ")
    native.lr_path = templates/f"standard_mesh_atlases/{h}.sphere.32k_fs_LR.surf.gii"
    native.lr,native.tri = geometry(native.lr_path)
    native.roi = scalar(templates/f"standard_mesh_atlases/{h}.atlasroi.32k_fs_LR.shape.gii")>.5
    check(len(native.lr)==32492, "Need fsLR32k")
    n = len(native.mid)
    native.cortex = torch.zeros(n,dtype=torch.bool,device=D)
    labels = nb.freesurfer.read_label(str(anat/f"recon/label/{h.lower()}h.cortex.label"))
    native.cortex[torch.as_tensor(labels.astype(np.int64),device=D)] = True
    if use_a:
        native.arch = architecture(native,anat,out)
        native.atlas_arch = scalar(unique(templates/"MSMAll",f"*Myelin*32k*{h}.func.gii"))
    return native


def architecture(n,anat,out):
    # Sample the actual cortical ribbon at nine fractional depths.
    recon = anat/"recon"
    orig = nb.load(recon/"mri/orig.mgz")
    t1 = nb.load(anat/"T1.nii.gz")
    contrast = "FLAIR" if (anat/"FLAIR.nii.gz").exists() else "T2w"
    source = anat/("FLAIR.nii.gz" if contrast=="FLAIR" else "T2w.nii.gz")
    t2 = nb.load(source)
    check(grid(t1,t2),"FLAIR or T2w must be aligned to this T1w")
    world = orig.affine @ np.linalg.inv(orig.header.get_vox2ras_tkr())
    white, f1 = geometry(recon/f"surf/{n.h.lower()}h.white")
    pial, f2 = geometry(recon/f"surf/{n.h.lower()}h.pial")
    check(torch.equal(f1,n.faces) and torch.equal(f2,n.faces), "Mixed anatomy topologies")
    check((transform((white+pial)*.5,world)-n.mid).abs().max()<1.e-3,
          "T1 recon and functional native surface come from different runs")
    depths = torch.linspace(.1,.9,9,device=D,dtype=torch.float64)
    positions = white[:,None] + (pial-white)[:,None]*depths[None,:,None]
    samples = transform(positions, np.linalg.inv(t1.affine)@world)
    coords = 2*samples/(samples.new_tensor(t1.shape)-1)-1
    coords = coords[..., [2,1,0]].float()[None,None]
    def sample(img):
        return F.grid_sample(reads(img)[None,None],coords,mode="bilinear",
                             align_corners=True,padding_mode="zeros")[0,0,0]
    first,second = sample(anat/"T1.nii.gz"),sample(source)
    valid = (first>0) & (second>0) & n.cortex[:,None]
    weight = torch.exp(-.5*((depths-.5)/.22).square()).float()*valid
    ratio = first/second.clamp_min(1.e-6)
    good = valid.sum(1)>=5
    coverage = float(good.sum()/n.cortex.sum())
    check(coverage>.90, f"T1w/{contrast} ribbon coverage too low: {coverage}")
    raw = (weight*ratio).sum(1)/weight.sum(1).clamp_min(1.e-6)
    p = torch.quantile(raw[good], raw.new_tensor([.01,.5,.99]))
    check(torch.isfinite(p).all() and p[2]>p[0]>0, "No usable myelin contrast")
    raw = torch.where(good,raw.clamp(p[0],p[2]),p[1]) * n.cortex
    write(out/f"{n.h}.ratio.json",dict(coverage=coverage, quantiles=p.cpu().tolist(),
          contrast=contrast,source_sha256=sha(source),method=f"depth-weighted T1w/{contrast} ratio, 1/99 percentiles, cortical median for missing samples"))
    gifti(out/f"{n.h}.T1w_div_{contrast}.shape.gii",raw,n.h)
    return raw


def heat(signal,xyz,faces,valid,sigma):
    """Area-weighted mesh diffusion. Set cumulative local mean-square displacement to 2 sigma²."""
    rows,cols = faces.flatten(),faces.roll(-1,1).flatten()
    allowed = valid[rows] & valid[cols]
    rows,cols = rows[allowed],cols[allowed]
    area = _areas(xyz,faces)[1]
    distance2 = (xyz[rows]-xyz[cols]).square().sum(1)
    mass = area[cols] * torch.exp(-.5*distance2/distance2.median().clamp_min(.1))
    norm = torch.zeros_like(area).index_add_(0,rows,mass)
    prob = mass/norm[rows].clamp_min(1e-15)
    variance = (prob*distance2).sum()/valid.sum()
    steps = max(1, math.ceil(float(2*sigma*sigma / (.85*variance))))
    check(steps<=1500, "Mesh scale incompatible with smoothing sigma")
    dt = float(2*sigma*sigma/(variance*steps))
    op = torch.sparse_coo_tensor(torch.stack((rows,cols)),prob.float()*dt,(len(xyz),)*2,
                                 device=D).coalesce().to_sparse_csr()
    y = (signal.float()*valid)[:,None]
    for _ in range(steps):
        y = torch.sparse.mm(op,y)+(1.-dt)*y
    return y[:,0]


def warp(q, x, valid, backward=False):
    forward,reverse = (q.rev,q.fwd) if backward else (q.fwd,q.rev)
    old,new = (q.new_area,q.old_area) if backward else (q.old_area,q.new_area)
    design = torch.cat((valid[:,None].float(),x.float()*valid[:,None]),1)
    y = adaptive_values(*forward,*reverse,design,old,new)
    ok = y[:,0]>1e-8
    z = torch.where(ok[:,None],y[:,1:]/y[:,:1].clamp_min(1e-8),0.)
    return z.float(),ok


def mapping(n,sphere):
    q = SimpleNamespace()
    a,b,q.forward_nearest = radial_map(sphere,n.faces,n.lr)
    c,d,q.reverse_nearest = radial_map(n.lr,n.tri,sphere)
    q.fwd,q.rev = (a,b),(c,d)
    q.mid = transfer(n.mid,a,b)
    q.old_area = _areas(n.mid,n.faces)[1]
    q.new_area = _areas(q.mid,n.tri)[1]
    check(torch.isfinite(q.new_area).all(), "Bad midthickness area")
    return q


def project(series, native, registered, folder, final=False):
    folder.mkdir(exist_ok=True,parents=True)
    y = reads(series).T.contiguous()
    original = nb.load(series)
    axis = original.header.get_axis(1)
    tr = float(original.header.get_axis(0).step)
    check(len(axis)==91282 and tr>0, "Input must be a regular 91k series")
    report = {}
    for structure,sl,bm in axis.iter_structures():
        if structure not in ("CIFTI_STRUCTURE_CORTEX_LEFT","CIFTI_STRUCTURE_CORTEX_RIGHT"):
            continue
        h = "L" if structure.endswith("LEFT") else "R"
        n = native[h]
        n.idx = torch.as_tensor(bm.vertex.astype(np.int64),device=D)
        n.sl = sl
        n.q = q = mapping(n,registered[h])
        check(n.bold.shape[1]==y.shape[1] and n.roi[n.idx].all() and int(n.roi.sum())==len(n.idx),
              "Mismatch between atlas ROI and fMRI CIFTI axis or timepoints")
        projected,valid = warp(q,n.bold,n.valid)
        valid &= n.roi
        projected[~valid] = 0
        smoothed = smooth_surface(projected,q.mid,n.tri,valid)
        y[sl] = smoothed[n.idx]
        q.valid = valid
        report[h] = dict(cortex=len(n.idx), valid=int(valid.sum()),
                         forward_nearest=q.forward_nearest, reverse_nearest=q.reverse_nearest)
        if final:
            dest = folder/"fsLR32k"
            dest.mkdir(exist_ok=True)
            gifti(dest/f"{h}.mid.surf.gii",q.mid,h,faces=n.tri)
            gifti(dest/f"{h}.valid.shape.gii",valid,h)
            gifti(dest/f"{h}.rest.func.gii",projected,h,tr=tr)
            gifti(dest/f"{h}.rest.sm2.func.gii",smoothed,h,tr=tr)
    check(len(report)==2 and torch.isfinite(y).all(),"Incomplete bilateral projection")
    path = folder/"rest.91k.dtseries.nii"
    image = nb.Cifti2Image(y.T.cpu().numpy(),header=original.header,nifti_header=original.nifti_header)
    nb.save(image,path)
    write(folder/"projection.json",dict(hemispheres=report,frames=y.shape[1],tr=tr,
          subcortical_data="preserved from input",fwhm_mm=2.))
    return path,axis,y,tr


def maps(path,axis):
    check(nb.load(path).header.get_axis(1)==axis,f"Wrong atlas grid {path}")
    x = reads(path).T.contiguous()
    check(torch.isfinite(x).all(), f"Nonfinite atlas {path}")
    return x


def focal_smoothing(fisher, native, valid, axis):
    """Smooth cortex on subject surfaces and volume within each anatomical structure."""
    values = fisher.new_zeros(len(axis))
    values[valid] = fisher
    y = values.clone()
    for n in native.values():
        x = values.new_zeros(len(n.lr))
        x[n.idx] = values[n.sl]
        use = torch.zeros_like(n.roi)
        use[n.idx] = valid[n.sl]
        y[n.sl] = heat(x,n.q.mid,n.tri,use,14.)[n.idx].double()
    for name,sl,model in axis.iter_structures():
        if not model.volume_mask.any():
            continue
        ix = torch.arange(len(axis),device=D)[sl][valid[sl]]
        if not len(ix):
            continue
        vox = torch.as_tensor(model.voxel.astype(np.float64),device=D)[valid[sl]]
        xyz = transform(vox,axis.affine)
        for part in torch.arange(len(ix),device=D).split(256):
            w = torch.exp(-.5*(torch.cdist(xyz[part],xyz)/14).square())
            y[ix[part]] = (w@values[ix])/w.sum(1)
    return y[valid].float().double()


def regression(func, templates, directory, native, path, axis, y, topo):
    output = directory/"regression"
    output.mkdir(exist_ok=True)
    vn_file = msm.compute_msmall_variance_normalization(
        path, func/"ica/ica_mixing.tsv",func/"ica/classified_motion_ICs.txt",
        output/"aroma_vn.dscalar.nii",device="cuda:0")
    vn = maps(vn_file,axis)
    y = ((y.double()-y.double().mean(1,keepdim=True))/vn.clamp_min(.001)).float()
    atlas = templates/"MSMAll"
    rsn_root = unique(atlas,"*ica_d40_ROW_vn")
    target = maps(rsn_root/"melodic_oIC.dscalar.nii",axis)
    selected = np.loadtxt(rsn_root/"Weights.txt",dtype=np.int64,ndmin=1).reshape(-1)
    check(target.shape[1]==40 and selected.min()>0 and selected.max()<=40, "Invalid d40")
    mask = target.new_zeros(40)
    mask[torch.as_tensor(selected-1,device=D)] = 1.
    low = [maps(unique(atlas,f"*ica_d{k}_ROW_vn")/"melodic_oIC.dscalar.nii",axis)
           for k in range(7,22)]
    ok = y.amax(1)>y.amin(1)
    surface = torch.as_tensor(axis.surface_mask,device=D)
    areas = y.new_zeros(len(axis))
    for n in native.values():
        areas[n.sl] = n.q.new_area[n.idx].float()
        ok[n.sl] &= n.q.valid[n.idx]
    ok[surface] &= areas[surface]>0
    for template in low:
        ok &= template.amax(1)>template.amin(1)
    count = int(ok[surface].sum())
    check(count>.75*int(surface.sum()) and surface[ok][:count].all(),
          "Too few valid cortical observations or wrong grayordinate order")
    area = areas[ok & surface].double()
    data = y[ok].double()
    kwargs = dict(method="WRN",cortical_area=area/area.mean(),low_maps=[t[ok].double() for t in low],
                  smooth=lambda v:focal_smoothing(v,native,ok,axis))
    def fit(atlas_maps, label):
        ind,nodes,weights = _regression(data,atlas_maps[ok].double(),**kwargs)
        check(torch.isfinite(ind).all() and torch.isfinite(weights).all() and weights.any(),
              f"Invalid WRN weights for {label}")
        out = torch.zeros_like(atlas_maps)
        out[ok] = ind.float()
        np.savetxt(output/f"{label}_nodes.tsv", nodes.cpu().numpy(), delimiter="\t", fmt="%.10g")
        np.savetxt(output/f"{label}_weights.tsv",weights.cpu().numpy(),fmt="%.9g")
        return out
    individual = fit(target,"connectivity")
    fields = dict(C=(individual,target,mask))
    if topo:
        seeds = maps(unique(atlas,"*Topographic_ROIs*32k*dscalar.nii"),axis)
        goal = maps(unique(atlas,"*atlas_Topography*32k*dscalar.nii"),axis)
        check(seeds.shape==goal.shape and seeds.shape[1]==9,"Invalid topographic atlas")
        fields["T"] = fit(seeds,"topography"),goal,goal.new_ones(goal.shape[1])
    write(output/"report.json",dict(method="FNIT WRN", variance_normalization="ICA-AROMA",
          valid=int(ok.sum()), cortical=count,total=len(axis), excluded=int((~ok).sum()),
          low_dims=list(range(7,22)), selected_d40=selected.tolist(), topography=topo,
          cortical_smoothing="mesh diffusion, nominal sigma 14 mm",
          subcortical_smoothing="within-structure Gaussian, sigma 14 mm"))
    np.save(output/"valid.npy",ok.cpu().numpy())
    return fields,ok


def prepare_features(n,fields,ok,mode,directory,initial_path):
    out = directory/n.h
    out.mkdir(parents=True,exist_ok=True)
    valid = torch.zeros_like(n.roi)
    valid[n.idx] = ok[n.sl]
    source_valid = n.cortex.clone()
    kwargs = {}
    for label,(individual,target,keep) in fields.items():
        name = "rsn" if label=="C" else "topography"
        dst = target.new_zeros((len(n.lr),target.shape[1]))
        dst[n.idx] = target[n.sl]
        low = torch.zeros_like(dst)
        low[n.idx] = individual[n.sl]
        src, supported = warp(n.q,low,valid,backward=True)
        source_valid &= supported
        for side,x,roi in (("source",src,n.cortex & supported),("reference",dst,n.roi)):
            key = f"{side}_{name}"
            kwargs[key] = metric(out/f"{key}.func.gii",x)
            kwargs[key+"_weights"] = metric(out/f"{key}_weights.func.gii",roi[:,None]*keep)
    if "A" in mode:
        # Calibrate global intensity only, then estimate the current low-frequency bias field.
        ratio = n.arch * (n.atlas_arch[n.roi].mean()/n.arch[n.cortex].mean())
        low,mask = warp(n.q,ratio[:,None],n.cortex)
        smoothed = heat(low[:,0]-n.atlas_arch, n.q.mid,n.tri,mask & n.roi,math.sqrt(200))
        bias,supported = warp(n.q,smoothed[:,None],mask & n.roi,backward=True)
        source_valid &= supported
        kwargs.update(subject_myelin=metric(out/"myelin.func.gii",ratio),
                      reference_myelin=metric(out/"reference_myelin.func.gii",n.atlas_arch),
                      subject_myelin_bias=metric(out/"bias.func.gii",bias))
    check(source_valid.sum()>.8*n.cortex.sum(),"Insufficient source feature coverage")
    kwargs.update(source_roi=metric(out/"source_roi.shape.gii",source_valid),
                  reference_roi=metric(out/"reference_roi.shape.gii",n.roi))
    return msm.prepare_msmall_inputs(n.rot_path,n.lr_path,out,initial_sphere=initial_path,
                                      modalities=mode,**kwargs)


def dedrift(templates, folder, native, registered, assets):
    hashes={"L":(3636552,"3ea8b51147ecd3eb6fbabad60ec1e144172d674acbebdf3d3c280fdbc5960d59"),
            "R":(3514013,"58ced18606eddbce81c13a38e67d4b1c57acdb99269a38b04a7875788149c5ea")}
    output = {}
    for h,n in native.items():
        regular,faces = geometry(templates/f"standard_mesh_atlases/fsaverage.{h}_LR.spherical_std.164k_fs_LR.surf.gii")
        sphere=assets/"oxford_dedrift"/f"DeDriftMSMAllUKB.{h}.sphere.DeDriftMSMAllUKB.164k_fs_LR.surf.gii"
        check((sphere.stat().st_size,sha(sphere))==hashes[h],"Unverified Oxford DeDrift sphere")
        correction,tri = geometry(sphere)
        check(torch.equal(faces,tri) and len(regular)==len(correction),"DeDrift mesh mismatch")
        ids,w,miss = radial_map(regular,faces,registered[h])
        xyz = 100*F.normalize(transfer(correction,ids,w),dim=1)
        output[h],_ = repair(folder,h,xyz,n.faces,n.rot)
        gifti(folder/f"{h}.sphere.MSMAll_DeDrift.native.surf.gii",output[h],h,faces=n.faces)
        distance = (output[h]-registered[h]).norm(dim=1)
        write(folder/f"{h}.dedrift.json",dict(nearest=miss,mean_chord=float(distance.mean()),
              max_chord=float(distance.max()),sphere=sphere.name,sha256=hashes[h][1]))
    return output


def pipeline(anat,func,assets,out,modes,register,initial_paths):
    hcp = assets/"hcppipelines"
    templates = hcp/"global/templates"
    verify(hcp,out)
    from func_nuisance import verify_volume, verify_surface, surface_binding
    evidence = verify_volume(func)
    verify_surface(func, evidence)
    series = func/"surface/rest.91k.dtseries.nii"
    native = {h:load_hemi(h,anat,func,templates,out,"A" in modes) for h in "LR"}
    timing = {}
    def note(key,tick):
        torch.cuda.synchronize()
        timing[key] = time.perf_counter()-tick
        print(key,timing[key],flush=True)
        write(out/"steps.json",timing)
        return time.perf_counter()
    tick = time.perf_counter()
    registered = {}
    for number,mode in enumerate(modes.split("_"),start=1):
        directory = out/f"round{number}_{mode}"
        directory.mkdir(exist_ok=True)
        start_paths = {}
        for h,n in native.items():
            xyz,faces = geometry(initial_paths[h])
            check(torch.equal(faces,n.faces),"Wrong registration topology")
            registered[h],start_paths[h] = repair(directory,h,xyz,faces,n.rot)
        path,axis,y,tr = project(series,native,registered,directory/"projection")
        tick = note(f"{number}_projection",tick)
        fields,ok = regression(func,templates,directory,native,path,axis,y,"T" in mode)
        del y
        tick = note(f"{number}_WRN",tick)
        prepared = {h:prepare_features(n,fields,ok,mode,directory/"prep",start_paths[h])
                    for h,n in native.items()}
        del fields,ok
        tick = note(f"{number}_features",tick)
        conf = hcp/f"MSMConfig/MSMAllStrainFinalconf1to1_1to3_{number}"
        initial_paths = register(directory,"msmall",prepared,conf)
        tick = note(f"{number}_solve",tick)
    folder = out/"surface/native"
    folder.mkdir(parents=True,exist_ok=True)
    final = out/"final_solver_checked"
    final.mkdir(exist_ok=True)
    for h,n in native.items():
        xyz,faces = geometry(initial_paths[h])
        check(torch.equal(faces,n.faces),"Wrong anatomical order")
        registered[h],_ = repair(final,h,xyz,n.faces,n.rot)
    if modes=="CA_CAT":
        registered = dedrift(templates,folder,native,registered,assets)
    else:
        for h,n in native.items():
            gifti(folder/f"{h}.sphere.C_only.native.surf.gii",registered[h],h,faces=n.faces)
    tick = note("repair_and_dedrift",tick)
    path,axis,y,tr = project(series,native,registered,out/"surface",final=True)
    tick = note("final_projection",tick)
    del native,y,registered
    write(out/"volume_qc.json",dict(n_volumes=nb.load(path).shape[0],tr_s=tr,
        metadata_only=True, original_volume_qc=str(func/"volume_qc.json")))
    result = networks(SimpleNamespace(out=out,assets=assets),path,True,tr)
    check(len(result)==2 and all("error" not in row for row in result.values()),
          f"Incomplete post-registration network extraction: {result}")
    note("network",tick)
    write(out/"surface_qc.json",dict(
      mode=modes,MSMSulc=True,MSMAll=True,DeDrift=(modes=="CA_CAT"),network=result,
      registry="FNIT native MSMSulc and MSMAll, subject-specific WRN features",
      dedrift_reference='DeDriftMSMAllUKB' if modes=='CA_CAT' else None,
      architecture=('T1w/FLAIR' if (anat/'FLAIR.nii.gz').is_file() else 'T1w/T2w') if 'A' in modes else None,
      nuisance=evidence,signal_sha256=surface_binding(out),
      series_sha256=sha(path),input_sha256=sha(series),steps=timing,
      projection=json.loads((out/"surface/projection.json").read_text())))
