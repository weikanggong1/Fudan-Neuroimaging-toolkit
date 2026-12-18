"""CUDA UKB resting-state scalar metrics and multivariate networks."""
import measurement_schema as ms
import nibabel as nb
import numpy as np
import torch
from func import D, check, grid, put, reads

def triple(y):
    return [y.mean().item(), y.quantile(.5).item(), y.quantile(.9).item()]

def confounds(out,clean):
    """One row per acquired frame. FD starts at zero, DVARS at n/a."""
    motion=torch.as_tensor(np.loadtxt(out/'motion.par'),device=D,dtype=torch.float64)
    check(motion.shape==(clean.shape[1],6) and clean.ndim==2,'Confound dimensions')
    step=motion.diff(dim=0,prepend=motion[:1]).abs()
    fd=50.*step[:,:3].sum(1)+step[:,3:].sum(1)
    dvars=clean.double().diff(dim=1).square().mean(0).sqrt()
    check(torch.isfinite(dvars).all(),'Invalid DVARS')
    table=torch.cat((motion,fd[:,None],torch.cat((fd[:1],dvars))[:,None]),dim=1)
    tmp=out/'confounds.tsv.partial'
    with tmp.open('w') as f:
        f.write('rot_x\trot_y\trot_z\ttrans_x\ttrans_y\ttrans_z\tframewise_displacement\tdvars\n')
        rows=table.cpu().numpy()
        f.write('\t'.join(f'{v:.10g}' for v in rows[0,:7])+'\tn/a\n')
        np.savetxt(f,rows[1:],delimiter='\t',fmt='%.10g')
    tmp.replace(out/'confounds.tsv')

def series_scores(x, clean):
    x=x.double()
    check(torch.isfinite(x).all(),'Nonfinite time series')
    sd,mu=torch.std_mean(x,dim=1)
    tsnr=mu[sd>0]/sd[sd>0]
    valid=tsnr[tsnr>.1]
    check(len(valid)>0, 'No positive tSNR')
    # FSL fslstats -p 50 selects sorted element floor(n/2).
    median=valid.kthvalue(len(valid)//2+1).values.item()
    x=x[x.sum(1)!=0]
    x=x-x.mean(1,keepdim=True)
    a=4*x.square().sum()/x.shape[1]
    check(a>0,'Zero DSE energy')
    s=(x[:,1:]+x[:,:-1]).square().sum(0)/a
    d=(x[:,1:]-x[:,:-1]).square().sum(0)/a
    base=ms.number(67) if clean else ms.number(58)
    result={str(base+i):v for i,v in enumerate(triple(s)+triple(d)+[-k for k in triple(d-s)])}
    result[ms.key(861) if clean else ms.key(860)]=1./median
    return result

def voxel_motion(inv_vox, mask):
    delta=inv_vox.diff(dim=0)[:,:3,:].reshape(-1,4)
    pts=mask.nonzero().double()
    space=[]
    sums=delta.new_zeros(2,len(inv_vox)-1)
    for xyz in pts.split(4096):
        h=torch.cat((xyz,torch.ones_like(xyz[:,:1])),dim=1)
        off=(delta@h.T).reshape(-1,3,len(xyz))
        offsets=torch.stack((torch.hypot(off[:,0],off[:,1]),off[:,2].abs()))
        space.append(offsets.mean(dim=1))
        sums+=offsets.sum(dim=2)
    space=torch.cat(space,dim=1)
    vals=triple(sums[0]/len(pts))+triple(sums[1]/len(pts))+triple(space[0])[1:]+triple(space[1])[1:]
    return {str(ms.number(95)+i):v for i,v in enumerate(vals)}

def good_components(assets,d):
    bad=({4,23,24,25} if d==25 else {1,44,47,51,54,55,56,59,61,62,*range(65,93),*range(94,101)})
    good=sorted(set(range(1,d+1))-bad)
    match=list(assets.glob(f'*GoodComponents_d{d}_v1*'))
    if match:
        check(len(match)==1,'Multiple good component files')
        txt=match[0].read_text().replace(',',' ').replace('[',' ').replace(']',' ')
        values=[float(v) for v in txt.split()]
        if len(values)==d and set(values)<={0.,1.}: values=[i+1 for i,v in enumerate(values) if v]
        check(sorted(values)==good or sorted(v+1 for v in values)==good, f'Unexpected good components d{d}')
    return good

def network(args, path, dim, surf, tr):
    if surf:
        tpl=args.assets/f'groupICA_surf_d{dim}'/'melodic_IC.dscalar.nii'
        ids=(ms.number(2341),ms.number(2343),ms.number(2345)) if dim==25 else (ms.number(2342),ms.number(2344),ms.number(2346))
        constants=(8.9849,9.1613) if dim==25 else (10.1170,10.4806)
        ridge=.1
        good=list(range(1,dim+1))
        prefix=f'surface_d{dim}'
    else:
        tpl=args.assets/f'rfMRI_ICA_d{dim}.nii.gz'
        ids=(ms.number(864),ms.number(866),ms.number(868)) if dim==25 else (ms.number(865),ms.number(867),ms.number(869))
        constants=(10.6484,10.6707) if dim==25 else (19.7177,18.8310)
        ridge=.5
        good=good_components(args.assets,dim)
        prefix=f'volume_d{dim}'
    check(tpl.exists(),f'Missing {tpl}')
    img,group=nb.load(path),nb.load(tpl)
    if surf:
        check(img.shape[1]==91282 and group.shape==(dim,91282),'CIFTI dimensions')
        check(img.header.get_axis(1)==group.header.get_axis(1),'CIFTI BrainModelAxis mismatch')
        check(np.isclose(img.header.get_axis(0).step,tr),'CIFTI TR mismatch')
        design=reads(tpl).T.double()
        y=reads(path).T.double()
        maskfile=None
    else:
        maskfile=args.assets/'MNI152_T1_2mm_brain_mask.nii.gz'
        if not maskfile.exists(): maskfile=args.assets/'MNI152_T1_2mm_brain.nii.gz'
        check(grid(img,group) and grid(img,nb.load(maskfile)) and group.shape[3]==dim,'MNI group map grid')
        check(np.isclose(img.header.get_zooms()[3],tr),'MNI TR')
        mask=reads(maskfile)>0
        design=reads(tpl)[mask].double()
        y=reads(path)[mask].double()
    check(torch.isfinite(y).all() and torch.isfinite(design).all() and y.shape[1]>dim,'Network data')
    # FSL spatial GLM with --demean. The same design is fit to every frame.
    design-=design.mean(0)
    y-=y.mean(0)
    gram=design.T@design
    ts=torch.linalg.solve(gram,design.T@y).T
    del y,design
    x=ts-ts.mean(0)
    keep=torch.tensor(good,device=D)-1
    bad=torch.ones(dim,dtype=torch.bool,device=D)
    bad[keep]=False
    noise=x[:,bad]
    x=x[:,keep]
    if noise.shape[1]:
        x-=noise@(torch.linalg.pinv(noise)@x)
    cov=x.T@x/(x.shape[0]-1)
    amp=cov.diag().sqrt()
    check((amp>0).all(),'Constant network component')
    scale=cov.diag().square().mean().sqrt()
    prec=torch.linalg.inv(cov/scale+ridge*torch.eye(len(good),device=D,dtype=cov.dtype))
    full=cov/amp[:,None]/amp[None,:]
    part=-prec/torch.outer(prec.diag(),prec.diag()).sqrt()
    j,i=torch.tril_indices(len(good),len(good),-1,device=D)
    dest=args.out/'networks'
    dest.mkdir(exist_ok=True)
    files=[]
    for fid,r,mult in zip(ids,(full[i,j],part[i,j],x.std(0,correction=0)),(*constants,None)):
        target=dest/f'{fid}_{prefix}.tsv'
        if mult is not None:
            check((r.abs()<1).all(),'Degenerate network correlation')
            z=r.atanh()
            table=torch.stack((keep[i]+1,keep[j]+1,r,z,z*mult),1)
            header='component_i_1based\tcomponent_j_1based\tr\tfisher_z\tukb_fixed_scale_reference_only'
            fmt=['%d','%d','%.10g','%.10g','%.10g']
        else:
            table=torch.stack((keep+1,r),1)
            header='component_1based\tamplitude'
            fmt=['%d','%.10g']
        np.savetxt(target,table.cpu().numpy(),delimiter='\t',comments='',header=header,fmt=fmt)
        files.append(target.name)
    tsname=prefix+'_timeseries.tsv'
    np.savetxt(dest/tsname,x.cpu().numpy(),delimiter='\t',comments='',fmt='%.10g',header='\t'.join('IC%d'%i for i in good))
    from func_nuisance import digest
    meta=dict(input=path.name,input_sha256=digest(path),
              files_sha256={name:digest(dest/name) for name in files+[tsname]},
              template=str(tpl),mask=str(maskfile) if maskfile else None,
              network_ids=list(ids),components_1based=good,tr_s=tr,n_volumes=len(x),
              amplitude_ddof=0,ridge_lambda=ridge,ukb_reference_only_r_to_z_multipliers=constants,
              calibration='UKB reference multipliers are not calibrated to HEAD. Use r and raw Fisher z.',
              files=files+[tsname],n_nodes=len(good),n_edges=len(i))
    put(dest/(prefix+'_metadata.json'),meta)
    return meta

def networks(args, path, surf, tr):
    result={}
    for d in ((25,50) if surf else (25,100)):
        try:
            result[str(d)]=network(args,path,d,surf,tr)
        except (OSError,ValueError,torch.linalg.LinAlgError) as exc:
            result[str(d)]=dict(error=str(exc))
            print('Skipped network', d, repr(exc),flush=True)
    return result
