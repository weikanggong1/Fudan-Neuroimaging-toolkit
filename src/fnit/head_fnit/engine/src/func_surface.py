"""FS spherical branch of the HEAD resting-state surface projection on CUDA."""
import math
import time
import nibabel as nb
import numpy as np
import torch
import torch.nn.functional as F
from fnit.recon_all.mesh_wm_labels_gpu import closest
from fnit.recon_all.mesh_metrics_gpu import _areas
from fnit.msm._ordered_sparse import adaptive_values,_group_table
from func import D, check, grid, put, reads
from func_idps import networks

def geometry(path):
    if path.name.endswith('.gii'):
        gi=nb.load(path)
        xyz,faces=gi.agg_data('pointset'),gi.agg_data('triangle')
    else:
        xyz,faces=nb.freesurfer.read_geometry(str(path))
    x=torch.as_tensor(np.asarray(xyz,dtype=np.float64),device=D)
    f=torch.as_tensor(np.asarray(faces,dtype=np.int64),device=D)
    check(torch.isfinite(x).all() and x.shape[1]==f.shape[1]==3 and f.min()>=0 and f.max()<len(x),f'Bad geometry {path}')
    return x,f

def transform(x,mat):
    m=torch.as_tensor(mat,device=D,dtype=torch.float64)
    return x@m[:3,:3].T+m[:3,3]

def gifti(path,x,h,*,faces=None,tr=None):
    meta={'AnatomicalStructurePrimary':'CortexLeft' if h=='L' else 'CortexRight'}
    arr=nb.gifti.GiftiDataArray
    if faces is not None:
        arrays=[arr(x.float().cpu().numpy(),intent='NIFTI_INTENT_POINTSET'),
                arr(faces.int().cpu().numpy(),intent='NIFTI_INTENT_TRIANGLE')]
    elif tr is not None:
        meta['TimeStep']=str(tr)
        values=x.float().T.contiguous().cpu().numpy()
        arrays=[arr(row,intent='NIFTI_INTENT_TIME_SERIES',encoding='GIFTI_ENCODING_B64BIN') for row in values]
    else:
        arrays=[arr(x.float().cpu().numpy(),intent='NIFTI_INTENT_SHAPE')]
    nb.save(nb.GiftiImage(darrays=arrays,meta=nb.gifti.GiftiMetaData(meta)),path)

def mesh_table(faces,n):
    rows=faces.flatten()
    table,count=_group_table(rows,rows.argsort(stable=True),n)
    check(count.min()>=3,'Incomplete sphere')
    valid=torch.arange(table.shape[1],device=D)<count[:,None]
    return torch.where(valid,table,table[:,:1])

def radial_map(source,faces,target):
    """Radial barycentric triangle lookup around the nearest sphere vertex."""
    u=F.normalize(source,dim=1)
    v=F.normalize(target,dim=1)
    _,near=closest(v.float()*100,u.float()*100)
    check((near>=0).all(),'Unmatched spherical query')
    incident=mesh_table(faces,len(u))//3
    ids=torch.empty((len(v),3),dtype=torch.long,device=D)
    weights=torch.empty_like(v)
    todo=torch.arange(len(v),device=D)
    candidates=incident[near]
    # In a folded or highly anisotropic triangle the nearest vertex need not be a corner.
    for hop in range(3):
        for batch in torch.arange(len(todo),device=D).split(max(32,500000//candidates.shape[1])):
            q=todo[batch]
            triplets=faces[candidates[batch]]
            a,b,c=u[triplets].unbind(2)
            ray=v[q,None,:]
            coeff=torch.stack([(ray*torch.linalg.cross(p,r)).sum(-1) for p,r in ((b,c),(c,a),(a,b))],-1)
            denom=coeff.sum(-1,keepdim=True)
            w=coeff/torch.where(denom.abs()>1.e-16,denom,1.)
            score=torch.where(denom[...,0].abs()>1.e-16,w.amin(-1),-1.e6)
            best=score.argmax(1)
            local=torch.arange(len(q),device=D)
            ids[q]=triplets[local,best]
            weights[q]=w[local,best]
        missed=weights[todo].amin(1)<-1.e-7
        todo=todo[missed]
        if not len(todo): break
        candidates=incident[ids[todo]].flatten(1)
    check(len(todo)<.01*len(v),f'Too many sphere misses {len(todo)}/{len(v)}')
    if len(todo):
        ids[todo]=near[todo,None]
        weights[todo]=weights.new_tensor([1.,0.,0.])
    weights=weights.clamp_min(0.)
    weights/=weights.sum(1,keepdim=True).clamp_min(1.e-15)
    check(torch.isfinite(weights).all() and (weights.sum(1)>.9999).all(),'Sphere weights')
    return ids,weights,len(todo)

def transfer(x,ids,w):
    return (x[ids]*w[...,None]).sum(1)

def resample(x,valid,mid,faces,sphere,dst,tri):
    i,w,m1=radial_map(sphere,faces,dst)
    j,r,m2=radial_map(dst,tri,sphere)
    newmid=transfer(mid,i,w)
    old_area=_areas(mid,faces)[1]
    new_area=_areas(newmid,tri)[1]
    # Normalize within the permitted cortex, carrying an explicit support column.
    design=torch.cat((valid[:,None].float(),x),1)
    y=adaptive_values(i,w,j,r,design,old_area,new_area)
    support=y[:,0]>1.e-8
    result=torch.where(support[:,None],y[:,1:]/y[:,:1].clamp_min(1.e-8),0.)
    check(torch.isfinite(result).all(),'Nonfinite surface transfer')
    return result.float(),newmid,support,dict(forward_nearest=m1,reverse_nearest=m2)

def prism_keys(white,pial,faces,mask):
    """Unique (vertex, subvoxel) pairs from undistorted EPI ribbon prisms."""
    shape=torch.tensor(mask.shape,dtype=torch.long,device=D)
    voxels=mask.numel()
    # One diagonal per shared side, determined by global vertex ordering.
    tetra=((0,1,2,5),(0,1,4,5),(0,3,4,5))
    keys=[]
    for f in faces.split(4096):
        f=f.sort(1).values
        xyz=3*torch.cat((white[f],pial[f]),dim=1)
        start=xyz.amin(1).ceil().long().clamp_min(-1)
        end=torch.minimum(xyz.amax(1).floor().long(),3*shape-2)
        width=(end-start+1).clamp_min(0)
        count=width.prod(1)
        check(count.sum()<8_000_000,'Check EPI registration or ribbon bounds')
        rows=torch.arange(len(f),device=D).repeat_interleave(count)
        if not len(rows): continue
        linear=torch.arange(len(rows),device=D)-(count.cumsum(0)-count)[rows]
        w=width[rows]
        q=start[rows]+torch.stack((linear//(w[:,1]*w[:,2]),linear//w[:,2]%w[:,1],linear%w[:,2]),1)
        v=(q+1)//3
        use=mask[tuple(v.T)]
        rows,q,v=rows[use],q[use],v[use]
        if not len(rows): continue
        inside=torch.zeros(len(q),dtype=torch.bool,device=D)
        for sub in tetra:
            a,b,c,d=xyz[:,list(sub)].unbind(1)
            b,c,d=b-a,c-a,d-a
            cross=torch.linalg.cross
            basis=torch.stack((cross(c,d),cross(d,b),cross(b,c)),1)
            det=(b*basis[:,0]).sum(1)
            vec=q-a[rows]
            coeff=(basis[rows]*vec[:,None]).sum(-1)/det[rows,None]
            inside|=(det[rows].abs()>1.e-10)&(coeff.amin(1)>=-1.e-6)&(coeff.sum(1)<=1+1.e-6)
        rows,q,v=rows[inside],q[inside],v[inside]
        subid=(q+1)%3
        index=(v[:,0]*shape[1]+v[:,1])*shape[2]+v[:,2]
        code=(subid[:,0]*3+subid[:,1])*3+subid[:,2]
        keys.append(((f[rows]*voxels+index[:,None])*27+code[:,None]).flatten())
    check(keys,'Empty ribbon')
    unique=torch.unique(torch.cat(keys))
    pairs,n=torch.unique_consecutive(unique//27,return_counts=True)
    return pairs//voxels,pairs%voxels,n.float()

def ribbon(white,pial,faces,data,mask,cortex,mid):
    vertex,voxel,count=prism_keys(white,pial,faces,mask)
    total=count.new_zeros(len(white)).index_add_(0,vertex,count)
    op=torch.sparse_coo_tensor(torch.stack((vertex,voxel)),count/total[vertex],(len(white),mask.numel()),device=D).coalesce()
    x=torch.sparse.mm(op,data.reshape(-1,data.shape[-1]).contiguous())
    support=(total>0)&cortex
    missing=1.-float(support.sum()/cortex.sum())
    check(missing<.5,'Over half of cortical vertices lack BOLD support')
    # Nearest along surface edges within 10 mm, without crossing the medial wall.
    edge=faces.roll(-1,1).flatten()[mesh_table(faces,len(white))]
    ids=torch.arange(len(white),device=D)
    lengths=(mid[edge]-mid[:,None]).norm(dim=2)
    dist=torch.where(support,0.,torch.inf).double()
    for _ in range(30):
        best,k=(dist[edge]+lengths).min(1)
        ok=(best<dist)&(best<=10)&cortex
        if not ok.any(): break
        dist[ok]=best[ok]
        ids[ok]=ids[edge[ok,k[ok]]]
    valid=dist.isfinite()&cortex
    x=torch.where(valid[:,None],x[ids],0.)
    return x,valid,missing

def smooth_surface(x,mid,faces,valid):
    """Area-weighted Gaussian over edge-geodesic distances up to three hops."""
    n=len(mid)
    neighbors=faces.roll(-1,1).flatten()[mesh_table(faces,n)]
    root=torch.arange(n,device=D)[:,None]
    current=root
    distance=torch.zeros((n,1),dtype=torch.float64,device=D)
    keys,distances=[],[]
    sigma=2/math.sqrt(8*math.log(2))
    for step in range(4):
        active=valid[current]&(distance<=3*sigma)
        keys.append((root*n+current)[active])
        distances.append(distance[active])
        if step==3: break
        nxt=neighbors[current]
        length=(mid[current][:,:,None]-mid[nxt]).norm(dim=3)
        distance=torch.where(active[:,:,None],distance[:,:,None]+length,torch.inf).flatten(1)
        current=nxt.flatten(1)
    unique,back=torch.unique(torch.cat(keys),return_inverse=True)
    dist=mid.new_full((len(unique),),torch.inf).scatter_reduce_(0,back,torch.cat(distances),'amin')
    row,col=unique//n,unique%n
    area=_areas(mid,faces)[1]
    weight=torch.exp(-.5*(dist/sigma).square())*area[col]
    s=mid.new_zeros(n).index_add_(0,row,weight)
    op=torch.sparse_coo_tensor(torch.stack((row,col)),(weight/s[row].clamp_min(1.e-10)).float(),(n,n),device=D).coalesce()
    return torch.sparse.mm(op,x)

def hemisphere(args,h,atlas,model,data,mask,tkr_to_t1,t1_to_vox,tr):
    root=args.anat/'recon'
    folder=args.out/'surface'
    side=h.lower()+'h'
    white,faces=geometry(root/'surf'/f'{side}.white')
    pial,f2=geometry(root/'surf'/f'{side}.pial')
    sphere,f3=geometry(root/'surf'/f'{side}.sphere.reg')
    check(torch.equal(faces,f2) and torch.equal(faces,f3) and white.shape==pial.shape==sphere.shape,'Inconsistent native mesh')
    white,pial=transform(white,tkr_to_t1),transform(pial,tkr_to_t1)
    mid=(white+pial)*.5
    labels=nb.freesurfer.read_label(str(root/'label'/f'{side}.cortex.label'))
    cortex=torch.zeros(len(white),dtype=torch.bool,device=D)
    cortex[torch.as_tensor(labels.astype(np.int64),device=D)]=True
    check(cortex.any(),'Empty cortex label')
    x,valid,missed=ribbon(transform(white,t1_to_vox),transform(pial,t1_to_vox),faces,data,mask,cortex,mid)
    print(h,'ribbon',len(x),'missing',missed,flush=True)
    native=folder/'native'
    gifti(native/f'{h}.rest.func.gii',x,h,tr=tr)
    gifti(native/f'{h}.mid.surf.gii',mid,h,faces=faces)
    gifti(native/f'{h}.valid.shape.gii',valid,h)
    fs,fs_tri=geometry(atlas/f'fs_{h}'/f'fsaverage.{h}.sphere.164k_fs_{h}.surf.gii')
    bridge,_=geometry(atlas/f'fs_{h}'/f'fs_{h}-to-fs_LR_fsaverage.{h}_LR.spherical_std.164k_fs_{h}.surf.gii')
    lr,lr_tri=geometry(atlas/f'{h}.sphere.32k_fs_LR.surf.gii')
    check(len(fs)==len(bridge)==163842 and len(lr)==32492,'HCP sphere dimensions')
    ids,w,miss=radial_map(fs,fs_tri,sphere)
    registered=100*F.normalize(transfer(bridge,ids,w),dim=1)
    gifti(native/f'{h}.sphere.fsLR.surf.gii',registered,h,faces=faces)
    qc=dict(native_vertices=len(x),cortex_vertices=int(cortex.sum()),missing_before_fill_fraction=missed,
            native_valid=int(valid.sum()),fsLR_sphere_nearest=miss)
    for name,source,target,tri in [('fsaverage',sphere,fs,fs_tri),('fsLR32k',registered,lr,lr_tri)]:
        y,mm,ok,report=resample(x,valid,mid,faces,source,target,tri)
        if name=='fsLR32k':
            ok&=model
            y[~ok]=0
            sm=smooth_surface(y,mm,tri,ok)
            gifti(folder/name/f'{h}.rest.sm2.func.gii',sm,h,tr=tr)
        gifti(folder/name/f'{h}.rest.func.gii',y,h,tr=tr)
        gifti(folder/name/f'{h}.valid.shape.gii',ok,h)
        gifti(folder/name/f'{h}.mid.surf.gii',mm,h,faces=tri)
        qc[name]=dict(valid=int(ok.sum()),vertices=len(y),**report)
        print(h,name,qc[name],flush=True)
    return sm,qc

def surface(args,fb,fs,nbold,sb,tr):
    from func_nuisance import verify_volume, surface_binding
    evidence=verify_volume(args.out)
    folder=args.out/'surface'
    for name in ('native','fsaverage','fsLR32k'):
        (folder/name).mkdir(exist_ok=True,parents=True)
    atlas=args.assets/'hcppipelines/global/templates/standard_mesh_atlases'
    tmpl=args.assets/'groupICA_surf_d25/melodic_IC.dscalar.nii'
    axis=nb.load(tmpl).header.get_axis(1)
    check(len(axis)==91282,'Expected 91k template')
    root=args.anat/'recon'
    orig=nb.load(root/'mri/orig.mgz')
    tkr_to_t1=orig.affine@np.linalg.inv(orig.header.get_vox2ras_tkr())
    t1_to_vox=np.linalg.inv(sb.affine)@np.linalg.inv(np.loadtxt(args.out/'func2t1_world.mat'))
    native=args.out/'clean_native.nii.gz'
    maskfile=args.out/'func_mask.nii.gz'
    mni=args.out/'clean_mni.nii.gz'
    mni_ref=nb.load(mni)
    check(grid(sb,nb.load(native)) and grid(sb,nb.load(maskfile)) and nb.load(native).shape==nbold.shape,'Native BOLD input mismatch')
    check(np.allclose(axis.affine,mni_ref.affine,atol=1.e-3) and tuple(axis.volume_shape)==mni_ref.shape[:3],'CIFTI MNI lattice')
    data=reads(native)
    mask=reads(maskfile)>.5

    values=data.new_zeros(len(axis),data.shape[-1])
    qc=dict(TR_s=tr,frames=data.shape[-1],method='FNIT sphere.reg to fsLR via FS bridge',
            MSMAll=False,MSMSulc=False,DeDrift=False,template=str(tmpl),hemispheres={},
            surface_smoothing_fwhm_mm=2.,ribbon='3x3x3 subvoxel prism tessellation and geodesic nearest fill')
    sides={'CIFTI_STRUCTURE_CORTEX_LEFT':'L','CIFTI_STRUCTURE_CORTEX_RIGHT':'R'}
    for structure,sl,model in axis.iter_structures():
        if structure not in sides: continue
        tick=time.perf_counter()
        h=sides[structure]
        vert=torch.as_tensor(model.vertex.astype(np.int64),device=D)
        roi=torch.zeros(32492,dtype=torch.bool,device=D)
        roi[vert]=True
        signal,q=hemisphere(args,h,atlas,roi,data,mask,tkr_to_t1,t1_to_vox,tr)
        values[sl]=signal[vert]
        torch.cuda.synchronize(D)
        q['seconds']=time.perf_counter()-tick
        qc['hemispheres'][h]=q
    check(len(qc['hemispheres'])==2,'Missing cortex in CIFTI axis')
    del data
    isvol=torch.as_tensor(axis.volume_mask,device=D)
    ijk=torch.as_tensor(axis.voxel[axis.volume_mask].astype(np.int64),device=D)
    values[isvol]=reads(mni)[tuple(ijk.T)]
    check(torch.isfinite(values).all() and values[isvol].any(),'Invalid CIFTI volume')
    varying=values.std(1)>0
    qc['temporal_coverage_by_structure']={str(k):float(varying[sl].float().mean()) for k,sl,_ in axis.iter_structures()}
    qc['grayordinates']=dict(total=len(axis),surface=int((~isvol).sum()),volume=int(isvol.sum()))
    dt=folder/'rest.91k.dtseries.nii'
    series=nb.cifti2.cifti2_axes.SeriesAxis(0.,tr,values.shape[1])
    ci=nb.Cifti2Image(values.T.cpu().numpy(),header=nb.Cifti2Header.from_axes((series,axis)))
    ci.nifti_header.set_intent('NIFTI_INTENT_CONNECTIVITY_DENSE_SERIES')
    nb.save(ci,dt)
    check(nb.load(dt).header.get_axis(1)==axis,'Saved CIFTI axis changed')
    qc.update(nuisance=evidence,signal_sha256=surface_binding(args.out,native=True))
    qc['networks']=networks(args,dt,True,tr)
    put(folder/'qc.json',qc)
    return {},qc
