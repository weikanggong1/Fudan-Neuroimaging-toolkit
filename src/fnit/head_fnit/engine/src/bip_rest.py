"""HEAD resting-state additions following BIP 1.9.2 dual regression.

Use existing FNIT-cleaned series. No external programs are called. The first
stage is recomputed with all components; existing FC outputs are read-only.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time
import nibabel as nb
import numpy as np
import torch
from torch.nn import functional as F
from fnit.bigflica.stats_torch import t_to_z_gpu
from func import D,check,grid,reads,put

def table(path,data,labels):
    np.savetxt(path,data.cpu().numpy(),delimiter='\t',header='\t'.join(labels),comments='',fmt='%.12g')

def gaussian(data,sigma):
    """Separable Gaussian on XYZ x frames. Demeaning before smoothing is linear."""
    kernels=[]
    for i,s in enumerate(sigma):
        radius=math.ceil(3*s)
        p=torch.arange(-radius,radius+1,device=D,dtype=torch.float32)
        weights=torch.exp(-.5*(p/s).square())
        dims=[1]*5
        dims[i+2]=-1
        kernels.append((weights/weights.sum()).reshape(dims))
    out=torch.empty_like(data)
    for start in range(0,data.shape[-1],8):
        x=data[...,start:start+8].movedim(3,0)[:,None].contiguous()
        for kernel in kernels:
            x=F.conv3d(x,kernel,padding='same')
        out[...,start:start+8]=x[:,0].movedim(0,3)
    return out

def surface_kernel(mid,faces,vertex,sigma):
    """Gaussian kernel weighted by vertex area, using shortest mesh-edge paths."""
    from fnit.recon_all.mesh_metrics_gpu import _areas
    from fnit.msm._ordered_sparse import _group_table
    n=len(mid)
    area=_areas(mid.double(),faces)[1]
    mapping=torch.full((n,),-1,dtype=torch.long,device=D)
    mapping[vertex]=torch.arange(len(vertex),device=D)
    a,b=faces.flatten(),faces.roll(-1,1).flatten()
    keys=torch.unique(torch.cat((a*n+b,b*n+a)))
    row,col=keys//n,keys%n
    keep=(mapping[row]>=0)&(mapping[col]>=0)
    row,col=row[keep],col[keep]
    lookup,deg=_group_table(row,row.argsort(stable=True),n)
    edge=col[lookup]
    distances=(mid[edge]-mid[:,None]).norm(dim=2)
    distances[torch.arange(edge.shape[1],device=D)>=deg[:,None]]=torch.inf
    blocks=[]
    # Keep one distance per (source,target), including the self-edge.
    for initial in vertex.split(4096):
        state=initial*n+initial
        lengths=mid.new_zeros(len(state))
        front=state
        d=lengths
        while len(front):
            target=front%n
            new_dist=d[:,None]+distances[target]
            hits=new_dist<=3*sigma
            if not hits.any(): break
            candidate=((front//n)[:,None]*n+edge[target])[hits]
            all_keys,back=torch.unique(torch.cat((state,candidate)),sorted=True,return_inverse=True)
            old=mid.new_full((len(all_keys),),torch.inf)
            old[back[:len(state)]]=lengths
            new=old.clone().scatter_reduce_(0,back[len(state):],new_dist[hits],reduce='amin')
            update=new<old-1.e-10
            state,lengths=all_keys,new
            front,d=state[update],lengths[update]
        r,c=state//n,state%n
        w=area[c]*torch.exp(-.5*(lengths/sigma).square())
        denom=mid.new_zeros(n).index_add_(0,r,w)
        check((denom[r]>0).all(),'Degenerate cortical area')
        blocks.append((mapping[r],mapping[c],w/denom[r]))
    rr,cc,value=[torch.cat(v) for v in zip(*blocks)]
    return torch.sparse_coo_tensor(torch.stack((rr,cc)),value,(len(vertex),)*2,device=D).coalesce()

def gray_smooth(func,axis,y):
    """Additional 4 mm FWHM smoothing, separate cortex and each volume structure."""
    sigma=4./math.sqrt(8*math.log(2))
    result=torch.empty_like(y)
    mm=nb.affines.voxel_sizes(axis.affine)
    for structure,sl,sub in axis.iter_structures():
        if structure in ('CIFTI_STRUCTURE_CORTEX_LEFT','CIFTI_STRUCTURE_CORTEX_RIGHT'):
            hemi='L' if structure.endswith('LEFT') else 'R'
            surf=nb.load(func/f'surface/fsLR32k/{hemi}.mid.surf.gii')
            xyz=torch.as_tensor(np.asarray(surf.agg_data('pointset'),dtype=np.float64),device=D)
            faces=torch.as_tensor(np.asarray(surf.agg_data('triangle'),dtype=np.int64),device=D)
            idx=torch.as_tensor(sub.vertex.astype(np.int64),device=D)
            check(len(xyz)==32492 and idx.min()>=0 and idx.max()<len(xyz),'Expected 32k fsLR geometry')
            kernel=surface_kernel(xyz,faces,idx,sigma)
            result[sl]=torch.sparse.mm(kernel,y[sl].double()).float()
        else:
            coords=torch.as_tensor(sub.voxel.astype(np.int64),device=D)
            check((coords>=0).all(),'Unexpected non-subcortical brain model')
            coords=coords-coords.amin(0)
            shape=tuple((coords.amax(0)+1).tolist())
            gather=tuple(coords.T)
            slab=y.new_zeros((*shape,y.shape[1]+1))
            slab[gather]=torch.cat((y[sl],torch.ones_like(y[sl,:1])),1)
            sm=gaussian(slab,[sigma/float(v) for v in mm])[gather]
            result[sl]=sm[:,:-1]/sm[:,-1:].clamp_min(1.e-8)
    check(torch.isfinite(result).all(),'Invalid CIFTI smoothing')
    return result

def spatial_regression(design,y):
    """Stage 1 spatial GLM. Input is locations by components and locations by frames."""
    check(design.shape[0]==y.shape[0] and y.shape[1]>design.shape[1]+1,'Bad spatial design')
    check(torch.isfinite(design).all() and torch.isfinite(y).all(),'Nonfinite spatial design or series')
    d=design.double()
    d-=d.mean(0)
    gram=d.T@d
    check(int(torch.linalg.matrix_rank(gram))==d.shape[1],'Rank deficient spatial design')
    # Center across space, with a bounded working set at full precision.
    mu=y.mean(0,dtype=torch.float64)
    cross=d.new_zeros((d.shape[1],y.shape[1]))
    for i in range(0,len(y),16384):
        cross.addmm_(d[i:i+16384].T,y[i:i+16384].double()-mu)
    return torch.linalg.solve(gram,cross).T.contiguous()

def temporal_regression(tc,y):
    """Stage 2 with demeaned data, variance-normalized regressors and identity contrasts."""
    n,k=tc.shape
    x=tc-tc.mean(0)
    sd=x.std(0,correction=1)
    check((sd>0).all() and int(torch.linalg.matrix_rank(x))==k,'Rank deficient stage 2')
    x=x/sd
    df=n-k-1
    check(df>0 and y.shape[1]==n,'Too few residual degrees of freedom')
    inverse=torch.linalg.pinv(x)
    unit=inverse.norm(dim=1)[:,None]
    beta=y.new_empty((len(y),k))
    z=torch.empty_like(beta)
    for start in range(0,len(y),32768):
        sl=slice(start,start+32768)
        a=y[sl].T.double()
        a-=a.mean(0)
        coef=inverse@a
        residual=a-x@coef
        divisor=unit*(residual.square().sum(0)/df).sqrt()
        t=torch.where(divisor>0,coef/divisor,0.)
        # This FNIT entry point evaluates the Student tail and inverse-normal
        # transform on CUDA and returns its output in a NumPy container.
        z[sl]=torch.as_tensor(t_to_z_gpu(t.T,df,device=str(D)),device=D)
        beta[sl]=coef.T.float()
    check(torch.isfinite(beta).all() and torch.isfinite(z).all(),'Nonfinite coefficient or Z maps')
    return beta,z,df

def amplitude(func,output,prefix,tc,dim,tr):
    """BIP node SD on retained time courses; never touch existing FC or sample-SD outputs."""
    folder=func/'networks'
    meta=json.loads((folder/(prefix+'_metadata.json')).read_text())
    indices=meta['components_1based']
    fid=meta['network_ids'][-1]
    check(len(set(indices))==len(indices) and min(indices)>=1 and max(indices)<=dim,'Invalid retained component set')
    check(np.isclose(meta['tr_s'],tr) and meta['n_volumes']==len(tc),'Existing networks mismatch')
    source=folder/(prefix+'_timeseries.tsv')
    with source.open() as f:
        labels=f.readline().strip().split('\t')
    check(labels==[f'IC{i}' for i in indices],'Time course order differs from network metadata')
    signal=torch.as_tensor(np.loadtxt(source,skiprows=1,ndmin=2),device=D,dtype=torch.float64)
    check(signal.shape==(len(tc),len(indices)) and torch.isfinite(signal).all(),'Nonfinite node time courses')
    # Validate consistency with the volume/grayordinate image before publishing.
    keep=torch.tensor(indices,device=D)-1
    drop=torch.ones(dim,dtype=torch.bool,device=D)
    drop[keep]=False
    x=tc-tc.mean(0)
    nuisance=x[:,drop]
    expected=x[:,keep]
    if nuisance.shape[1]: expected=expected-nuisance@(torch.linalg.pinv(nuisance)@expected)
    delta=float((signal-expected).norm()/signal.norm().clamp_min(1.e-12))
    check(delta<1.e-4,'Existing network time courses do not match the supplied images and maps')
    amp=signal.std(0,correction=0)
    check((amp>0).all(),'Constant retained component')
    path=output/f'{fid}_{prefix}_population_amplitude.tsv'
    np.savetxt(path,torch.stack((keep+1,amp),1).cpu().numpy(),delimiter='\t',comments='',
               header='component_1based\tamplitude',fmt=['%d','%.12g'])
    return dict(node_file=path.name,node_field=fid,amplitude_ddof=0,retained_components=indices,
                original_timeseries_relative_error=delta,amplitude_factor_vs_sample_sd=math.sqrt((len(tc)-1)/len(tc)))

def save_map(path,array,source,mask,dim,gray):
    if gray:
        axis=source.header.get_axis(1)
        scalar=nb.cifti2.cifti2_axes.ScalarAxis([f'IC{i+1}' for i in range(dim)])
        image=nb.Cifti2Image(array.T.contiguous().cpu().numpy(),header=nb.Cifti2Header.from_axes((scalar,axis)))
        image.nifti_header.set_intent(3006)
    else:
        full=array.new_zeros((*source.shape[:3],dim))
        full[mask]=array
        image=nb.Nifti1Image(full.cpu().numpy(),source.affine)
        image.header.set_xyzt_units('mm')
    nb.save(image,path)
    check(nb.load(path).shape==image.shape,'Saved map dimensions')

def single(func,assets,dest,gray,dim,source,mask,y,ys,tr):
    prefix=('surface' if gray else 'volume')+f'_d{dim}'
    if gray:
        tpl=assets/f'groupICA_surf_d{dim}'/'melodic_IC.dscalar.nii'
        group=nb.load(tpl)
        check(group.shape==(dim,91282) and source.header.get_axis(1)==group.header.get_axis(1),'CIFTI template mismatch')
        design=reads(tpl).T
    else:
        tpl=assets/f'rfMRI_ICA_d{dim}.nii.gz'
        group=nb.load(tpl)
        check(group.shape[3]==dim and grid(source,group),'MNI template mismatch')
        design=reads(tpl)[mask]
    tc=spatial_regression(design,y)
    del design
    labels=[f'IC{i+1}' for i in range(dim)]
    table(dest/f'{prefix}_dr_stage1.tsv',tc,labels)
    meta=amplitude(func,dest,prefix,tc,dim,tr)
    check(ys.shape==y.shape,'Smoothed and unsmoothed shapes differ')
    beta,z,df=temporal_regression(tc,ys)
    suffix='.dscalar.nii' if gray else '.nii.gz'
    for key,data in (('beta',beta),('z',z)):
        save_map(dest/f'{prefix}_dr_stage2_{key}{suffix}',data,source,mask,dim,gray)
    if gray:
        # Descriptive diagnostics with explicit definitions. The pydr defaults
        # for scaling and frequency bins are not assumed to be identical.
        mad=(tc-tc.quantile(.5,dim=0)).abs().quantile(.5,dim=0)
        table(dest/f'{prefix}_stage1_unscaled_mad.tsv',mad[None],labels)
        power=torch.fft.rfft(tc-tc.mean(0),dim=0).abs().square()*(tr/len(tc))
        power[1:len(power) if len(tc)%2 else -1]*=2.
        hz=torch.fft.rfftfreq(len(tc),d=tr,device=D,dtype=torch.float64)
        table(dest/f'{prefix}_stage1_periodogram.tsv',torch.cat((hz[:,None],power),1),['frequency_hz']+labels)
        meta.update(auxiliary='Unscaled MAD and one-sided periodogram. pydr parity unverified.')
    meta.update(stage1_components=dim,locations=len(y),frames=len(tc),tr_s=tr,template=str(tpl),
                df=df,stage2_design_sd_ddof=1,stage2_z='Signed normal equivalent of residual Student t, intercept counted',
                stage2_max_abs_z=float(z.abs().max()),stage2_nonzero_locations=int((z.abs().amax(1)>0).sum()))
    put(dest/(prefix+'_metadata.json'),meta)
    return meta

def prepare(func,assets,gray):
    q=json.loads((func/'volume_qc.json').read_text())
    tr=float(q['tr_s'])
    nt=int(q['n_volumes'])
    if gray:
        path=func/'surface/rest.91k.dtseries.nii'
        source=nb.load(path)
        check(source.shape==(nt,91282) and np.isclose(source.header.get_axis(0).step,tr),'CIFTI dimensions or TR')
        mask=None
        y=reads(path).T.float().contiguous()
        ys=gray_smooth(func,source.header.get_axis(1),y-y.mean(1,keepdim=True))
    else:
        path=func/'clean_mni.nii.gz'
        source=nb.load(path)
        mask_image=assets/'MNI152_T1_2mm_brain_mask.nii.gz'
        check(grid(source,nb.load(mask_image)) and source.shape[3]==nt and np.isclose(source.header.get_zooms()[3],tr),'MNI grid or TR')
        mask=reads(mask_image)>0
        full=reads(path).contiguous()
        y=full[mask]
        # Linear temporal centering commutes with the spatial convolution and
        # prevents TF32 rounding of the approximately 10,000-unit baseline.
        full-=full.mean(3,keepdim=True)
        sigma=[1.8/float(v) for v in source.header.get_zooms()[:3]]
        ys=gaussian(full,sigma)[mask]
    return source,mask,y,ys,tr

@torch.no_grad()
def run(func,assets,out,stage='all'):
    os.umask(0o077)
    func,assets,out=[Path(p).resolve() for p in (func,assets,out)]
    check(out not in (func,assets,func/'surface') and not out.is_relative_to(func/'networks')
          and not out.is_relative_to(assets),'Use a dedicated output directory')
    check(stage in ('all','volume','surface'),'Invalid stage')
    check(torch.cuda.is_available(),'CUDA required')
    torch.cuda.set_device(D)
    torch.cuda.set_per_process_memory_fraction(min(1.,7_000_000_000/torch.cuda.get_device_properties(D).total_memory),D)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    out.mkdir(parents=True,exist_ok=True)
    result={}
    for name in (('volume','surface') if stage=='all' else (stage,)):
        gray=name=='surface'
        start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats(D)
        surface_qc = func/'surface_qc.json'
        geo = json.loads(surface_qc.read_text()) if gray and surface_qc.exists() else {}
        from func_nuisance import verify_volume, verify_surface
        if gray:
            evidence=geo.get('nuisance')
            check(evidence and evidence.get('model')=='WM_CSF_12motion','Missing regressed cortical data')
            verify_surface(func,evidence)
        else:
            evidence=verify_volume(func)
        meta=dict(nuisance=evidence,branch=name,registration={key:geo.get(key,False) for key in ('MSMSulc','MSMAll','DeDrift')} if gray else 'MNI152',existing_fc_unchanged=True,denoising='ICA-AROMA, highpass, WM, CSF, 12 motion terms',
                  method='BIP 1.9.2-inspired two-stage regression; ICA-AROMA, see registration field. FSL numerical parity not verified.',
                  smoothing='Additional 4 mm FWHM mesh-edge approximation and separate subcortical structures' if gray
                            else '1.8 mm Gaussian sigma, zero padding, 3 sigma kernel radius',
                  dimensions={})
        source,mask,y,ys,tr=prepare(func,assets,gray)
        torch.cuda.synchronize(D)
        meta['load_smooth_seconds']=time.perf_counter()-start
        for dim in ((25,50) if gray else (25,100)):
            prefix=f'{name}_d{dim}'
            if y.shape[1]<=dim+1 or not (func/'networks'/(prefix+'_metadata.json')).is_file():
                meta['dimensions'][str(dim)]=dict(skipped='Insufficient time points or no validated first-stage network',frames=int(y.shape[1]))
                continue
            begin=time.perf_counter()
            print('Dual regression',name,dim,flush=True)
            data=single(func,assets,out,gray,dim,source,mask,y,ys,tr)
            torch.cuda.synchronize(D)
            meta['dimensions'][str(dim)]=dict(data,seconds=time.perf_counter()-begin)
        del y,ys,source,mask
        torch.cuda.synchronize(D)
        meta.update(seconds=time.perf_counter()-start,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(D))
        put(out/(name+'_qc.json'),meta)
        print(json.dumps(meta,allow_nan=False),flush=True)
        result[name]=meta
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('func','assets','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--stage',choices=['volume','surface','all'],default='all')
    run(**vars(p.parse_args()))
