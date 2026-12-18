"""Research TOF MRA. Rigid anatomical registration and native vessel segmentation."""
import argparse
import csv
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np
import nibabel as nb
from scipy import ndimage as ndi
from mni_asl import axes, initial_matrix, similarity, sha, save_json, require


def discover(session):
    """Accept one source angiogram. Derived projections may claim ORIGINAL."""
    hits = []
    for path in sorted((Path(session)/'anat').glob('*_angio.nii.gz')):
        meta = path.with_name(path.name[:-7]+'.json')
        d = json.loads(meta.read_text()) if meta.is_file() else {}
        fields = [path.name, *(str(d.get(k,'')) for k in (
            'SeriesDescription','ProtocolName','SequenceName','PulseSequenceType',
            'ImageType','DerivationDescription','MRAcquisitionType','PulseSequenceDetails'))]
        text = ' '.join(fields).upper()
        if re.search(r'(?<![A-Z])(?:MIP|MINIP|MPR|VR|PROJ(?:ECTION)?|LOCALIZER|SCOUT|PHASE|DERIVED|2D)(?![A-Z])|MAXIMUM.INTENSITY|投影|CROPPED',text):
            continue
        if not re.search(r'TOF|TIME[ _-]*OF[ _-]*FLIGHT',text):
            continue
        kind=d.get('ImageType',[])
        if isinstance(kind,str):kind=re.split(r'[ ,\\]+',kind)
        if set(map(str.upper,kind)).intersection({'P','PHASE','REAL','IMAGINARY'}) or re.search(
                r'_PART-(?!MAG_)|MRV|VENOGRAM|PHASE.?CONTRAST|MIP|LOCALIZER',text):
            continue
        if str(d.get('MRAcquisitionType','3D')).upper() != '3D':
            continue
        im=nb.load(path)
        if im.ndim!=3 or min(im.shape)<8:
            continue
        rotation=im.affine[:3,:3]/np.asarray(im.header.get_zooms())
        require(np.allclose(rotation.T@rotation,np.eye(3),atol=.001),'Non-orthogonal TOF geometry')
        require(im.header.get_xyzt_units()[0] in ('mm','unknown') and
                (im.header['qform_code']>0 or im.header['sform_code']>0) and
                np.isfinite(im.affine).all() and abs(np.linalg.det(im.affine[:3,:3]))>1.e-6,
                'TOF needs valid image geometry')
        hits.append(path)
    require(len(hits)<=1,'Multiple candidate TOF source volumes. Select one run before processing.')
    return hits[0] if hits else None


def preflight(tools):
    import skimage.morphology
    import matplotlib
    from tof_model import verify_weights
    return verify_weights(tools)


def save(dst,a,ref):
    image=nb.Nifti1Image(a,ref.affine)
    image.set_sform(ref.affine,int(ref.header['sform_code']) or 1)
    image.set_qform(ref.affine,int(ref.header['qform_code']) or 1)
    image.header.set_xyzt_units('mm')
    nb.save(image,dst)


def reslice(a,index,dims,order):
    return ndi.affine_transform(a,index[:3,:3],index[:3,3],output_shape=dims,
                                order=order,mode='constant',cval=0,prefilter=False)


def register(im,x,t1,brain,anat,out):
    """Optimize on a low-pass TOF copy, measure alignment on the T1 grid."""
    geom=initial_matrix(im,t1)
    spacing=np.array(im.header.get_zooms()[:3])
    stride=np.maximum(1,np.rint(1/spacing).astype(int))
    filt=ndi.gaussian_filter(x,sigma=np.where(stride>1,0.43*stride,0.))
    filt=filt[::stride[0],::stride[1],::stride[2]].copy()
    low=nb.Nifti1Image(filt,im.affine@np.diag([*stride,1.]))
    initial=initial_matrix(low,t1)
    ref=t1.get_fdata(dtype=np.float32)
    def score(mat):
        # The matrix maps moving to fixed FSL coordinates.
        H=np.linalg.inv(axes(low))@np.linalg.inv(mat)@axes(t1)
        v=reslice(filt,H,t1.shape,1)
        sel=brain & (v>0)
        require(sel.sum()>1024,'No useful T1/TOF overlap')
        rel=mat@np.linalg.inv(initial)
        a=rel[:3,:3]
        ctr=nb.affines.apply_affine(axes(t1),(np.asarray(t1.shape)-1)/2.)
        shift=float(np.linalg.norm(nb.affines.apply_affine(rel,ctr)-ctr))
        angle=float(np.degrees(np.arccos(np.clip((np.trace(a)-1)/2.,-1,1))))
        cov=float(sel.sum()/brain.sum())
        nmi=similarity(ref[sel],v[sel])
        # Tissue boundaries inside the common field, excluding slab edges.
        safe=ndi.binary_erosion(sel,iterations=2)
        g=[ndi.gaussian_gradient_magnitude(z,.9)[safe] for z in (ref,v)]
        corr=float(np.corrcoef(*g)[0,1])
        ok=bool(np.isfinite([corr,nmi,angle,shift]).all() and
                shift<=25 and angle<=18 and cov>.12 and nmi>.012 and corr>.01
                and np.linalg.det(a)>0 and np.allclose(a.T@a,np.eye(3),atol=.002))
        return dict(shift_mm=shift,rotation_deg=angle,brain_coverage=cov,
                    gradient_correlation=corr,nmi=nmi,acceptable=ok)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp=Path(folder)
        nb.save(low,tmp/'source.nii.gz')
        np.savetxt(tmp/'header.mat',initial,fmt='%.15g')
        cmd=[str(Path(os.environ['FSLDIR'])/'bin/flirt'),'-in',tmp/'source.nii.gz',
             '-ref',anat/'T1.nii.gz','-refweight',anat/'T1_mask.nii.gz',
             '-dof','6','-cost','normmi','-nosearch','-init',tmp/'header.mat','-omat',tmp/'rigid.mat']
        subprocess.run(cmd,check=True,env=dict(os.environ,FSLOUTPUTTYPE='NIFTI_GZ',OMP_NUM_THREADS='1'))
        candidates={'geometry':initial,'rigid':np.loadtxt(tmp/'rigid.mat')}
    records={}
    for name,mat in candidates.items():
        try:
            records[name]=score(mat)
        except (ValueError,np.linalg.LinAlgError) as exc:
            records[name]={'acceptable':False,'error':str(exc)}
    good=[k for k in records if records[k]['acceptable']]
    print('Registration',records,flush=True)
    require(good,'TOF and T1 registration failed. Review slab alignment before continuing.')
    best=max(good,key=lambda k:records[k]['nmi']+0.1*records[k]['gradient_correlation'])
    transform=candidates[best]@np.linalg.inv(initial)@geom
    np.savetxt(out/'mra_to_t1.mat',transform,fmt='%.15g')
    np.savetxt(out/'t1_to_mra.mat',np.linalg.inv(transform),fmt='%.15g')
    vox=np.linalg.inv(axes(t1))@transform@axes(im)
    require(np.allclose(np.linalg.inv(vox)@vox,np.eye(4),atol=1.e-6),'Bad transform')
    return vox,{'selected':best,'candidates':records,'voxel_to_t1_voxel':vox.tolist()}


def isolate(response,support,threshold=.1):
    cc,n=ndi.label((response>=threshold)&support,structure=np.ones((3,3,3),np.uint8))
    size=np.bincount(cc.ravel())
    keep=size>=10
    keep[0]=False
    mask=keep[cc]
    sizes=size[keep]
    require(len(sizes)>0 and .00001<mask.sum()/support.sum()<.25,'Review TOF vessel mask volume')
    return mask,dict(components=int(len(sizes)),largest_component_fraction=float(sizes.max()/sizes.sum()))


def visual(out,x,mask,t1,ang,angmask):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bg='#101d2b'
    fig,axs=plt.subplots(2,3,figsize=(13,8),facecolor=bg,layout='constrained')
    vm=nb.as_closest_canonical(nb.Nifti1Image(mask.astype('uint8'),x.affine))
    xm=nb.as_closest_canonical(x)
    src=np.asanyarray(xm.dataobj);seg=np.asanyarray(vm.dataobj)>0
    for j,(axis,title) in enumerate(((2,'Axial'),(1,'Coronal'),(0,'Sagittal'))):
        extent=[0,src.shape[[i for i in range(3) if i!=axis][0]]*xm.header.get_zooms()[[i for i in range(3) if i!=axis][0]],0,
                src.shape[[i for i in range(3) if i!=axis][1]]*xm.header.get_zooms()[[i for i in range(3) if i!=axis][1]]]
        img=src.max(axis).T
        for row in (0,1):
            ax=axs[row,j];ax.set_facecolor(bg);ax.axis('off')
            ax.imshow(img,cmap='gray',origin='lower',extent=extent,
                      vmin=0,vmax=np.percentile(img,99.9))
            if row:
                ax.imshow(np.ma.masked_equal(seg.max(axis).T,False),cmap='autumn',
                          vmin=0,vmax=2,alpha=.75,origin='lower',extent=extent,interpolation='nearest')
            else:ax.set_title(title,color='white',fontsize=14)
    fig.suptitle('3D TOF   /   Intracranial maximum intensity and vessel mask',color='white',fontsize=17)
    fig.savefig(out/'mip.png',dpi=146);plt.close(fig)
    fig,axs=plt.subplots(2,4,figsize=(14,7),layout='constrained',facecolor=bg)
    def std(a):
        return np.asanyarray(nb.as_closest_canonical(nb.Nifti1Image(a,t1.affine)).dataobj)
    t=std(t1.get_fdata(dtype=np.float32));v=std(ang);m=std(angmask.astype(np.uint8))
    ix=np.flatnonzero(m.sum((0,1))>0)
    require(len(ix)>=4,'Insufficient vascular extent')
    for j,k in enumerate(np.quantile(ix,[.2,.38,.55,.78]).astype(int)):
        slab=slice(max(0,k-2),k+3)
        for row,a in enumerate((t[:,:,k],v[:,:,slab].max(2))):
            ax=axs[row,j];ax.axis('off')
            ax.imshow(a.T,cmap='gray',origin='lower',vmin=0,vmax=max(1,np.percentile(a,99.85)))
            if row==0:
                ax.set_title(f'T1   /   z = {k}',color='white')
                if m[:,:,k].any():ax.contour(m[:,:,k].T,[.5],colors=['#ff9b42'],linewidths=.55)
            else:
                ax.contour(m[:,:,slab].max(2).T,[.5],colors=['#37e7dc'],linewidths=.48)
    fig.suptitle('Rigid alignment   /   T1 with vessels above, 5 mm TOF projections below',color='white',fontsize=15)
    fig.savefig(out/'mra_qc.png',dpi=138);plt.close(fig)


def process(session,out,tools,threads,*,anat=None,device='cpu'):
    start=time.monotonic()
    source=discover(session)
    if source is None:raise ValueError('No eligible TOF source')
    preflight(tools)
    from tof_model import predict,MODEL_SHA,MODEL_URL
    from skimage.morphology import skeletonize
    anat=Path(anat) if anat else out.parent/'anat'
    t1=nb.load(anat/'T1.nii.gz')
    bm=nb.load(anat/'T1_mask.nii.gz')
    require(bm.shape==t1.shape and np.allclose(bm.affine,t1.affine,atol=.001),'T1 grid mismatch')
    brain=np.asarray(bm.dataobj)>0
    im=nb.load(source)
    x=im.get_fdata(dtype=np.float32)
    require(np.isfinite(x).all() and np.ptp(x)>0,'Invalid TOF intensities')
    stamp=sha(source)
    require(not out.exists(),'Use a new MRA output directory')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.mra-',dir=out.parent) as tmp:
        tmp=Path(tmp);final=tmp/'mra';final.mkdir()
        vox,reg=register(im,x,t1,brain,anat,final)
        t=time.monotonic()
        times=dict(registration_s=t-start)
        # Close small CSF gaps at the skull base with 4 mm dilation and 3 mm erosion.
        spacing=t1.header.get_zooms()
        distance=ndi.distance_transform_edt(~ndi.binary_fill_holes(brain),sampling=spacing)
        full=ndi.binary_fill_holes(ndi.distance_transform_edt(distance<=4.,sampling=spacing)>3.)
        support=reslice(full.astype(np.uint8),vox,im.shape,0)>0
        xref=np.where(support,x,0.)
        save(final/'angio.nii.gz',np.asanyarray(im.dataobj),im)
        save(final/'coverage.nii.gz',np.ones(im.shape,np.uint8),im)
        save(final/'brain_mask.nii.gz',support.astype(np.uint8),im)
        world=t1.affine@vox@np.linalg.inv(im.affine)
        np.savetxt(final/'tof_to_T1_ras.txt',world,fmt='%.15g')
        scores=predict(x,tools,threads,device)
        scores[~support]=0
        times['prediction_and_masking_s']=time.monotonic()-t
        t=time.monotonic()
        seg,metrics=isolate(scores,support)
        # Lee thinning on the original sampling lattice. Report no length from a 2-D projection.
        skeleton=skeletonize(seg.copy(),method='lee')>0
        require(skeleton.any() and not np.any(skeleton&~seg),'Invalid vessel skeleton')
        save(final/'vessel_skeleton.nii.gz',skeleton.astype('uint8'),im)
        save(final/'vessel_mask.nii.gz',seg.astype('uint8'),im)
        save(final/'vessel_score.nii.gz',scores,im)
        inv=np.linalg.inv(vox)
        field=reslice(np.ones(im.shape,np.float32),inv,t1.shape,1)>=.99999
        ang=reslice(x,inv,t1.shape,1)
        resp=reslice(scores,inv,t1.shape,1)
        mask_t1=reslice(seg.astype('uint8'),inv,t1.shape,0)
        for z in (ang,resp,mask_t1):z[~field]=0
        save(final/'angio_to_T1.nii.gz',ang,t1)
        save(final/'coverage_to_T1.nii.gz',field.astype('uint8'),t1)
        save(final/'vessel_score_to_T1.nii.gz',resp,t1)
        save(final/'vessel_mask_to_T1.nii.gz',mask_t1,t1)
        size=abs(float(np.linalg.det(im.affine[:3,:3])))
        metrics.update(voxel_mm3=size,covered_voxels=int(support.sum()),vessel_voxels=int(seg.sum()),
                       covered_ml=float(support.sum())*size/1000,vessel_ml=float(seg.sum())*size/1000,
                       vessel_fraction=float(seg.sum()/support.sum()),skeleton_voxels=int(skeleton.sum()),
                       intensity_median_vessel=float(np.median(x[seg])),
                       intensity_median_inside=float(np.median(x[support])),
                       above_threshold_voxels_before_cleanup={str(k):int((scores>=k).sum()) for k in (.1,.25,.5)})
        require(metrics['intensity_median_vessel']>metrics['intensity_median_inside'],'Unexpected vessel contrast')
        valid=int(np.count_nonzero(support&(x>0)))
        require(valid>0,'Empty brain')
        metrics.update(brain_positive_voxels=valid,brain_coverage=float(field[brain].mean()),
                       retained_components=metrics['components'],vessel_mm3=metrics['vessel_voxels']*size,
                       fraction_of_positive_brain=metrics['vessel_voxels']/valid)
        with (final/'metrics.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['measurement','value','unit'])
            for key,unit in [('brain_positive_voxels','voxels'),('vessel_voxels','voxels'),
                             ('vessel_mm3','mm3'),('fraction_of_positive_brain','fraction'),
                             ('retained_components','components')]:
                writer.writerow([key,metrics[key],unit])
        save_json(final/'metrics.json',metrics)
        visual(final,nb.Nifti1Image(xref,im.affine),seg,t1,reslice(xref,inv,t1.shape,1),mask_t1)
        times.update(postprocess_qc_s=time.monotonic()-t,total_s=time.monotonic()-start)
        require(stamp==sha(source),'TOF changed during execution')
        report={'pass':True,'status':'complete','source':source.name,'source_sha256':stamp,
                'measurements':metrics,'dilate_mm':4,'erode_mm':3,'elapsed_seconds':times['total_s'],
                't1_sha256':sha(anat/'T1.nii.gz'),'t1_mask_sha256':sha(anat/'T1_mask.nii.gz'),
                'shape':list(im.shape),'spacing_mm':[float(i) for i in im.header.get_zooms()],
                'registration':reg,'model':'VesselBoost manual_0429','model_sha256':MODEL_SHA,'url':MODEL_URL,
                'threshold':.1,'minimum_component_voxels':10,'connectivity':26,'device':device,
                'seconds':times,'scope':'TOF-visible vessel candidates within T1 brain and acquired slab. Not a diagnostic label.'}
        save_json(final/'qc.json',report)
        final.rename(out)
        print('TOF completed',metrics,times,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('session','out','tools'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    a=p.parse_args()
    process(a.session,a.out,a.tools,a.threads,device=a.device)


if __name__=='__main__':main()
