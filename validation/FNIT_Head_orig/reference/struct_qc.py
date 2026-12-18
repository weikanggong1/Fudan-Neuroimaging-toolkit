#!/usr/bin/env python3
"""Read-only anatomical QC of one HEAD derivatives session. No source IDs in outputs."""
import argparse
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
import nibabel as nb
from scipy import ndimage as ndi


def finite(x):
    return round(float(x), 6) if np.isfinite(x) else None


def correlation(a, b):
    if a.size < 100 or a.std() < 1.e-8 or b.std() < 1.e-8:
        return None
    return finite(np.corrcoef(a, b)[0, 1])


def nmi(x, y):
    if len(x) < 100 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    h = np.histogram2d(x, y, bins=64)[0]
    h /= h.sum()
    def ent(p):
        p = p[p > 0]
        return -np.dot(p, np.log(p))
    return finite((ent(h.sum(0)) + ent(h.sum(1))) / ent(h))


def plane_segments(verts, faces, z):
    """Intersect a triangle mesh in voxel coordinates with axial plane z."""
    levels = verts[:, 2][faces]
    idx = (levels.min(axis=1) <= z) & (levels.max(axis=1) > z)
    points = verts[faces[idx]]
    if not len(points):
        return np.empty((0, 2, 2))
    nxt = points[:, [1, 2, 0], :]
    crosses = (points[..., 2] > z) != (nxt[..., 2] > z)
    p, q = points[crosses], nxt[crosses]
    t = (z - p[:, 2]) / (q[:, 2] - p[:, 2])
    return (p[:, :2] + t[:, None] * (q[:, :2] - p[:, :2])).reshape(-1, 2, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='Single derivatives session')
    p.add_argument('--qc', type=Path, required=True, help='Separate QC output directory')
    args = p.parse_args()
    out = args.out.resolve()
    anat, dest = out/'anat', args.qc.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(dest/'.mpl-cache'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    report = dict(status='waiting', images={}, alignment={}, tissue={}, mni={}, freesurfer={},
                  figures=[], pending=[], warnings=[])
    warns, pending = report['warnings'], report['pending']

    def finish():
        payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
        name = dest/('.struct_qc.%s.json' % os.getpid())
        name.write_text(payload, encoding='utf-8')
        name.replace(dest/'struct_qc.json')
        print(json.dumps({k:report[k] for k in ('status','figures','pending','warnings')}))

    def read(name, ref=None):
        f = anat/(name+'.nii.gz')
        if name=='T1_to_MNI_jac':
            from finish_mni import resolve
            f=resolve(out,'anat/T1_to_MNI_jac.nii.gz')
        if not f.is_file():
            return None
        try:
            im = nb.as_closest_canonical(nb.load(f))
            if im.ndim != 3 or not np.isfinite(im.affine).all() or abs(np.linalg.det(im.affine[:3,:3])) < 1e-9:
                raise ValueError('invalid spatial transform')
            if ref is not None and (ref.shape != im.shape or not np.allclose(ref.affine, im.affine, atol=.001)):
                warns.append(name+' grid mismatch')
                return None
            a = im.get_fdata(dtype=np.float32, caching='unchanged')
            if not np.isfinite(a).all():
                warns.append(name+' nonfinite voxels')
                return None
            return im, a
        except Exception as exc:
            warns.append(name+' unreadable: '+type(exc).__name__)
            return None

    def select(names, ref=None):
        for s in names:
            pair = read(s,ref)
            if pair is not None:
                return s, pair[0], pair[1]
        return None

    selected = select(['T1_brain','T1_brain_pre','T1_bet'])
    if selected is None:
        pending.append('T1 brain extraction')
        finish()
        return
    t1name, ref, t1 = selected
    spacing = nb.affines.voxel_sizes(ref.affine)
    voxel = abs(float(np.linalg.det(ref.affine[:3,:3])))
    report['reference'] = dict(stage=t1name, shape=list(map(int,ref.shape)),
        axes=''.join(nb.aff2axcodes(ref.affine)), spacing_mm=spacing.round(6).tolist(),
        voxel_mm3=finite(voxel))
    available = select(['T1_mask','T1_bet_mask'],ref)
    mask = available[2]>.5 if available else t1>0
    report['reference']['mask'] = available[0] if available else 'brain nonzero support'
    if available and np.any((available[2]!=0) & (available[2]!=1)):
        warns.append('Brain mask is not binary')
    del available
    if not mask.any():
        warns.append('Empty brain mask')
        finish()
        return
    labels, count = ndi.label(mask)
    n = np.bincount(labels.ravel())[1:]
    core = labels == n.argmax()+1
    del labels
    nmask = int(mask.sum())
    vol = nmask*voxel/1000
    report['brain_mask'] = dict(voxels=nmask, volume_ml=finite(vol), components=int(count),
        largest_fraction=finite(core.sum()/nmask),
        boundary_voxels=int(nmask-mask[1:-1,1:-1,1:-1].sum()))
    if not (500 <= vol <= 2400):
        warns.append('Review brain-mask volume')
    bet = read('T1_bet_mask',ref)
    if bet is not None and report['reference']['mask']=='T1_mask':
        m = bet[1]>.5
        report['brain_mask']['bet_dice'] = finite(2*(mask&m).sum()/(nmask+m.sum()))
        del m
    del bet
    inner = ndi.binary_erosion(core, iterations=max(1,int(round(4./spacing.min()))))
    if not inner.any():
        warns.append('No eroded intracranial support')
        finish()
        return
    # All displays use pre-extracted brain volumes. Do not use full-head or raw scans.
    data = {'T1w':t1}
    sources = {'T1w':t1name}
    for key in ('T2w','FLAIR'):
        pair = select([key+'_brain',key+'_brain_pre'], ref)
        if pair:
            data[key],sources[key] = pair[2],pair[0]
        if sources.get(key) != key+'_brain':
            pending.append(key+' final')
        xf = anat/(key+'_iso_to_T1.mat')
        if xf.is_file():
            try:
                mat = np.loadtxt(xf)
                if mat.shape != (4,4) or not np.isfinite(mat).all():
                    raise ValueError
                rot = mat[:3,:3]
                report['alignment'][key] = dict(determinant=finite(np.linalg.det(rot)),
                    orthogonality_error=finite(np.linalg.norm(rot.T@rot-np.eye(3))),
                    rotation_deg=finite(np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2,-1,1)))))
            except Exception:
                warns.append(key+' rigid matrix unavailable or invalid')
    if t1name!='T1_brain':
        pending.append('T1 final')
    # Select supratentorial slabs only. No projection through the head.
    ijk = ndi.find_objects(core.astype(np.uint8))[0]
    lo=np.array([s.start for s in ijk])
    hi=np.array([s.stop-1 for s in ijk])
    slices = np.rint(lo[2]+np.array([.49,.62,.75])*(hi[2]-lo[2])).astype(int)
    report['axial_indices_RAS_zero_based'] = slices.tolist()
    render = 500<=vol<=2400 and n.max()/nmask>.9 and np.all((hi-lo)*spacing>65)
    if not render:
        warns.append('No display: brain-mask extent requires review')
    shown={}
    pve={}
    for i, name in enumerate(('CSF','GM','WM')):
        pair = read('fast/T1_brain_pve_'+str(i),ref)
        if pair:
            a = pair[1]
            pve[name] = a[mask]
            report['tissue'][name+'_ml'] = finite(a[mask].sum(dtype=float)*voxel/1000)
            if a.min() < -.001 or a.max() > 1.001:
                warns.append(name+' PVE outside [0,1]')
    if len(pve)==3:
        report['tissue']['pve_sum_abs_error_mean'] = finite(np.mean(np.abs(sum(pve.values())-1)))
    else:
        pending.append('FAST PVE')
    wm = read('wmseg',ref)
    wmmask = wm[1]>.5 if wm else None
    if wmmask is not None:
        report['tissue']['wmseg_ml'] = finite(wmmask.sum()*voxel/1000)
        report['tissue']['wmseg_outside_mask_voxels'] = int((wmmask&~mask).sum())
    del wm
    for key,a in data.items():
        v=a[mask]
        q=np.percentile(v,[1,50,99,99.5])
        if q[-1]<=q[0]:
            warns.append(key+' flat intensity')
            render=False
        record=dict(source=sources[key], masked_p01_p50_p99=[finite(i) for i in q[:3]],
            positive_mask_fraction=finite((v>0).mean()),nonzero_outside_mask=int(np.count_nonzero(a[~mask])))
        if pve:
            record['tissue_medians']={k:finite(np.median(v[y>.9])) for k,y in pve.items() if (y>.9).any()}
        report['images'][key]=record
        shown[key]=np.clip((a[:,:,slices]-q[0])/max(q[-1]-q[0],1.e-8),0,1)*core[:,:,slices]
        if key!='T1w':
            # Intensity and gradient correspondence are complementary. Contrast may reverse.
            x=np.clip(t1[inner][::3],*np.percentile(t1[inner][::3],[.5,99.5]))
            y=a[inner][::3]
            y=np.clip(y,*np.percentile(y,[.5,99.5]))
            g=ndi.gaussian_gradient_magnitude(a,1./spacing)[inner][::3]
            report['alignment'].setdefault(key,{}).update(
                nmi_64bins= nmi(x,y), intensity_r=correlation(x,y),
                gradient_magnitude_r=correlation(gref,g), sample_count=int(len(x)))
        else:
            gref=ndi.gaussian_gradient_magnitude(a,1./spacing)[inner][::3]
    first = read('first/T1_first_all_fast_firstseg',ref)
    if first:
        a=first[1]
        keys,cnts=np.unique(a[a>0],return_counts=True)
        report['first']=dict(label_count=int(len(keys)),
            label_ml={str(int(k)):finite(v*voxel/1000) for k,v in zip(keys,cnts)},
            outside_mask_voxels=int(((a>0)&~mask).sum()))
    else:
        pending.append('FIRST')
    from struct_idp import sienax_report
    try:
        sienax=sienax_report(anat)
    except (OSError,ValueError,KeyError):
        sienax=None
    if sienax is not None:
        report['sienax']={}
        for line in sienax.read_text(errors='ignore').splitlines():
            z=line.split()
            if len(z)>=3 and z[0] in ('BRAIN','GREY','WHITE','pgrey','vcsf'):
                try:
                    report['sienax'][z[0]]=dict(normalized_ml=finite(float(z[1])/1000),native_ml=finite(float(z[2])/1000))
                except ValueError:
                    warns.append('SIENAX row not numeric')
    if not all(k in report.get('sienax',{}) for k in ('BRAIN','GREY','WHITE')):
        pending.append('SIENAX')
    for k in ['T1','T2w','FLAIR']:
        result=read(k+'_brain_to_MNI')
        if result is None:
            file=next((out/'mni/anat').glob('*_desc-'+('T1w' if k=='T1' else k)+'_*.nii.gz'),None)
            if file:
                import nibabel as _nb
                ni=_nb.load(file)
                result=(ni,ni.get_fdata(dtype=np.float32))
        if result:
            im,a=result
            report['mni'][k]=dict(shape=[int(j) for j in a.shape], nonzero_voxels=int(np.count_nonzero(a)))
            if not a.max()>0:
                warns.append(k+' empty MNI image')
    jac=read('T1_to_MNI_jac')
    if jac:
        a=jac[1]
        report['mni']['jacobian']=dict(resolution_mm=float(jac[0].header.get_zooms()[0]),
            scope='whole fitted reference lattice',nonpositive_voxels=int((a<=0).sum()),
            percentiles_01_50_99=[finite(v) for v in np.percentile(a,[1,50,99])])
    fit=anat/'jacobian_qc.json'
    if fit.is_file():
        report['mni']['jacobian_in_brain']=json.loads(fit.read_text())
    details=anat/'affine_qc.json'
    if details.is_file():
        report['mni']['fnirt']=json.loads(details.read_text()).get('registration')
    lesion=read('../bianca/WMH_mask',ref)
    wmh=None
    if lesion:
        wmh=lesion[1]>.5
        report['wmh']=dict(voxels=int(wmh.sum()),volume_ml=finite(wmh.sum()*voxel/1000),
            outside_mask_voxels=int((wmh&~mask).sum()))
    else:
        pending.append('BIANCA')
    fs = out/'subjects'/(out.parent.name+'_'+out.name)
    report['freesurfer']['recon_all_done'] = (fs/'scripts/recon-all.done').is_file()
    if not report['freesurfer']['recon_all_done']:
        pending.append('FreeSurfer')
    # Theme and layout shared by both figures. Left is anatomical left.
    bg,fg,muted='#0b1521','#eef4fc','#a2bfce'
    teal,amber='#44e1cf','#ffbb65'
    def canvas(cols, title, desc):
        fig,axes=plt.subplots(3,len(cols),figsize=(4.05*len(cols)+.8,11.8),squeeze=False,facecolor=bg)
        fig.subplots_adjust(left=.049,right=.989,top=.879,bottom=.057,hspace=.026,wspace=.021)
        fig.text(.05,.955,title,color=fg,fontsize=19,weight='bold',va='center')
        fig.text(.05,.922,desc,color=muted,fontsize=10,va='center')
        for j,name in enumerate(cols):
            axes[0,j].set_title(name,fontsize=12,weight='bold',color=fg,pad=8)
        return fig,axes

    def panel(ax,frame,row,col):
        ax.set_axis_off()
        zz=slices[row]
        img=frame[:,:,row]
        ax.imshow(np.swapaxes(img,0,1),origin='lower',cmap='gray',vmin=0,vmax=1,interpolation='bilinear')
        ax.set_xlim(max(0,lo[0]-6),min(ref.shape[0]-1,hi[0]+6))
        ax.set_ylim(max(0,lo[1]-6),min(ref.shape[1]-1,hi[1]+6))
        ax.set_aspect(spacing[1]/spacing[0])
        if col==0:
            ax.text(-.069,.5,f'z {zz}',transform=ax.transAxes,color=muted,fontsize=9,rotation=90,
                    ha='center',va='center')
        for xpos,letter in [(.04,'L'),(.96,'R')]:
            ax.text(xpos,.965,letter,color=muted,fontsize=8,ha='center',va='top',transform=ax.transAxes)

    def save(fig,name,foot):
        fig.text(.05,.022,foot,color=muted,fontsize=9,va='center')
        tmp=dest/('.'+name+'.'+str(os.getpid()))
        fig.savefig(tmp,format='png',dpi=125,facecolor=bg,metadata={'Software':'HEAD structural QC'})
        plt.close(fig)
        tmp.replace(dest/name)
        report['figures'].append(name)

    if render:
        keys=list(shown)
        desc='Axial sections in T1 space     /     Neurological orientation     /     '+('Bias correction complete' if all(sources[k].endswith('_brain') for k in keys) else 'Interim brain extraction')
        if len(keys)==1:
            cols=['T1w','Tissue boundaries' if wmmask is not None else 'Brain mask']
        else:
            cols=keys+['Contrast overlay']
        fig,axes=canvas(cols,'Structural alignment',desc)
        if len(keys)==3:
            fused=np.stack([shown['T1w'],shown['T2w'],shown['FLAIR']],axis=-1)
            foot='Overlay channels     Red  T1w     /     Green  T2w     /     Blue  FLAIR'
        elif len(keys)==2:
            fused=np.stack([shown['T1w'],shown[keys[1]],shown[keys[1]]],axis=-1)
            foot='Overlay channels     Red  T1w     /     Cyan  '+keys[1]
        else:
            fused=shown['T1w']
            foot='Axial voxel indices after RAS reorientation'
        for row,z in enumerate(slices):
            for j,key in enumerate(cols):
                ax=axes[row,j]
                panel(ax,shown.get(key,fused),row,j)
                trace=(len(keys)>1 and key in keys) or (len(keys)==1 and j==1)
                if trace and wmmask is not None and wmmask[:,:,z].any():
                    ax.contour((wmmask[:,:,z]&core[:,:,z]).T.astype(float),[.5],colors=[teal],
                               linewidths=.38,alpha=.89,origin=None)
                if len(keys)==1 and j==1:
                    ax.contour(core[:,:,z].T.astype(float),[.5],colors=[amber],linewidths=.75)
                if key=='FLAIR' and wmh is not None and wmh[:,:,z].any():
                    ax.contour((wmh[:,:,z]&core[:,:,z]).T.astype(float),[.5],colors=[amber],linewidths=.8)
        if wmmask is not None:
            foot+='     |     Mint  T1 white matter'
        if len(keys)==1:
            foot+='     |     Amber  brain mask'
        elif wmh is not None and 'FLAIR' in keys:
            foot+='     |     Amber  WMH mask'
        save(fig,'struct_anat.png',foot)
        # FS white and pial vertices are in tkregister RAS. Convert through orig.mgz.
        lines=defaultdict(list)
        if (fs/'mri/orig.mgz').is_file():
            try:
                orig=nb.load(fs/'mri/orig.mgz')
                affine=np.linalg.inv(ref.affine)@orig.affine@np.linalg.inv(orig.header.get_vox2ras_tkr())
                for hemi in ['lh','rh']:
                    for layer in ['white','pial']:
                        source=fs/'surf'/(hemi+'.'+layer)
                        if not source.is_file():
                            continue
                        try:
                            pts,faces=nb.freesurfer.io.read_geometry(str(source))
                            verts=nb.affines.apply_affine(affine,pts)
                            if not np.isfinite(verts).all():
                                raise ValueError
                            idx=np.rint(verts).astype(int)
                            valid=np.all((idx>=0)&(idx<np.array(ref.shape)),axis=1)
                            contained=int(core[tuple(idx[valid].T)].sum())
                            report['freesurfer'][hemi+'_'+layer]=dict(vertices=int(len(pts)),faces=int(len(faces)),
                                within_brain_fraction=finite(contained/len(pts)))
                            for row,z in enumerate(slices):
                                seg=plane_segments(verts,faces,z)
                                if len(seg):
                                    lines[row,layer].append(seg)
                        except Exception as exc:
                            warns.append('Surface unreadable '+hemi+' '+layer+' '+type(exc).__name__)
            except Exception as exc:
                warns.append('FreeSurfer reference unavailable '+type(exc).__name__)
        if lines:
            cols=['T1w','FLAIR'] if 'FLAIR' in shown else ['T1w','T1w reference']
            fig,axes=canvas(cols,'Cortical boundaries','Mint  White surface     /     Amber  Pial surface')
            for row,z in enumerate(slices):
                for j,key in enumerate(cols):
                    ax=axes[row,j]
                    panel(ax,shown.get(key,shown['T1w']),row,j)
                    if key=='T1w reference':
                        continue
                    for layer,color in [('white',teal),('pial',amber)]:
                        if lines[row,layer]:
                            ax.add_collection(LineCollection(np.concatenate(lines[row,layer]),colors=color,linewidths=.58))
            state='Completed' if report['freesurfer']['recon_all_done'] else 'Interim'
            save(fig,'struct_surface.png',state+' FreeSurfer reconstruction    /    Available contours only')
    report['status']='partial' if pending else 'complete'
    if warns:
        report['status']='review'
    finish()


if __name__=='__main__':
    os.umask(0o077)
    main()
