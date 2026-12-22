#!/usr/bin/env python3
"""Read-only HEAD diffusion QA. Run after any subset of the diffusion stages.

python dwi_qc.py --out /absolute/derivatives/sub-ID/ses-01 --qc /absolute/qc/sub-ID/ses-01
Input paths and participant identifiers are omitted from reports. Work-in-progress
files can be incomplete; a missing result is never interpreted as a zero.
"""
import argparse
import csv
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
import nibabel as nb
import numpy as np
from scipy import ndimage as ndi


def describe(x):
    x = np.asarray(x)
    ok = np.isfinite(x)
    vals = x[ok].astype(np.float64)
    d = dict(n=int(x.size), nonfinite=int((~ok).sum()))
    if len(vals):
        d.update(zip(('min', 'p05', 'median', 'p95', 'max'),
                     np.percentile(vals, (0, 5, 50, 95, 100)).tolist()))
        d.update(mean=float(vals.mean()), sd=float(vals.std()), zero=int((vals == 0).sum()))
    return d


def finite_number(x):
    try:
        x = float(x)
        if math.isfinite(x):
            return x
    except (TypeError, ValueError):
        pass
    return None


def compare(a, b):
    good = np.isfinite(a) & np.isfinite(b)
    a, b = a[good].astype(float), b[good].astype(float)
    if a.size < 2 or not min(a.std(), b.std()) > 0:
        return dict(n=int(a.size))
    # Median-normalized intensities reduce the influence of a global gain change.
    d = dict(n=int(a.size), pearson_r=float(np.corrcoef(a, b)[0, 1]))
    if min(np.median(a), np.median(b)) > 0:
        d['median_normalized_rmse'] = float(np.mean((a/np.median(a)-b/np.median(b))**2)**.5)
    return d


class Audit:
    def __init__(self, root, out):
        self.root, self.out = root, out
        self.d = root/'dwi'
        self.single=False
        self.paired=self.tractography=True
        if (self.d/'inputs.json').is_file():
            from dwi_inputs import acquisition_from_output
            self.single=acquisition_from_output(root)=='DTI64'
            inputs=json.loads((self.d/'inputs.json').read_text())
            self.paired=inputs.get('topup',True)
            self.tractography=inputs.get('fit_tractography',True)
        self.warnings = []
        self.report = {'warnings': self.warnings, 'stages': {},
                       'scope': 'Presence and numerical QC of available outputs. No clinical thresholds.'}
        self.panels = []
        self.native = self.atlas = self.brain = None
        self.bvals = self.motion = self.ol = None
        self.trace = []
        self.tract_rows = []

    def warn(self, msg):
        if msg not in self.warnings:
            self.warnings.append(msg)

    def note(self, name, files):
        present = [k for k, file in files.items() if file.is_file() and file.stat().st_size]
        self.report['stages'][name] = {
            'files_present': len(present), 'files_expected': len(files),
            'missing': [key for key in files if key not in present],
            'state': 'available' if len(files) == len(present) else ('partial' if present else 'absent')}

    def read(self, p, ref=None, ndim=(3,), header=False):
        if not p.is_file():
            return None
        try:
            im = nb.load(str(p))
            if len(im.shape) not in ndim:
                raise ValueError('dimensions')
            if (not np.isfinite(im.affine).all() or abs(np.linalg.det(im.affine[:3, :3])) < 1.e-6
                    or (ref is not None and (im.shape[:3] != ref.shape[:3]
                         or not np.allclose(im.affine, ref.affine, atol=.002, rtol=0)))):
                self.warn(p.name + ': incompatible geometry')
                return None
            return im if header else im.get_fdata(dtype=np.float32, caching='unchanged')
        except Exception as exc:
            self.warn(p.name + ': unreadable or incomplete (' + type(exc).__name__ + ')')
            return None

    def numbers(self, p, skip_header=False):
        if not p.is_file():
            return None
        try:
            lines = p.read_text().strip().splitlines()
            if skip_header and lines and not re.match(r'^\s*[+\-.\d]', lines[0]):
                lines = lines[1:]
            a = np.loadtxt(lines, ndmin=2)
            if not a.size or not np.isfinite(a).all():
                raise ValueError()
            return a
        except Exception:
            self.warn(p.name + ': invalid numerical table or write in progress')
            return None

    def snapshot(self):
        d, r = self.d, self.root
        for stage, folder, names in [
            ('topup', d, ['b0pair', 'topup_corrected', 'topup_hz', 'topup_ref', 'brain_mask']),
            ('eddy', d, ['data', 'b0_corrected']),
            ('dti', d, ['dti_'+k for k in ('FA','MD','AD','RD','L2','L3','sse')]),
            ('noddi',r/'noddi',['ICVF','OD','ISOVF']),
            ('tbss',r/'tbss',['skeleton','support','FA_to_MNI_warp','MNI_to_FA_warp'] +
              [k+'_skeletonised' for k in ('FA','MD','AD','RD','L2','L3','ICVF','ISOVF','OD')])]:
            if stage=='topup' and not self.paired:
                self.report['stages'][stage]=dict(state='not_applicable',reason='No matched reverse b0. EDDY only.')
                continue
            if self.single and stage=='noddi':
                self.report['stages']['noddi']=dict(state='not_applicable',reason='Single-shell DTI')
                continue
            if self.single and stage=='tbss':
                names=[v for v in names if not v.startswith(('ICVF_','ISOVF_','OD_'))]
            files = {n: folder/(n+'.nii.gz') for n in names}
            if stage == 'eddy':
                files.update({n:d/n for n in ['eddy.eddy_rotated_bvecs','eddy.eddy_parameters',
                                               'eddy.eddy_movement_rms','eddy.eddy_outlier_map']})
            if stage == 'noddi':
                files['model.json'] = folder/'model.json'
            self.note(stage, files)
        bp = r/'bedpost/input.bedpostX'
        self.note('bedpost', {k+str(i):bp/('merged_'+k+str(i)+'samples.nii.gz')
                              for k in ['f','th','ph'] for i in (1,2,3)})
        anat = r/'autoptx'
        self.note('autoptx', {k:anat/k/'tractsNorm.nii.gz' for k in
                  ('ptr_r ptr_l ifo_r ifo_l ar_r ar_l mcp str_r str_l fmi fma slf_r slf_l '
                   'cgc_r cgc_l ilf_r ilf_l cgh_r cgh_l atr_r atr_l cst_r cst_l unc_r unc_l ml_r ml_l').split()})
        if not self.tractography:
            for stage in ('bedpost','autoptx'):
                self.report['stages'][stage]=dict(state='not_applicable',reason='Tractography disabled')
        b = self.numbers(d/'bvals')
        if b is not None:
            self.bvals = b.ravel()
            self.report['bvalues_s_mm2'] = dict(Counter(str(float(x)) for x in self.bvals))
        m = self.read(d/'brain_mask.nii.gz', header=True)
        if m is not None:
            values = self.read(d/'brain_mask.nii.gz', m)
            if values is not None:
                if not np.all(np.isin(values, (0,1))):
                    self.warn('brain_mask: nonbinary values')
                mask = np.isfinite(values) & (values > .5)
                count = int(mask.sum())
                if count:
                    self.brain, self.native = mask, m
                    labels, n = ndi.label(mask)
                    edge = np.ones_like(mask)
                    edge[1:-1,1:-1,1:-1] = False
                    self.report['brain_mask'] = dict(shape=list(mask.shape),
                        spacing_mm=nb.affines.voxel_sizes(m.affine).tolist(), n_voxels=count,
                        volume_ml=float(abs(np.linalg.det(m.affine[:3,:3]))*count/1000),
                        components=int(n), largest_component_fraction=float(np.bincount(labels.ravel())[1:].max()/count),
                        edge_voxels=int(mask[edge].sum()))
                else:
                    self.warn('Empty diffusion mask; hidden native images')

    def panel(self, title, vol, mask, ref, palette='gray', vmax=None, overlay=None):
        if vol is None or mask is None or ref is None or not mask.any():
            return
        # No unmasked head image enters the plotting layer.
        orientation = nb.orientations.io_orientation(ref.affine)
        def canonical(x):
            return nb.orientations.apply_orientation(np.where(mask & np.isfinite(x),x,0),orientation)
        a = canonical(vol)
        m = nb.orientations.apply_orientation(mask, orientation)
        extra = canonical(overlay) if overlay is not None else None
        box = ndi.find_objects(m.astype(np.uint8))[0]
        lo = [max(0,k.start-2) for k in box]
        hi = [min(a.shape[i],k.stop+2) for i,k in enumerate(box)]
        zs = [round(lo[2]+(hi[2]-lo[2]-1)*p) for p in (.33,.49,.66)]
        def slices(x):
            return np.concatenate([np.rot90(x[lo[0]:hi[0],lo[1]:hi[1],z]) for z in zs],axis=1)
        if vmax is None:
            values = np.abs(a[m])
            vmax = max(1e-8, float(np.percentile(values,99.5)))
        aspect = nb.affines.voxel_sizes(ref.affine)[np.argsort(orientation[:,0])]
        self.panels.append((title,slices(a),palette,vmax,float(aspect[1]/aspect[0]),
                            slices(extra) if extra is not None else None))

    def topup(self):
        if not self.paired:return
        d = self.d
        acqp = self.numbers(d/'acqparams.txt')
        report = self.report['topup'] = {}
        if acqp is not None and acqp.shape[1]==4:
            report['acqparams'] = acqp.tolist()
        if self.brain is None:
            return
        m, ref = self.brain, self.native
        hz = self.read(d/'topup_hz.nii.gz',ref)
        if hz is not None:
            report['field_Hz'] = describe(hz[m])
            self.panel('TOPUP field (Hz)',hz,m,ref,'coolwarm')
        for key in ('b0pair','topup_corrected'):
            im = self.read(d/(key+'.nii.gz'),ref,(4,))
            if im is None:
                continue
            vals = im[m]
            z = report[key] = {'n_volumes':im.shape[-1], 'brain_mean_by_volume':
                              [finite_number(v) for v in np.mean(vals,axis=0)]}
            if acqp is not None and acqp.shape == (im.shape[-1],4):
                pe = acqp[:,:3]
                main = (pe==pe[0]).all(axis=1)
                rev = (pe==-pe[0]).all(axis=1)
                if main.any() and rev.any():
                    z['opposite_pe'] = compare(vals[:,main].mean(1),vals[:,rev].mean(1))
                    z['main_reverse_counts'] = [int(main.sum()),int(rev.sum())]
                    if key=='topup_corrected':
                        self.panel('TOPUP corrected b0',im.mean(-1),m,ref)
                else:
                    self.warn('No opposite PE pair in TOPUP table')
            elif acqp is not None:
                self.warn(key+': acquisition table row count mismatch')
        a = report.get('b0pair',{}).get('opposite_pe',{}).get('pearson_r')
        b = report.get('topup_corrected',{}).get('opposite_pe',{}).get('pearson_r')
        if a is not None and b is not None and b < a:
            self.warn('TOPUP: lower within-mask opposite PE correlation after correction; inspect')

    def eddy(self):
        d = self.d
        report = self.report['eddy'] = {}
        n = len(self.bvals) if self.bvals is not None else None
        im = self.read(d/'data.nii.gz',self.native,(4,),True)
        if im is not None:
            report['data_shape'] = list(im.shape)
            if n and n!=im.shape[3]:
                self.warn('EDDY: gradient count and diffusion volumes differ')
            if n is None:
                n=im.shape[3]
        rotations = self.numbers(d/'eddy.eddy_rotated_bvecs')
        if rotations is not None and self.bvals is not None:
            if rotations.shape!=(3,n):
                self.warn('EDDY: rotated b-vector table has unexpected dimensions')
            else:
                nonzero = self.bvals>50
                norms = np.linalg.norm(rotations,axis=0)
                report['gradient_norm_errors_gt_0.02']=int(np.sum(np.abs(norms-nonzero)>.02))
                if report['gradient_norm_errors_gt_0.02']:
                    self.warn('EDDY: check rotated vector normalization')
        parameter = self.numbers(d/'eddy.eddy_parameters')
        rms = self.numbers(d/'eddy.eddy_movement_rms')
        ol = self.numbers(d/'eddy.eddy_outlier_map',skip_header=True)
        if n is None:
            n = next((x.shape[0] for x in [parameter,rms,ol] if x is not None),0)
        self.trace=[{'index0':i,'bvalue':(float(self.bvals[i]) if self.bvals is not None else None)} for i in range(n)]
        def column(k,arr):
            report[k]=describe(arr)
            for rec,value in zip(self.trace,arr):
                rec[k] = finite_number(value)
        if parameter is not None:
            if parameter.shape[0]!=n or parameter.shape[1]<6:
                self.warn('EDDY: invalid movement parameter shape')
            else:
                column('translation_norm_mm',np.linalg.norm(parameter[:,:3],axis=1))
                column('rotation_norm_deg',np.rad2deg(np.linalg.norm(parameter[:,3:6],axis=1)))
        if rms is not None:
            if rms.shape[0]!=n or rms.shape[1]<2:
                self.warn('EDDY: invalid movement RMS table')
            else:
                self.motion = rms[:,:2]
                column('absolute_rms_mm',rms[:,0])
                column('relative_rms_mm',rms[:,1])
                if n>1:
                    report['relative_rms_mm_excluding_first'] = describe(rms[1:,1])
        if ol is not None:
            if ol.shape[0]!=n or (self.native is not None and ol.shape[1]!=self.native.shape[2]):
                self.warn('EDDY: incomplete or mismatched outlier map')
            elif not np.isin(ol,(0,1)).all():
                self.warn('EDDY: outlier map is not binary')
            else:
                self.ol = ol
                column('outlier_slices',ol.sum(axis=1))
                report['outliers'] = dict(n_slices_flagged=int(ol.sum()),n_volume_slices=ol.size,
                     fraction=float(ol.mean()), volumes_affected=int((ol.sum(axis=1)>0).sum()),n_volumes=n,
                     maximum_flagged_volumes_at_one_slice=int(ol.sum(axis=0).max()))
                if self.bvals is not None:
                    shells=np.rint(self.bvals/100)*100
                    report['outliers']['by_shell']= {str(int(v)):dict(flagged=int(ol[shells==v].sum()),
                        n_volume_slices=ol[shells==v].size) for v in np.unique(shells)}
        if self.brain is not None:
            b0=self.read(d/'b0_corrected.nii.gz',self.native)
            if b0 is not None:
                report['corrected_b0']=describe(b0[self.brain])
                self.panel('EDDY b0',b0,self.brain,self.native)

    def native_maps(self):
        if self.brain is None:
            return
        m=self.brain
        for folder,stem,keys in [('dwi','dti_',('FA','MD','AD','RD','L2','L3','sse')),
                                 ('noddi','',('ICVF','ISOVF','OD'))]:
            if self.single and folder=='noddi':continue
            outcome = self.report['dti' if folder=='dwi' else folder] = {}
            for k in keys:
                a = self.read(self.root/folder/(stem+k+'.nii.gz'),self.native)
                if a is None:
                    continue
                v=a[m]
                z=outcome[k]=describe(v)
                z['negative_count']=int((v<0).sum())
                if k in ('FA','ICVF','ISOVF','OD'):
                    z['above_one_count']=int((v>1.00001).sum())
                    if z['above_one_count'] or z['negative_count']:
                        self.warn(k+': native values outside [0,1]')
                if z['nonfinite'] or z.get('zero')==z['n']:
                    self.warn(k+': native values all zero or nonfinite values present')
                if k in ('FA','ICVF','ISOVF','OD'):
                    self.panel('ODI' if k=='OD' else k,a,m,self.native,'viridis',1.)
                if k=='MD':
                    self.panel('MD (10^-3 mm^2/s)',a*1000,m,self.native,'magma',2.5)
        b=self.numbers(self.d/'tensor.bval')
        if b is not None:
            self.report['tensor_bvalues']=dict(Counter(str(float(x)) for x in b.ravel()))
            if np.max(b)>1500:
                self.warn('High-b volumes in single-shell tensor fit')

    def tbss(self):
        folder = self.root/'tbss'
        maskfile = folder/'skeleton.nii.gz'
        ref = self.read(maskfile,header=True)
        if ref is None:
            return
        x = self.read(maskfile,ref)
        if x is None:
            return
        skel = x>.5
        self.atlas = ref
        record=self.report['tbss']=dict(skeleton_voxels=int(skel.sum()),maps={})
        if not skel.any():
            self.warn('Empty TBSS skeleton')
            return
        support=self.read(folder/'support.nii.gz',ref)
        if support is not None:
            record['outside_support']=int(np.sum(skel & (support<=0)))
        for k in ('FA','MD','AD','RD','L2','L3','ICVF','ISOVF','OD'):
            s=self.read(folder/(k+'_skeletonised.nii.gz'),ref)
            if s is None:
                continue
            result=record['maps'][k]=describe(s[skel])
            if k in ('FA','ICVF','ISOVF','OD'):
                result['outside_0_1']=int(np.sum(((s<0)|(s>1.00001))&skel))
            values=self.numbers(folder/('JHU_'+k+'.txt'))
            if values is not None:
                result['JHU_nonzero_means']=describe(values.ravel())
                if values.size!=48 or np.any(values==0):
                    self.warn(k+': JHU summary has missing, extra, or zero-mean regions')
        fa=self.read(folder/'FA_MNI.nii.gz',ref)
        if fa is not None and support is not None:
            self.panel('FA + fixed skeleton',fa,support>0,ref,'gray',1.,skel)

    def tracts(self):
        if not self.tractography:return
        base=self.root/'autoptx'
        if not base.is_dir():
            return
        record = self.report['autoptx'] = {}
        table={}
        tsv=base/'tracts.tsv'
        if tsv.is_file():
            with tsv.open() as f:
                for row in csv.DictReader(f,delimiter='\t'):
                    key=row.get('tract')
                    if key in table:
                        self.warn('AutoPtx: duplicate row '+str(key))
                    table[key]=row
        left_right={}
        summary = None
        for path in sorted(base.glob('*/tractsNorm.nii.gz')):
            tract=path.parent.name
            flags=[]
            x=self.read(path,self.atlas)
            if x is None:
                self.warn(tract+': unavailable normalized tract image')
                continue
            good=np.isfinite(x) & (x>0)
            n=int(good.sum())
            if not n or not np.isfinite(x).all() or np.any(x<0):
                flags.append('invalid_density')
            if self.atlas is not None and n:
                if summary is None:
                    summary=np.zeros_like(x)
                np.maximum(summary,np.where(good,x,0),out=summary)
            row=table.get(tract,{})
            way=finite_number(row.get('waytotal'))
            if way is None or way<=0:
                flags.append('no_positive_waytotal')
            components=[]
            for filename in sorted(path.parent.glob('*/waytotal')):
                w=finite_number(filename.read_text().strip())
                if w is None or w<=0:
                    flags.append('empty_direction')
                elif w is not None:
                    components.append(w)
            if way and components and not np.isclose(sum(components),way):
                flags.append('waytotal_mismatch')
            from dwi_inputs import active_maps
            from tracts import MAPS
            keys=active_maps(MAPS,'DTI64' if self.single else 'NODDI')
            scores={k:finite_number(row.get(k)) for k in keys}
            if any(v is None for v in scores.values()):
                flags.append('missing_weighted_measure')
            if any(v is not None and ((abs(v)>1.0001 if k=='MO' else v<0) or
                   (k in ('FA','ICVF','ISOVF','OD') and v>1.0001)) for k,v in scores.items()):
                flags.append('out_of_range_weighted_measure')
            item=dict(tract=tract,waytotal=way,positive_voxels=n,
                      density_sum=float(x[good].sum(dtype=float)),peak=float(x[good].max()) if n else None,
                      flags=','.join(flags),**scores)
            self.tract_rows.append(item)
            if tract.endswith(('_l','_r')) and way and way>0:
                left_right.setdefault(tract[:-2],{})[tract[-1]]=way
        ratio={key:float(v['l']/v['r']) for key,v in left_right.items() if len(v)==2}
        record.update(n_table_rows=len(table),n_readable_tracts=len(self.tract_rows),expected=27,
                      flagged=[r['tract'] for r in self.tract_rows if r['flags']],
                      lr_waytotal_ratios=ratio, review_lr_gt_5fold=[k for k,v in ratio.items() if v>5 or v<.2])
        if summary is not None and np.any(summary>0):
            self.panel('AutoPtx max density',np.log1p(summary*1000),summary>0,self.atlas,'inferno')

    def plot(self, filename):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        n=len(self.panels)
        movement=self.motion is not None or self.ol is not None
        rows=(n+1)//2
        if not (movement or n):
            return False
        height=2.25*rows+(2.25 if movement else 0)+.92
        fig=plt.figure(figsize=(11.4,height),facecolor='#0e1825')
        layout=fig.add_gridspec(rows+int(movement),2,left=.04,right=.96,top=1-.73/height,
                                bottom=.32/height,hspace=.35,wspace=.10)
        fig.text(.04,1-.29/height,'HEAD   /   Diffusion QC',color='white',size=15,weight='bold')
        fig.text(.96,1-.29/height,'NATIVE + STANDARD    ·    AXIAL    ·    RAS',ha='right',
                 color='#86dacf',size=8.5)
        for i,(title,image,palette,high,ratio,extra) in enumerate(self.panels):
            ax=fig.add_subplot(layout[i//2,i%2])
            ax.set_facecolor('#0e1825')
            low=-high if palette=='coolwarm' else 0.
            ax.imshow(image,cmap=palette,vmin=low,vmax=high,interpolation='nearest',aspect=ratio)
            if extra is not None:
                overlay=np.zeros(extra.shape+(4,),dtype='f')
                overlay[extra>0]=[.15,1.,.73,.8]
                ax.imshow(overlay,aspect=ratio,interpolation='nearest')
            ax.set_title(title,loc='left',color='white',size=10,pad=4)
            ax.set_title(f'{low:.3g} – {high:.3g}',loc='right',color='#9bb5ca',size=8,pad=4)
            ax.axis('off')
        if movement:
            ax=fig.add_subplot(layout[-1,:])
            ax.set_facecolor('#132539')
            if self.motion is not None:
                ax.plot(self.motion[:,0],lw=1.35,color='#86dacf',label='Absolute RMS (mm)')
                ax.plot(self.motion[:,1],lw=1.1,color='#e9ba74',label='Relative RMS (mm)')
                ax.set_ylim(bottom=0.)
            if self.ol is not None:
                z=ax.twinx()
                z.bar(np.arange(len(self.ol)),self.ol.sum(1),color='#f4839d',alpha=.5,label='Slices flagged')
                z.tick_params(colors='#f4839d',labelsize=8)
                z.set_ylim(0,max(1,self.ol.sum(1).max()*1.15))
                z.legend(loc='upper right',labelcolor='white',frameon=False,fontsize=8)
            ax.set_title('EDDY    /    Volume index (zero-based)',loc='left',color='white',size=10)
            if self.motion is not None:
                ax.legend(loc='upper left',frameon=False,fontsize=8,ncol=2,labelcolor='white')
            ax.tick_params(colors='#9bb5ca',labelsize=8)
            ax.grid(axis='y',alpha=.16)
        fig.savefig(filename,dpi=150,facecolor=fig.get_facecolor())
        plt.close(fig)
        return True

    def run(self):
        self.out.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.dwi_qc_',dir=self.out) as tmp:
            tmp=Path(tmp)
            os.environ.setdefault('MPLCONFIGDIR',str(tmp/'mpl'))
            for method in (self.snapshot,self.topup,self.eddy,self.native_maps,self.tbss,self.tracts):
                try:
                    method()
                except Exception as exc:
                    self.warn(method.__name__+': incomplete assessment ('+type(exc).__name__+')')
            for rows,name in [(self.trace,'dwi_motion.tsv'),(self.tract_rows,'dwi_tract_qc.tsv')]:
                if rows:
                    with (tmp/name).open('w',newline='') as fp:
                        w=csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
                        w.writeheader()
                        w.writerows(rows)
            try:
                self.plot(tmp/'dwi_qc.png')
            except Exception as exc:
                self.warn('plot: '+type(exc).__name__)
            self.report['generated_files']=sorted(p.name for p in tmp.iterdir() if p.is_file())
            for filename in self.report['generated_files']:
                os.replace(tmp/filename,self.out/filename)
            f=tmp/'dwi_qc.json'
            f.write_text(json.dumps(self.report,indent=2,allow_nan=False)+'\n')
            os.replace(f,self.out/f.name)
        print(json.dumps({'available':self.report['stages'],'warnings':self.warnings,
                          'files':self.report['generated_files']},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path,help='Existing HEAD derivative session')
    parser.add_argument('--qc',required=True,type=Path,help='Separate QA report directory')
    args=parser.parse_args()
    if not args.out.is_dir() or args.out.resolve()==args.qc.resolve():
        parser.error('Use an existing --out and a separate --qc directory')
    os.umask(0o077)
    from finish_mni import view
    with view(args.out) as readable:Audit(readable,args.qc.resolve()).run()
