"""Plot central, masked brain slices and corresponding medians from a validated HEAD table."""
from reference_config import field_number
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
import csv, json, argparse, hashlib
import numpy as np
import nibabel as nb

def medians(out):
    """Read only scalar regional rows. Network fields can repeat across the CSV."""
    tab=out/'idp'
    summary=json.loads((tab/'coverage.json').read_text(encoding='utf8'))
    table=tab/summary['table']
    if summary.get('sha256') and hashlib.sha256(table.read_bytes()).hexdigest()!=summary['sha256']:
        raise ValueError('Regional IDP table checksum mismatch')
    wanted=set(range(field_number('chi_begin'),field_number('lesion_inner')))|set(range(field_number('decay_begin'),field_number('task_region_begin')))
    values={}
    with table.open(encoding='utf-8-sig',newline='') as f:
        rows=csv.DictReader(f)
        if rows.fieldnames!=['UKB field id','IDP name','Value']:
            raise ValueError('Expected the three-column HEAD IDP CSV')
        for row in rows:
            key=int(row['UKB field id'])
            if key not in wanted:continue
            value=float(row['Value'])
            if key in values or np.isinf(value):
                raise ValueError('Duplicate or invalid regional field '+str(key))
            values[key]=value
    if values.keys()!=wanted:
        raise ValueError('Missing regional fields '+str(sorted(wanted-values.keys())))
    return values


def plot(out,qc):
    qc.mkdir(exist_ok=True,parents=True)
    v=medians(out)
    qsm=out/'gre_reg/QSMcsf_to_T1.nii.gz'
    qsm_title='QSM'
    if qsm.is_file():
        record=json.loads((out/'gre_reg/csf_reference.json').read_text(encoding='utf8'))
        offset=float(record['reference_value'])
        if not np.isfinite(offset):
            raise ValueError('Invalid ventricular CSF reference')
        if record.get('units')=='ppb' and record.get('physical_units_confirmed') is True:
            qsm_title='QSM (ppb)'
            qsm_note=(f'QSM in ppb after subtraction of the ventricular CSF reference ({offset:.6g} ppb). '
                      'Original polarity retained. Physical sign not independently verified.')
        else:
            qsm_note='Archived QSM with unverified units and polarity.'
    else:
        if any(np.isfinite(v[k]) for k in range(field_number('chi_begin'),field_number('decay_extra'))):
            raise ValueError('QSM medians present without a CSF-referenced T1-space image')
        qsm_note='CSF-referenced QSM unavailable for this visit.'
    echoes=json.loads((out/'gre/susceptibility.json').read_text())['echoes']
    field=float(echoes[0]['field_T'])
    ref=nb.as_closest_canonical(nb.load(out/'anat/T1_brain.nii.gz'))
    def read(file):
        n=nb.as_closest_canonical(nb.load(out/(file+'.nii.gz')))
        if not (np.allclose(n.affine,ref.affine,atol=.001) and n.shape==ref.shape and nb.aff2axcodes(n.affine)==('R','A','S')):
            raise ValueError(file)
        return n.get_fdata(dtype=np.float32)
    m=read('anat/T1_mask')>.5
    def limits(axis):
        pos=np.flatnonzero(m.any(axis=tuple(i for i in range(3) if i!=axis)))
        return max(0,int(pos.min())-4),min(m.shape[axis]-1,int(pos.max())+4)
    xlim,ylim=limits(0),limits(1)
    lab=read('anat/first/T1_first_all_fast_firstseg')
    names=['Thalamus','Caudate','Putamen','Pallidum','Hippocampus','Amygdala','Accumbens','Substantia nigra']
    ids=[(10,49),(11,50),(12,51),(13,52),(17,53),(18,54),(26,58)]
    colors=['#45efe0','#ffaa79','#99e17c','#f6d254','#88aaff','#ed8fc5','#eaeeff']
    z0=int(np.argmax(np.isin(lab,[13,52]).sum(axis=(0,1))))
    z1=int(np.argmax(np.isin(lab,[17,53]).sum(axis=(0,1))))
    z2=int(np.argmax(np.isin(lab,[10,49]).sum(axis=(0,1))))
    zlist=sorted([z0,z1,z2])
    if len(set(zlist))!=3:zlist=np.clip([z0-10,z0,z0+10],0,m.shape[2]-1)
    fg='#f4f8fa';bg='#0d1825';muted='#96b3c8'
    fig=plt.figure(figsize=(13,9.3),facecolor=bg)
    def text(x,y,s,sz=10,c=fg,**kw):fig.text(x,y,s,color=c,size=sz,**kw)
    text(.035,.946,'Susceptibility imaging',22,weight='bold')
    text(.035,.907,f'HEAD   /   {field:g} T   /   {len(echoes)} echoes     •     T1 space     •     Axial slices, neurological orientation     •     L on image left',11,muted)
    cols=[('T1w','anat/T1_brain','gray',None),('SWI','gre_reg/SWI_vendor_to_T1','gray',None),
          ('R2*  /  s⁻¹','gre_reg/R2star_Hz_to_T1','magma',(0,75)),('T2*  /  ms','gre_reg/T2star_ms_to_T1','viridis',(0,70)),
          (qsm_title,'gre_reg/QSMcsf_to_T1','gray',None)]
    for j,(title,file,cm,bounds) in enumerate(cols):
        if not (out/(file+'.nii.gz')).is_file():continue
        data=read(file)
        if bounds is None:
            # A measured QSM value can be zero after CSF referencing.
            samples=data[m] if j==4 else data[m & (data!=0)]
            if not samples.size:continue
            bounds=np.percentile(samples,[.5,99.5 if j==4 else 99.9])
        for i,k in enumerate(zlist):
            ax=fig.add_axes([.033+j*.125,.649-i*.186,.12,.174],facecolor=bg)
            sl=np.where(m[:,:,k],data[:,:,k],np.nan).T
            ax.imshow(sl,cmap=cm,origin='lower',vmin=bounds[0],vmax=bounds[1],interpolation='bilinear')
            if j in (0,3,4):
                for labels,c in zip(ids,colors):
                    b=np.isin(lab[:,:,k],labels)
                    if b.any():ax.contour(b.T,[.5],colors=c,linewidths=.56)
            ax.set_xlim(*xlim);ax.set_ylim(*ylim);ax.set_axis_off()
            if i==0:ax.set_title(title,color=fg,size=9.7,pad=7)
            if j==0:ax.text(-.05,.5,'z = '+str(k),ha='right',va='center',rotation=90,color=muted,size=8,transform=ax.transAxes)
    text(.686,.845,'Regional medians',15,weight='bold')
    text(.84,.8,qsm_title,11,colors[0],weight='bold',ha='center')
    text(.93,.8,'T2* (ms)',11,colors[0],weight='bold',ha='center')
    for x,s in zip([.815,.861,.907,.953],['L','R','L','R']):text(x,.764,s,9,muted,ha='center')
    for i,name in enumerate(names):
        y=.71-.055*i
        text(.687,y,name,9.2,colors[i] if i<7 else fg)
        indices=[field_number('chi_begin')+i*2,field_number('chi_partner')+i*2]+([field_number('decay_begin')+i*2,field_number('decay_partner')+i*2] if i<7 else [field_number('decay_extra'),field_number('decay_extra_partner')])
        for x,k in zip([.815,.861,.907,.953],indices):
            text(x,y,f'{v[k]:.3g}' if np.isfinite(v[k]) else 'NA',8.9,ha='center',family='monospace')
    for y in [.883,.743,.287,.226]:
        xmin=.686 if y in [.743,.287] else .035
        fig.add_artist(Line2D([xmin,.97],[y,y],color='#2f4558',lw=.85,transform=fig.transFigure))
    text(.035,.165,'Region definitions',11,weight='bold')
    text(.035,.122,'Colours mark FIRST structures on T1w, T2* and QSM. QSM medians use one in-plane erosion of each FIRST label.',10,muted)
    text(.035,.085,'Substantia nigra medians use the Oxford 1 mm MNI masks. They are measured separately from the T1-space overlays.',10,muted)
    text(.035,.048,qsm_note,10,muted)
    fig.savefig(qc/'regional_medians.png',dpi=140)
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['out','qc']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    plot(a.out,a.qc)
