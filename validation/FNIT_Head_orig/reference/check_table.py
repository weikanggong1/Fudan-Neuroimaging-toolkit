"""Independent audit of the single-session HEAD IDs, order, units and consistency."""
from reference_config import private_file, field_number
from pathlib import Path
import argparse, csv, json, hashlib, math

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from finish_mni import view
import rest_rows

def check(out,tools=None):
    with view(out) as readable:return _check(readable,tools)

def _check(out,tools=None):
    d=out/'idp'
    summary=json.loads((d/'coverage.json').read_text())
    reasons=json.loads((d/'audit.json').read_text())
    p=d/summary['table']
    def require(condition,error):
        if not condition:raise ValueError(error)
    require(hashlib.sha256(p.read_bytes()).hexdigest()==summary['sha256'],'Table changed')
    with private_file('fields.tsv').open(encoding='utf8') as f:
        fields={r['field']:r for r in csv.DictReader(f,delimiter='\t') if r['kind']=='scalar'}
    with p.open(encoding='utf8') as f:
        rows=list(csv.reader(f))
    require(rows.pop(0)==['UKB field id','IDP name','Value'],'header')
    require(len(rows)==summary['schema']==8890 and len(fields)==2299,'schema length')
    require(all(len(row)==3 and (math.isfinite(float(row[2])) or row[2]=='nan') for row in rows),'CSV format')
    require(len({(k,label) for k,label,s in rows})==len(rows),'duplicated field and IDP name')
    edges=rows[len(fields):]
    rows=rows[:len(fields)]
    bulk=json.loads((d/'networks.json').read_text())
    network=rest_rows.check(out,bulk,edges)
    require(network['finite_by_field']==summary['network_check']['finite_by_field'],'network coverage')
    require(network['timecourse_checked_fields']==sum(bool(v) for v in network['finite_by_field'].values()),'Missing source time series')
    require([r[0] for r in rows]==list(fields)==sorted(fields,key=int),'duplicate or reordered fields')
    values={}
    for k,label,s in rows:
        require(label==fields[k]['title'],'wrong label '+k)
        require(math.isfinite(float(s)) or s==str(float('nan')),'invalid number '+k)
        require(reasons[k]['available']==(s!='nan'),'coverage mismatch '+k)
        if s!='nan':values[int(k)]=float(s)
    n=len(values)+network['finite']
    count=len(rows)+len(edges)
    require(n==summary['available'] and count-n==summary['missing'],'invalid counts')
    checks={}
    if (out/'asl/qc.json').is_file():
        perf=json.loads((out/'asl/qc.json').read_text())
        measured=[k for k in range(field_number('flow_begin'),field_number('transit_stop')) if k in values]
        if not perf.get('quantitative'):
            require(not measured,'ASL fields without calibrated signal')
        if not perf.get('estimated_ATT'):
            require(not any(k>=field_number('transit_begin') for k in measured),'Missing multi-delay fit')
        checks['ASL_quantitative_fields']=len(measured)
    def identity(key,total,left,right,atol):
        if {total,left,right}.issubset(values):
            delta=abs(values[total]-values[left]-values[right])
            require(delta<atol,key)
            checks[key]=delta
    identity('WMH_mm3',field_number('lesion_total'),field_number('lesion_inner'),field_number('lesion_outer'),.02)
    identity('GM_WM_mm3',field_number('tissue_native'),field_number('gray_native'),field_number('white_native'),5.)
    identity('GM_WM_normalised_mm3',field_number('tissue_scaled'),field_number('gray_scaled'),field_number('white_scaled'),5.)
    if {field_number('motion_rest'),field_number('rest_relative')}.issubset(values):
        require(abs(values[field_number('rest_relative')]-values[field_number('motion_rest')])<1e-6,'mean relative motion')
    if all(k in values for k in range(field_number('rest_displacement'),field_number('chi_begin'))):
        # Compute the location of each mask voxel explicitly at every frame.
        import numpy as np
        import nibabel as nb
        f=out/'func'
        qc=json.loads((f/'qc.json').read_text())
        folder=f/qc['work_dir']/'motion.mat'
        ref=nb.load(f/'func_mask.nii.gz')
        zoom=np.array(ref.header.get_zooms()[:3],float)
        if np.linalg.det(ref.affine[:3,:3])>0:zoom[0]*=-1
        origin=(np.array(ref.shape)-1)*abs(zoom)*(zoom<0)
        x,y,z=(np.argwhere(np.asanyarray(ref.dataobj)==1)*zoom+origin).T
        def coord(i):
            mat=np.linalg.inv(np.loadtxt(folder/f'MAT_{i:04d}'))
            return [(r[0]*x+r[1]*y+r[2]*z+r[3]-origin[k])/zoom[k] for k,r in enumerate(mat[:3])]
        last=coord(0)
        spatial_xy=np.zeros(len(x))
        spatial_z=np.zeros(len(x))
        series_xy=[];series_z=[]
        for t in range(1,int(qc['n_volumes'])):
            current=coord(t)
            a,b,c=[u-v for u,v in zip(current,last)]
            last=current
            xy=np.sqrt(a*a+b*b)
            distance=abs(c)
            spatial_xy+=xy;spatial_z+=distance
            series_xy.append(xy.mean());series_z.append(distance.mean())
        def stats(v):return [np.mean(v),np.median(v),np.percentile(v,90)]
        expected=stats(series_xy)+stats(series_z)+stats(spatial_xy/t)[1:]+stats(spatial_z/t)[1:]
        err=max(abs(x-values[i]) for i,x in enumerate(expected,field_number('rest_displacement')))
        require(err<1e-9,'Per-voxel motion mismatch')
        checks['motion_voxel_max_error']=float(err)
    if any(k in values for k in range(field_number('chi_begin'),field_number('decay_extra'))):
        import numpy as np
        import nibabel as nb
        csf=json.loads((out/'gre_reg/csf_reference.json').read_text())
        from gre_idp import csf_source
        require(csf_source(out) is not None and summary.get('QSMUnits')=='ppb','Unverified QSM units')
        checks['QSMUnits']='ppb'
        off=float(csf['reference_value'])
        checks['CSF_offset']=off
        src=nb.load(out/'gre/QSM_vendor.nii.gz')
        corrected=nb.load(out/'gre_reg/QSMcsf.nii.gz')
        support=nb.load(out/'gre_reg/QSMcsfCoverage.nii.gz')
        require(src.shape==corrected.shape==support.shape and np.allclose(src.affine,corrected.affine),'CSF grid')
        orig=src.get_fdata(dtype=np.float32)
        cur=corrected.get_fdata(dtype=np.float32)
        valid=np.asanyarray(support.dataobj)>.5
        require(np.array_equal(valid,orig!=0) and not np.any(cur[~valid]),'CSF support')
        require(np.array_equal(cur[valid],(orig[valid].astype(np.float64)-off).astype(np.float32)),'CSF referencing error')
        del orig,cur,valid
        checks['CSF_reference_samples']=int(csf['voxel_count'])
    if all(k in values for k in range(field_number('decay_begin'),field_number('task_region_begin'))):
        import nibabel as nb
        import numpy as np
        def array(name):return np.asanyarray(nb.load(out/(name+'.nii.gz')).dataobj)
        labels=array('anat/first/T1_first_all_fast_firstseg')
        valid=array('gre_reg/valid_brain_to_T1')>.5
        t=array('gre_reg/T2star_ms_to_T1')
        for k,lab in enumerate([10,49,11,50,12,51,13,52,17,53,18,54,26,58],field_number('decay_begin')):
            sample=t[(labels==lab)&valid&(t>0)]
            require(abs(float(np.median(sample))-values[k])<.0001,'T2* '+str(k))
        checks['verified_T2star_first']=14
        if all(k in values for k in range(field_number('chi_begin'),field_number('chi_extra'))):
            from scipy.ndimage import minimum_filter, binary_fill_holes, binary_closing
            q=array('gre_reg/QSMcsf_to_T1')
            covered=(array('gre_reg/QSMcsfCoverage_to_T1')>.5)&(array('anat/T1_mask')>0)
            for k,lab in enumerate([10,49,11,50,12,51,13,52,17,53,18,54,26,58],field_number('chi_begin')):
                mask=minimum_filter((labels==lab).astype('u1'),size=(3,3,1),mode='constant')>0
                require(abs(float(np.median(q[mask&covered]))-values[k])<.0001,'QSM '+str(k))
            checks['verified_QSM_first']=14
    if tools and all(k in values for k in range(field_number('chi_extra'),field_number('lesion_inner'))):
        import numpy as np
        import nibabel as nb
        from scipy.ndimage import binary_fill_holes,binary_closing
        def get(name):
            return np.asanyarray(nb.load(out/'gre_reg'/(name+'_to_MNI1.nii.gz')).dataobj)
        qsm=get('QSMcsf')
        tstar=get('T2star_ms')
        brain=get('valid_brain')>.5
        covered=get('QSMcsfCoverage')>.5
        for i,side in enumerate(['Left','Right']):
            roi=np.asanyarray(nb.load(tools/'idp/gre'/('SN_mask_'+side+'.nii.gz')).dataobj)>0
            for data,valid,k in [(qsm,covered,field_number('chi_extra')),(tstar,brain&(tstar>0),field_number('decay_extra'))]:
                med=float(np.percentile(data[roi&valid].astype('f8'),50))
                require(abs(med-values[k+i])<.0001,'SN '+str(k+i))
        checks['verified_SN']=4
    bulk=json.loads((d/'networks.json').read_text())
    for k,item in bulk.items():
        if item.get('path'):
            require((d/item['path']).stat().st_size>0,'missing network '+k)
    audit=dict(table=summary['table'],sha256=summary['sha256'],rows=count,finite=n,scalar_finite=len(values),network=network,
               nan=count-n,networks=sum(bool(x.get('path')) for x in bulk.values()),checks=checks)
    print(json.dumps(audit,ensure_ascii=False))
    return audit
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    print('Independent validation')
    parser.add_argument('--tools',type=Path)
    args=parser.parse_args()
    check(args.out.resolve(),args.tools)
