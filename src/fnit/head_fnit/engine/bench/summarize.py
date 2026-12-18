"""Read-only comparison of frozen reference observations and FNIT results."""
import measurement_schema as ms
import argparse,csv,io,hashlib,json,os,math,datetime,time
from collections import Counter,defaultdict
from pathlib import Path
import torch
from export import HERE,header,read,write,sha,network_rows

def table(path,records):
    if not records:raise ValueError(str(path))
    b=io.StringIO()
    w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for row in records for k in row)),lineterminator='\n')
    w.writeheader()
    w.writerows(records)
    write(path,'\ufeff'+b.getvalue())
def scalar(folder):
    for trial in range(3):
        meta=read(folder/'coverage.json')
        file=folder/meta['table']
        blob=file.read_bytes()
        if hashlib.sha256(blob).hexdigest()==meta['sha256']:break
        time.sleep(.5)
    else:raise RuntimeError('Concurrent export')
    r=list(csv.reader(io.StringIO(blob.decode('utf-8-sig')),delimiter=',' if file.suffix=='.csv' else '\t'))
    if r[0] not in [header(),['UKB Field id','IDP的名字','具体的IDP数值']] or len(r)!=meta['schema']+1:raise ValueError('Unexpected schema')
    if len({row[0] for row in r[1:2300]})!=2299:raise ValueError('Duplicate scalar field')
    return meta,{k:(name,float(v)) for k,name,v in r[1:2300]},{(k,name):float(v) for k,name,v in r[2300:]}
def family(k,row,params):
    group=row['group']; v=int(k)
    if group in ['TBSS','AutoPtx']:return params[k]
    if ms.number(105)<=v<=ms.number(120):return 'QSM_ppb'
    if ms.number(151)<=v<=ms.number(164) or v in [ms.number(121),ms.number(122)]:return 'T2star_ms'
    if group=='FreeSurfer':
        f=row['fmrib_name']
        return f.split('_')[0]+'_'+ next((u for u in ['area','thickness','volume'] if u in f),row['units'] or 'other')
    if v in (ms.number(878),ms.number(123),ms.number(124)):return 'WMH_mm3'
    if group=='FAST':return 'GM_volume_mm3'
    if ms.number(58)<=v<=ms.number(66):return 'pre_AROMA_DSE'
    if ms.number(67)<=v<=ms.number(75):return 'clean_DSE'
    if ms.number(76)<=v<=ms.number(81) or v==ms.number(858):return 'motion_mm'
    if ms.number(95)<=v<=ms.number(104):return 'motion_vox'
    if ms.number(88)<=v<=ms.number(93):return 'motion_mm'
    return 'field_'+k
def summary(x):
    n=len(x)
    if not n:return dict(n=0)
    a,b=torch.tensor(x,device='cuda',dtype=torch.float64).T
    d=a-b
    c=a-a.mean();e=b-b.mean()
    norm=c.norm()*e.norm()
    z=(a.abs()+b.abs())
    rel=torch.where(z>0,200.*d.abs()/z,0.)
    return dict(n=n,median_abs=float(d.abs().quantile(.5)),p95_abs=float(d.abs().quantile(.95)),
                median_symmetric_pct=float(rel.quantile(.5)),fnit_mean=float(a.mean()),reference_mean=float(b.mean()),bias=float(d.mean()),
                mae=float(d.abs().mean()),rmse=float(d.square().mean().sqrt()),max_abs=float(d.abs().max()),
                r=float(c.dot(e)/norm) if n>=3 and norm>0 else None)
def compare(o,ref,dest):
    schema=sha(ms.path('fields.tsv'))
    rows={r['field']:r for r in csv.DictReader((ms.path('fields.tsv')).open(),delimiter='\t') if r['kind']=='scalar'}
    params={r['field_id']:r['parameter'] for r in csv.DictReader((ms.path('dwi_field_map.tsv')).open(),delimiter='\t')}
    m,x,nets=scalar(args.idp or o/'idp')
    if list(x)!=list(rows) or m['fields_sha256']!=schema:raise ValueError('Native table mismatch')
    if ref and (ref/'idp/coverage.json').is_file():
        t,y,base_nets=scalar(ref/'idp')
        if any(m[k]!=t[k] for k in ['subject','session','fields_sha256']):raise ValueError('Unpaired sessions')
        if list(y)!=list(rows) or any(y[k][0].split(' [HEAD ')[0]!=x[k][0] for k in rows):raise ValueError('Fields or labels mismatch')
    else:
        t={};y={};base_nets={}
    details=[];groups=defaultdict(Counter);series=defaultdict(list)
    qcsf=read(o/'gre/qsm_reference.json') if (o/'gre/qsm_reference.json').exists() else {}
    for k,row in rows.items():
        label,a=x[k];b=y.get(k,('',float('nan')))[1]
        actual=a;basis='table'
        if ms.number(125)<=int(k)<=ms.number(135):
            basis='FNIT tissue volumes with skull scaling and the corresponding reference table entries'
        if ms.number(58)<=int(k)<=ms.number(75):basis='DSE, definition and quantiles may differ'
        if ms.number(105)<=int(k)<=ms.number(120):
            if math.isfinite(a) and (qcsf.get('Units')!='ppb' or a!=qcsf['fields'][k]['after']):
                raise ValueError('Invalid FNIT QSM in ppb')
            if math.isfinite(b):
                record=ref/'gre_reg/csf_reference.json'
                if not record.is_file():record=ref/'gre/qsm_reference.json'
                if not record.is_file() or read(record).get('units')!='ppb':
                    raise ValueError('Reference QSM requires verified CSF-referenced ppb values')
                basis='CSF referenced in ppb'
        good=math.isfinite(a);ready=math.isfinite(b)
        group=row['group'];fam=family(k,row,params)
        v=int(k)
        if ms.number(126)<=v<=ms.number(135):group='SIENAX';fam='normalised_mm3' if (v-ms.number(125))%2 else 'native_mm3'
        if ms.number(136)<=v<=ms.number(150):group='FIRST';fam='native_mm3'
        if ms.number(105)<=v<=ms.number(120):group='QSM'
        if fam=='T2star_ms':group='T2star'
        if group=='FreeSurfer':
            feature=row['fmrib_name'].lower()
            if 'thick' in feature:fam='thickness'
            elif 'area' in feature:fam='area'
        unit='ppb' if fam=='QSM_ppb' else 'ms' if fam=='T2star_ms' else row['units']
        count=groups[group];count['fields']+=1;count['fnit']+=int(good);count['reference']+=int(ready);count['paired']+=int(good and ready)
        status='paired' if good and ready else ('fnit_only' if good else 'reference_only' if ready else 'neither')
        if status=='paired':series[group,fam,unit].append((a,b))
        details.append(dict(field_id=k,group=group,measure=fam,unit=unit,title=label,fnit_table_value=actual,comparison_basis=basis,fnit=a,reference=b,delta=a-b,
                       absolute_difference=abs(a-b),absolute_relative_percent=abs((a-b)/b)*100 if ready and b!=0 and good else None,status=status))
    coverage=[dict(group=g,**v) for g,v in groups.items()]
    if t and not base_nets:
        base_nets={(k,title):v for k,title,v,*_ in network_rows(ref/'idp/func_bulk')}
    if base_nets and set(nets)!=set(base_nets):raise ValueError('Network labels do not align')
    paired_net=ref_net=good_net=0
    for (fid,title),a in nets.items():
        b=base_nets.get((fid,title),float('nan'))
        ready=math.isfinite(b);good=math.isfinite(a)
        paired_net+=int(ready and good);ref_net+=int(ready);good_net+=int(good)
        group='rest_volume_network' if '[volume,' in title else 'rest_surface_network'
        method=fid+' '+title.split(' [')[0]
        units='SD' if 'amplitude' in title else 'r'
        status='paired' if ready and good else 'fnit_only' if good else 'reference_only' if ready else 'neither'
        if status=='paired':series[group,method,units].append((a,b))
        details.append(dict(field_id=fid,group=group,measure=method,unit=units,title=title,fnit_table_value=a,comparison_basis='Time-course amplitude' if units=='SD' else 'table',fnit=a,reference=b,delta=a-b,
                       absolute_difference=abs(a-b),absolute_relative_percent=None,status=status))
    for row in details:
        x,y=row['fnit'],row['reference']
        if row['status']=='paired':
            row['symmetric_difference_pct']=200.*abs(x-y)/(abs(x)+abs(y)) if x or y else 0.
    total={k:sum(v[k] for v in groups.values()) for k in ['fields','fnit','reference','paired']}
    assert m.get('scalar_available',m['available'])==total['fnit'] and total['reference']==t.get('scalar_available',t.get('available',0)-ref_net if t.get('schema')==8890 else t.get('available',0))
    table(dest/'idp_coverage.csv',coverage+[dict(group='Scalar',**total),dict(group='Networks',fields=len(nets),fnit=good_net,reference=ref_net,paired=paired_net),dict(group='All',fields=len(details),fnit=total['fnit']+good_net,reference=total['reference']+ref_net,paired=total['paired']+paired_net)])
    table(dest/'idp_pairwise.csv',details)
    measures=[dict(group=g,measure=f,units=u,**summary(pairs)) for (g,f,u),pairs in series.items()]
    if measures:table(dest/'idp_agreement.csv',measures)
    write(dest/'snapshot.json',dict(**total,network_paired=paired_net,subject=m['subject'],session=m['session'],fnit_sha=m['sha256'],
          reference_sha=t.get('sha256'),reference_time=t.get('generated'),reference_stages=t.get('complete',[]),
          dictionary_sha=schema,comparison_time=datetime.datetime.now().astimezone().isoformat(),
          definition='FNIT minus reference. Pearson r is across matched fields within a homogeneous family, not across participants.'))
    print('coverage',total,'networks',paired_net)
    for q in measures:
        if q['group'] in ('FAST','TBSS','SWI_QSM','AutoPtx') and q['n']>=3:
            print(q['group'],q['measure'],q['n'],'r',q['r'],'MAE',q['mae'])

def timing(o,ref,dest):
    def get(k):
        f=o/k
        return read(f) if f.exists() else {}
    timings=[]
    def row(name,key,fnit,scope,compare=False):
        receipt=ref/'logs'/(key+'.done.json') if ref else None
        timing=read(receipt) if receipt and receipt.is_file() else {}
        t0=timing.get('start');t1=timing.get('end')
        source='stage receipt' if t0 else ''
        sec=(datetime.datetime.fromisoformat(t1)-datetime.datetime.fromisoformat(t0)).total_seconds() if t1 and t0 else None
        ratio=sec/fnit if compare and sec and fnit else None
        timings.append(dict(stage=name,fnit_seconds=fnit,reference_seconds=sec,wall_time_ratio_ref_over_fnit=ratio,
             reference_start=t0,reference_end=t1,source=source,scope=scope))
    def seconds(k):return get(k).get('seconds')
    def sumok(*x):return sum(x) if all(a is not None for a in x) else None
    a=get('anat/qc.json').get('steps',{})
    f=get('anat/alignment_qc.json')
    row('structure','anat',sumok(max((x['elapsed_s'] for x in a.values()),default=None),f.get('seconds_total')),'FNIT includes T1/T2/FLAIR and alignment QC. Reference also includes SIENAX and FIRST.')
    row('BIANCA','bianca',get('anat/bianca_qc.json').get('seconds_total'),'Mask and 40-neighbour classification. Different mask and resampling.',True)
    row('reconstruction','freesurfer',get('anat/mesh_qc.json').get('total_seconds'),'T1 reconstruction with FLAIR refinement when present')
    row('subregions','fs_extra',get('anat/subregions_qc.json').get('seconds_total'),'Native GEMS vs FreeSurfer extra stages')
    row('GRE fit','gre',seconds('gre/fit_qc.json'),'Multiecho fit with scanner maps. Reference may include phase checks.',True)
    row('QSM CSF','qsm_csf',seconds('gre/qsm_reference.json'),'CSF model, normalized images, MNI grid, and 16 regional medians.')
    row('GRE alignment','gre_reg',seconds('gre/regions_qc.json'),'Includes registration, sampling, regional measurements; reference includes wall-clock queue and registration.')
    diff={k:seconds('dwi/'+k+'.done.json') for k in ('topup','eddy','dtifit','alignment','noddi','tbss','bedpost','autoptx')}
    row('TOPUP + EDDY + DTI','dwi',sumok(diff['topup'],diff['eddy'],diff['dtifit']),'Per-step GPU sum vs reference CPU stage, different b0 usage.',True)
    for k in ['noddi','tbss','bedpost','autoptx']:
        row(k,k,diff[k],'Single-shell omits NODDI. Algorithm, hardware and protocol differences apply.',True)
    row('BOLD volume','bold',sumok(seconds('func/motion_qc.json'),seconds('func/volume_qc.json')),'Motion and volume through ICA-AROMA. Reference stages may include delay or extra QC.',True)
    asl_times=[seconds('perf/'+step+'_time.json') for step in ('register','fit','regions')]
    row('ASL','asl',sumok(*asl_times),'Motion if pairs exist, M0, T1, model or scanner maps, MNI and ROIs. Reference may end at difference images.')
    row('ASL reference registration','asl_reg',None,'Additional reference time for mapping the ASL reference to T1.')
    row('Surface initial','surface',seconds('func/surface_qc.json'),'Initial native ribbon and FS bridge to fsLR. See additional registration and regression steps.')
    row('MSMSulc MSMAll DeDrift','msmall',get('msmall-v11/run_all.json').get('wall_seconds'),'Two rounds and updated series plus surface networks. See module validation for independent solver comparisons.')
    row('Skull scaling','bip_skull',get('anat/skull/skull_qc.json').get('seconds',{}).get('total'),'Uses FNIT T1 and FAST. Matched input validation tracked separately.')
    first=get('anat/first/first_qc.json')
    duration=first.get('elapsed_seconds')
    if first.get('registration_reuse_requested'):
        duration=first['registration']['seconds']+first['seconds_after_registration']
    row('FIRST','bip_first',duration,'Two registrations and 15 shape fits including label merge. Cached registration charged its original measured time.')
    for m in ['anat','regions','wmh','gre','dwi','tracts','func']:
        row('MNI '+m,'mni_'+m,seconds('mni/'+m+'/manifest.json'),'Voxel export plus readback; no comparable isolated reference timing unless separately logged.')
    row('IDP CSV export','idp',(read(args.idp/'export_time.json')['seconds'] if args.idp and (args.idp/'export_time.json').is_file() else seconds('idp/export_time.json')),'Assembly, schema checks and write only. Metric computation integrated upstream.')
    for g in ('volume','surface'):
        row('BIP dual regression '+g,'dualreg_'+g,seconds('dualreg/'+g+'_qc.json'),'Additional dual regression incl. loading and smoothing.')
    row('BIP raw tissue','tissue',seconds('anat/tissue/tissue_qc.json'),'Five unnormalised tissue volumes, not standalone SIENAX.')
    table(dest/'timings.csv',timings)
    separate=[dict(group='structure',stage=k,seconds_since_start=v.get('elapsed_s'),peak_bytes=v.get('peak_GB',0)*1e9) for k,v in a.items()]
    separate.extend(dict(group='dwi',stage=k,seconds=v,peak_bytes=get('dwi/'+k+'.done.json').get('peak_bytes')) for k,v in diff.items())
    separate.extend(dict(group='fMRI',stage=k,seconds=v) for k,v in get('func/volume_qc.json').get('seconds_per_step',{}).items())
    separate.extend(dict(group='ASL',stage=stage,seconds=v) for stage,v in zip(['register','fit_and_map','regions'],asl_times))
    table(dest/'fnit_steps.csv',separate)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--native',type=Path,required=True)
    ap.add_argument('--reference',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--idp',type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(min(.95,2e9/torch.cuda.get_device_properties(0).total_memory))
    compare(args.native,args.reference,args.out)
    timing(args.native,args.reference,args.out)

