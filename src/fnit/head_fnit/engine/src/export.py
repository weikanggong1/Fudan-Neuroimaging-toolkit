"""HEAD IDP table with deterministic order, explicit missingness and method labels."""
import measurement_schema as ms
from pathlib import Path
import argparse,csv,json,hashlib,math,os,io
from collections import defaultdict,Counter
HERE=Path(__file__).resolve().parent
HEADER=['UKB field id','IDP name','Value']
def header():
    return HEADER if ms.deployment() else ['field_id','name','Value']
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    q=p.with_suffix('.tmp')
    q.write_text(v if isinstance(v,str) else json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(q,p)
def note(k,g,ok):
    if not ok:
        if g=='ASL':return '见 perf 分支记录'
        if g in ('task_volume','task_surface','PANDORA'):return '仅静息态，无任务设计'
        if ms.number(125)<=k<=ms.number(135):return '缺少结构像、组织图谱或 BIP 颅骨配准缩放系数，见 anat/tissue'
        if ms.number(136)<=k<=ms.number(150):return '缺少经核验的 FIRST 形状模型分割'
        if g=='FreeSurfer':return '原生重建未提供对应统计量或重建未完成'
        return '未运行、未通过质控或暂无对应算法，见模块记录'
    if g=='FreeSurfer':return 'FNIT 原生重建及统计，部分对应 FreeSurfer'
    if g=='SWI_QSM':
        if k==ms.number(855):return 'FNIT GRE 至 T1 配准代价'
        return ('QSM 侧脑室 CSF 归零后中位数，ppb，保留输入符号' if ms.number(105)<=k<=ms.number(120) else '多回波 T2*，ms')+('，黑质图谱内 CSF 归零 QSM > 0' if ms.number(119)<=k<=ms.number(122) else '，FNIT 皮层下分区')
    if g=='TBSS':return 'FNIT 单例标准骨架投影，JHU 48 区'
    if g=='AutoPtx':return 'FNIT BEDPOSTX 及概率追踪，Oxford 协议'
    if g=='dMRI':return 'FNIT NODDI 扩散序列'
    if g.startswith('rest'):return 'FNIT 静息态，见 func 的运动估计、ICA-AROMA 与回归记录'
    if g=='FLAIR':return 'FNIT FLAIR 配准或 BIANCA 适配'
    return 'FNIT 结构像及分区统计'
def network_groups():
    return [
    ('volume',25,(ms.key(864),ms.key(866),ms.key(868))),
    ('volume',100,(ms.key(865),ms.key(867),ms.key(869))),
    ('surface',25,(ms.key(2341),ms.key(2343),ms.key(2345))),
    ('surface',50,(ms.key(2342),ms.key(2344),ms.key(2346)))]
def components(space,dim):
    if space=='surface':return list(range(1,dim+1))
    bad={4,23,24,25} if dim==25 else {1,44,47,51,54,55,56,59,61,62,*range(65,93),*range(94,101)}
    return sorted(set(range(1,dim+1))-bad)
def network_rows(folder,published=None,registered=None):
    titles={r['field']:r['title'] for r in csv.DictReader((ms.path('fields.tsv')).open(),delimiter='\t')}
    for space,dim,ids in network_groups():
        nodes=components(space,dim)
        edges=[(a,b) for b in nodes for a in nodes if a<b]
        for method,fid in zip(['FC','partial FC','AMP'],ids):
            base=f'{fid}_{space}_d{dim}'
            chosen=registered if space=='surface' and registered is not None else folder
            available=[chosen/(base+k) for k in ('.csv','.tsv') if (chosen/(base+k)).is_file()]
            if published is not None and fid not in published:available=[]
            values={}
            amp=method=='AMP'
            keys=[(i,) for i in nodes] if amp else edges
            if available:
                f=available[0]
                with f.open(encoding='utf-8-sig') as fp:
                    for row in csv.DictReader(fp,delimiter=',' if f.suffix=='.csv' else '\t'):
                        key=(int(row['component_1based']),) if amp else tuple(sorted([int(row['component_i_1based']),int(row['component_j_1based'])]))
                        value=float(row['amplitude' if amp else 'r'])
                        if key in values or not math.isfinite(value) or (value<0 if amp else abs(value)>1):
                            raise ValueError('Invalid network measurement '+base)
                        values[key]=value
                if set(values)!=set(keys):raise ValueError('Node/edge mismatch '+base)
            for rank,key in enumerate(keys,1):
                if amp:label=f'{titles[fid]} [{space}, node {rank}, IC{key[0]}, amplitude]'
                else:
                    a,b=key
                    label=f'{titles[fid]} [{space}, edge {rank}, node {nodes.index(a)+1} (IC{a}) - node {nodes.index(b)+1} (IC{b}), r]'
                yield fid,label,values.get(key,float('nan')),space,dim,method,(available[0] if available else None)

def export(session,out,output=None,volumes=None):
    import time
    begin=time.perf_counter()
    table=ms.path('fields.tsv')
    schema=ms.metadata()
    if sha(table)!=schema['fields_sha256']:raise ValueError('Field dictionary changed')
    with table.open(encoding='utf-8') as f:
        allrows=list(csv.DictReader(f,delimiter='\t'))
    fields={x['field']:x for x in allrows if x['kind']=='scalar'}
    if len(fields)!=schema['counts']['scalar']:raise ValueError('Scalar schema')
    vals={};source={};hashes={}
    qcsf=read(out/'gre/qsm_reference.json') if (out/'gre/qsm_reference.json').exists() else {}
    if qcsf:
        from qsm_units import check_reference
        check_reference(out/'gre',qcsf)
    perf=read(out/'perf/fit_qc.json') if (out/'perf/fit_qc.json').exists() else {}
    for mod in ('anat','dwi','func','gre','perf/confirmed'):
        if mod=='perf/confirmed':
            if not (perf.get('calibrated') or perf.get('att_verified')):continue
            region_folder='confirmed' if perf.get('calibrated') else 'conditional'
            regions=out/'perf'/region_folder/'region_qc.json'
            if not regions.is_file():continue
            record=read(regions)
            if record.get('fit_sha256')!=sha(out/'perf/fit_qc.json'):continue
            if record.get('idps_sha256')!=sha(out/mod/'idps.json'):
                raise ValueError('ASL IDPs no longer match the verified region summaries')
        file=out/mod/'idps.json'
        if not file.is_file():continue
        payload=file.read_bytes()
        hashes[mod]=hashlib.sha256(payload).hexdigest()
        for k,v in json.loads(payload).items():
            if mod=='perf/confirmed' and (not ms.number(7)<=int(k)<=ms.number(56) or
                    not perf.get('calibrated' if int(k)<=ms.number(31) else 'att_verified')):
                raise ValueError('Unverified ASL IDP '+k)
            if mod=='func' and k=='echo_time_ms' and k not in fields:continue  # pilot-only TE, outside frozen schema
            if ms.number(121)<=int(k)<=ms.number(122):
                side='Left' if int(k)==ms.number(121) else 'Right'
                entry=qcsf.get('sn',{}).get(side,{})
                if not entry or entry.get('t2_ms')!=v or entry.get('reason'):
                    raise ValueError('Unverified paired SN T2* '+k)
            if ms.number(105)<=int(k)<=ms.number(120):
                if not qcsf:continue
                if v!=qcsf['fields'][k]['after'] or abs(qcsf['zero_refit'])>1e-4:raise ValueError('QSM CSF QC '+k)
            if k not in fields or k in vals:raise ValueError('Unknown or duplicate '+k)
            if v is not None and not math.isfinite(float(v)):raise ValueError(k)
            if v is not None:vals[k]=float(v);source[k]=mod
    extra_sha={}
    tissue=out/'anat/tissue/tissue.json'
    if tissue.is_file():
        labels={'pgrey':ms.number(127),'vcsf':ms.number(129),'grey':ms.number(131),'white':ms.number(133),'brain':ms.number(135)}
        extra={str(labels[k]):v for k,v in read(tissue).items()}
        if set(extra)-{ms.key(127),ms.key(129),ms.key(131),ms.key(133),ms.key(135)}:raise ValueError('Unexpected tissue IDs')
        qc=read(tissue.parent/'tissue_qc.json')
        for k,v in extra.items():
            if not math.isfinite(v) or k in vals:raise ValueError(k)
            vals[k]=v;source[k]='BIP_FAST'
        extra_sha[tissue.name]=sha(tissue)
    for module,subtable,qcfile,keys in (
            ('skull','skull.json','skull_qc.json',{ms.number(125),ms.number(126),ms.number(128),ms.number(130),ms.number(132),ms.number(134)}),
            ('first','idps.json','first_qc.json',set(range(ms.number(136),ms.number(151))))):
        folder=out/'anat'/module
        if not (folder/subtable).exists():continue
        measured=read(folder/subtable)
        qc=read(folder/qcfile)
        if module=='skull':
            if qc['tissue_sha256']!=sha(tissue) or qc['fields']!=measured:raise ValueError('Stale skull scaling')
            measured={ms.key(125):measured['vscale'],**{str(labels[k]-1):v for k,v in measured['normalised_mm3'].items()}}
            for name,expected in qc['input_hashes'].items():
                if sha(out/'anat'/name)!=expected:raise ValueError('Skull T1 source mismatch')
        elif qc['source']['input_sha256']!=sha(out/'anat/T1_brain.nii.gz'):
            raise ValueError('Stale FIRST segmentation')
        if not set(map(int,measured)).issubset(keys) or (module=='first' and len(measured)!=15):
            raise ValueError('Unexpected field group '+module)
        for fid,value in measured.items():
            if fid in vals or fid not in fields or not math.isfinite(value) or value<=0:raise ValueError(fid)
            vals[fid]=value
            source[fid]='FNIT_'+module
        extra_sha['anat/'+module+'/'+subtable]=sha(folder/subtable)
    if volumes:
        p=volumes/'volume_extra.json'
        qc=read(volumes/'volume_extra_qc.json')
        extra=read(p)
        if len(extra)!=qc['n_available']:raise ValueError('Mismatch on volume aggregation')
        for key,value in extra.items():
            if key in vals or key not in fields or not ms.aggregate(key) or not math.isfinite(value):raise ValueError(key)
            vals[key]=value;source[key]='GEMS_whole'
        extra_sha['volume_extra.json']=sha(p)
        q=volumes/'volume_surface.json'
        if q.is_file():
            measured=read(q);check=read(volumes/'volume_surface_qc.json')
            if set(measured)!={ms.key(1037)} or ms.key(1037) in vals or measured[ms.key(1037)]!=check['native_mm3'] or not check['independent_voxel_counts_match'] or check['check_abs_difference_mm3']>.1:raise ValueError('Surface measurement QC')
            for f,h in check['input_hashes'].items():
                if sha(out/'anat/recon/mri'/f)!=h:raise ValueError('Surface input mismatch')
            vals[ms.key(1037)]=measured[ms.key(1037)];source[ms.key(1037)]='FNIT_surface_legacy'
            extra_sha['volume_surface.json']=sha(q)
    dest=output if output else out/'idp'
    dest.mkdir(parents=True,exist_ok=True)
    b=io.StringIO()
    writer=csv.writer(b,delimiter=',',lineterminator='\n')
    writer.writerow(header())
    single=any((session/'dwi').glob('*_acq-DTI*_dwi.nii.gz')) and not any((session/'dwi').glob('*_acq-NODDI_dwi.nii.gz'))
    params={r['field_id']:r['parameter'] for r in csv.DictReader((ms.path('dwi_field_map.tsv')).open(),delimiter='\t')}
    mesh_qc=out/'anat/mesh_qc.json'
    th3=mesh_qc.is_file() and read(mesh_qc).get('gray_volume_method')=='th3'
    audit={};groups=defaultdict(Counter)
    for k,r in fields.items():
        g=r['group']
        ok=k in vals
        groups[g]['available' if ok else 'missing']+=1
        writer.writerow([k,r['title'],vals.get(k,float('nan'))])
        audit[k]=dict(group=g,available=ok,source=source.get(k),method_or_reason=note(int(k),g,ok))
        if th3 and ok and '_volume_' in r['fmrib_name'] and r['fmrib_name'].startswith(('aparc-Desikan_', 'aparc-DKTatlas_', 'aparc-a2009s_', 'BA-exvivo_')):
            audit[k]['method_or_reason']='FNIT TH3，按 cortex 掩膜汇总每个分区的顶点体积，单位 mm³，取整'
        if ms.number(105)<=int(k)<=ms.number(120):
            audit[k]['units']='ppb'
            if not ok:
                audit[k]['method_or_reason']=('腐蚀后脑区、QSM 覆盖或正值体素数不足' if qcsf else '未通过 QSM 侧脑室 CSF 归零或无可用 QSM 图')
        if source.get(k)=='FNIT_first':audit[k]['method_or_reason']='FNIT FIRST 15 个形状模型，最终标签按原空间体素体积求和'
        if source.get(k)=='FNIT_skull':audit[k]['method_or_reason']='FNIT 颅骨配准缩放系数及 BIP 体积定义，详见 anat/skull'
        if source.get(k)=='BIP_FAST':audit[k]['method_or_reason']='BIP 1.9.2 非头颅归一化体积，FAST 部分容积求和，详见 anat/tissue'
        if source.get(k)=='GEMS_whole':audit[k]['method_or_reason']='FNIT GEMS 细分区后验体积按已核实的 FreeSurfer 7.1.1 规则求和，详见 volume_extra.csv'
        if int(k)==ms.number(1037) and ok:audit[k]['method_or_reason']='按 FreeSurfer 6.0 旧版独立定义重算的 FNIT 表面体积，见 volume_surface_qc.json'
        if int(k)==ms.number(1037) and not ok:audit[k]['method_or_reason']='此项需由独立的表面体积算法计算，缺测时保留空值'
        if g=='ASL':
            att=int(k)>=ms.number(32)
            audit[k]['units']='s' if att else 'mL/100 g/min'
            if ok:why='FNIT 多延迟拟合所需参数已核对，按区域逆方差加权'
            elif perf.get('signal')=='vendor':
                why='缺少多延迟配对，无法估计 ATT' if att else '厂商灌注图单位、比例及方差未核实，描述值见 perf/asl_signal_regions.csv'
            elif perf.get('att_verified' if att else 'calibrated'):why='有效区或拟合精度不足，见对应区域质控记录'
            elif perf.get('signal')=='relative':
                why=('缺少已核实的标记方案及血液 T1，条件 ATT 另列' if att else '有效标记效率和 M0 比例等未核实，相对灌注另列')+'，见 perf/asl_signal_regions.csv'
            else:why='无可用配对或本次未运行 ASL，见处理日志'
            audit[k]['method_or_reason']=why
        if int(k)==ms.number(2297):audit[k]['method_or_reason']='未定义可比的原版软件版本'
        if int(k)==ms.number(57):audit[k]['method_or_reason']='未提供协议变更信息'
        if single and g in ['TBSS','AutoPtx','dMRI']:
            if params.get(k) in ['ICVF','ISOVF','OD']:
                if ok:raise ValueError('Single-shell NODDI forbidden')
                audit[k]['method_or_reason']='单壳 DTI 不估计多壳 NODDI 参数'
            elif ok:audit[k]['method_or_reason']=audit[k]['method_or_reason'].replace('NODDI 扩散','单壳 DTI 扩散')
    from func_nuisance import verify_export
    nuisance=verify_export(out)
    networks={};netcounts=defaultdict(Counter)
    msm=out/'msmall-v11'
    final_surface=None
    if (msm/'surface_qc.json').is_file():
        meta=read(msm/'surface_qc.json')
        if not meta.get('MSMAll') or meta['series_sha256']!=sha(msm/'surface/rest.91k.dtseries.nii'):
            raise ValueError('Unverified MSMAll CIFTI')
        final_surface=msm/'networks'
    expanded=sorted(network_rows(out/'func/networks',registered=final_surface),key=lambda e:int(e[0]))
    for fid,label,value,space,dim,method,path in expanded:
        writer.writerow([fid,label,value])
        netcounts[f'{space}_d{dim}_{method}']['available' if math.isfinite(value) else 'missing']+=1
        if path:networks[fid]='func/networks/'+path.name
    parsed=list(csv.reader(io.StringIO(b.getvalue()),delimiter=','))
    if parsed[0]!=header() or [r[0] for r in parsed[1:1+len(fields)]]!=list(fields):raise ValueError('Columns or ordering changed')
    if len(parsed)!=8891 or len({(k,title) for k,title,_ in parsed[1:]})!=8890:raise ValueError('Missing or duplicate network keys')
    for (k,label,v),expected in zip(parsed[1:],list(vals.get(fid,float('nan')) for fid in fields)+[r[2] for r in expanded],strict=True):
        if (not math.isfinite(expected) and v!='nan') or (math.isfinite(expected) and float(v)!=expected):raise ValueError('Roundtrip '+k)
    file=dest/(session.parent.name+'_'+session.name+('_desc-UKB_idp.csv' if ms.deployment() else '_desc-FNIT_idp.csv'))
    good_networks=sum(math.isfinite(row[2]) for row in expanded)
    lock=dest/'.export-active'
    lock.mkdir()
    try:
        for mod,h in hashes.items():
            if sha(out/mod/'idps.json')!=h:raise RuntimeError('Concurrent change, retry')
        write(file,'\ufeff'+b.getvalue());write(dest/'audit.json',audit);write(dest/'networks.json',networks)
        summary=dict(subject=session.parent.name,session=session.name,table=file.name,schema=len(fields)+len(expanded),available=len(vals)+good_networks,scalar_count=len(fields),scalar_available=len(vals),
                     missing=len(fields)+len(expanded)-len(vals)-good_networks,network_rows=len(expanded),network_available=good_networks,by_network=netcounts,by_group=groups,sha256=sha(file),fields_sha256=sha(table),sources=hashes,extra_sources=extra_sha,
                     QSM_units='ppb' if qcsf else None,fmri_nuisance=nuisance,
                     warning='HEAD FNIT homologues. See the audit for QSM units and CSF referencing.')
        write(dest/'coverage.json',summary)
        print('table',summary['available'],summary['schema'],'scalar',len(vals),'network',good_networks,flush=True)
        missing=io.StringIO()
        tab=csv.writer(missing,lineterminator='\n')
        tab.writerow([*header()[:2],'Group','Reason'])
        for k,desc,value in parsed[1:]:
            if value=='nan':
                tab.writerow([k,desc,audit[k]['group'] if k in audit else 'rfMRI',audit[k]['method_or_reason'] if k in audit else '网络结果尚无可用值'])
        write(dest/'missing.csv','\ufeff'+missing.getvalue())
        write(dest/'export_time.json',{'seconds':time.perf_counter()-begin})
    finally:
        lock.rmdir()
    return summary
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('session','out'):ap.add_argument('--'+k,required=True,type=Path)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--volumes',type=Path)
    a=ap.parse_args();export(a.session.resolve(),a.out.resolve(),a.output,a.volumes)
