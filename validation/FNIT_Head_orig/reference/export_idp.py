"""HEAD single-session CSV export of scalars, resting correlations and amplitudes. Missing numeric observations use Python nan."""
from reference_config import private_file, field_number, check_visit
import argparse, csv, datetime, hashlib, importlib, json, math, os, re, tempfile, traceback
from pathlib import Path
from collections import Counter,defaultdict

HERE=Path(__file__).resolve().parent
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import rest_rows
from finish_mni import view
HEADER=['UKB field id','IDP name','Value']
def readtab(f):
    with f.open('r',encoding='utf-8',newline='') as s:
        return list(csv.DictReader(s,delimiter='\t'))
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def title(row):return row['title']
def owner(row):
    g=row['group']
    if g in ('rest_volume','rest_surface'):return 'func'
    if g=='SWI_QSM':return 'gre'
    if g in ('dMRI','TBSS','AutoPtx'):return 'dwi'
    if g=='ASL':return 'asl'
    if g in ('task_volume','task_surface','PANDORA'):return None
    return 'struct'
def requires(r):
    k=int(r['field'])
    g=r['group']
    if g=='ASL':return {'asl','asl_reg'}
    if g=='SWI_QSM':return {'gre_reg'} if k not in range(field_number('chi_begin'),field_number('chi_extra')) and k not in range(field_number('decay_begin'),field_number('task_region_begin')) else {'gre_reg','first'}
    if k in (field_number('lesion_inner'),field_number('lesion_outer'),field_number('lesion_total')):return {'bianca'}
    if k==field_number('alignment_secondary'):return {'flair'}
    if k in range(field_number('subcortical_begin'),field_number('decay_begin')):return {'first'}
    if k in range(field_number('size_begin'),field_number('subcortical_begin')):return {'sienax'}
    if g=='FreeSurfer':return {'freesurfer'}
    if g=='rest_volume':return {'bold'}
    if g=='rest_surface':return {'bold','surface'}
    if g=='dMRI':return {'dwi','core'} if k==field_number('alignment_diffusion') else {'dwi'}
    if g=='TBSS':return {'tbss'}
    if g=='AutoPtx':return {'autoptx'}
    return {'core'}

def stages(out):
    complete={f.name[:-10] for f in (out/'logs').glob('*.done.json') if f.stat().st_size}
    if 'anat' in complete:complete.update(['core','flair','first','sienax'])
    if any((out/'logs'/f'core-{k}.json').is_file() for k in ('bold','bianca','freesurfer')):complete.add('core')
    if any((out/'logs'/f'core-{k}.json').is_file() for k in ('bianca','freesurfer')):complete.add('flair')
    if (out/'anat/first/validated.json').is_file():complete.add('first')
    if (out/'anat/sienax/validated.json').is_file():complete.add('sienax')
    return complete

def publish(out,resources):
    d=out/'idp'
    complete=stages(out)
    dictionary=private_file('fields.tsv')
    specs=json.loads(private_file('fields.json').read_text())
    if sha(dictionary)!=specs['fields_sha256']:raise ValueError('Dictionary checksum')
    data=readtab(dictionary)
    allrows={r['field']:r for r in data}
    if len(data)!=len(allrows):raise ValueError('Duplicate Field ID')
    scalar={k:r for k,r in allrows.items() if r['kind']=='scalar'}
    if len(scalar)!=specs['counts']['scalar']:raise ValueError('Schema size')
    status={}; jobs=defaultdict(dict); errors={}
    for k,r in allrows.items():
        branch=owner(r)
        if r['kind']=='cohort_flag':continue
        if r['kind']=='bulk' and not (field_number('volume_small_corr')<=int(k)<=field_number('volume_large_amp') or field_number('surface_small_corr')<=int(k)<=field_number('surface_large_amp')):continue
        if branch is None:
            note='无任务态 BOLD 与配套实验设计'
            status[k]=(None,note)
        elif requires(r)-complete:
            status[k]=(None,'无完成记录或缺少输入 '+','.join(sorted(requires(r)-complete)))
        else:
            jobs[branch][k]=r['title']
    for branch,fields in jobs.items():
        try:
            print(branch,len(fields),flush=True)
            result=importlib.import_module(branch+'_idp').extract(out,resources,fields)
            for k in fields:
                status[k]=result.get(k,(None,'无可用测量值'))
        except Exception as e:
            errors[branch]=str(e)
            traceback.print_exc()
            for k in fields:status[k]=(None,'提取失败 '+type(e).__name__)
    counts=defaultdict(Counter)
    audit={}; networks={}; rows=[HEADER]
    for k,r in scalar.items():
        v,why=status[k]
        if v is None or not math.isfinite(float(v)):
            value=float('nan')
        else:
            value=float(v)
        available=math.isfinite(value)
        counts[r['group']]['available' if available else 'missing']+=1
        rows.append([k,title(r),value])
        audit[k]=dict(group=r['group'],available=available,method_or_reason=why)
        if available and field_number('chi_begin')<=int(k)<field_number('decay_extra'):
            audit[k]['units']='ppb'
    for k,r in allrows.items():
        if r['kind']!='bulk' or k not in status:continue
        paths=list((d/'func_bulk').glob(k+'_*.tsv'))
        networks[k]=dict(name=r['title'],path=str(paths[0].relative_to(d)) if len(paths)==1 and not (requires(r)-complete) and str(paths[0].relative_to(out)) in status[k][1] else None,note=status[k][1])
    additions=rest_rows.expand(out,networks,allrows)
    rest_audit=rest_rows.check(out,networks,additions,allrows)
    for k,num in rest_audit['finite_by_field'].items():
        group=allrows[k]['group']+'_network'
        counts[group]['available']+=num
        counts[group]['missing']+=rest_rows.COUNTS[k]-num
    rows.extend(additions)
    nrows=len(rows)-1
    if nrows!=8890 or len({(k,t) for k,t,v in rows[1:]})!=nrows:raise ValueError('CSV row identities')
    name=out.parent.name+'_'+out.name+'_desc-UKB_idp.csv'
    with tempfile.TemporaryDirectory(dir=d) as td:
        tmp=Path(td)
        with (tmp/name).open('w',encoding='utf-8',newline='') as f:
            csv.writer(f,lineterminator='\n').writerows(rows)
        with (tmp/name).open(encoding='utf-8',newline='') as stream:test=list(csv.DictReader(stream))
        if len(test)!=nrows or list(test[0])!=HEADER:raise ValueError('Output layout')
        for actual,expected in zip(test,rows[1:]):
            k,t,v=expected
            if list(actual.values())!=[k,t,str(v)]:raise ValueError(k)
            parsed=float(actual[HEADER[2]])
            if math.isnan(v):
                if not math.isnan(parsed) or actual[HEADER[2]]!='nan':raise ValueError(k)
            elif parsed!=v:raise ValueError(k)
        n=sum(c['available'] for c in counts.values())
        summary=dict(generated=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
                     subject=out.parent.name,session=out.name,complete=sorted(complete),
                     table=name,sha256=sha(tmp/name),fields_sha256=sha(dictionary),schema=nrows,scalar_rows=len(scalar),network_check=rest_audit,
                     available=n,missing=nrows-n,by_group=counts,errors=errors,
                     notes=['Field IDs denote UKB analogues. This is a HEAD adaptation.',
                            'Available QSM medians use ppb relative to ventricular CSF. Scanner polarity preserved, physical direction unverified.',
                            'Resting fMRI uses ICA-AROMA, high-pass filtering and WM/CSF/12-motion regression. Task activation is unavailable.',
                            '12 UKB resting-state bulk fields contribute 6591 rows. Edge values are signed r. Amplitude is sample SD. Other bulk objects and cohort flags are excluded.'])
        # Keep processing provenance outside the requested three-column CSV.
        def read_info(rel):
            p=out/rel
            return json.loads(p.read_text()) if p.is_file() else {}
        summary['exporter_version']='3.5'
        if any(item.get('units')=='ppb' for item in audit.values()):
            summary['QSMUnits']='ppb'
        fit=read_info('anat/qc.json').get('fnirt') if 'anat' in complete else None
        dwi=read_info('dwi/inputs.json') if 'dwi' in complete else {}
        bold=read_info('func/qc.json') if 'bold' in complete else {}
        summary['processing']={
            'bold_nuisance':bold.get('nuisance'),
            't1_fit':fit or ('legacy_2mm' if 'anat' in complete else None),
            'sienax':'BIP_pairreg_FAST_v1' if 'sienax' in complete and any((out/'anat'/f/'ukb_reference.json').is_file() for f in ['sienax_ukb','sienax']) else None,
            'dwi_gradient_frame':dwi.get('gradient_frame','legacy_rotated' if dwi else None),
            'b0_selection':dwi.get('b0_selection'),
            'tbss_oxford_cascade':(out/'tbss/oxford_configs.sha256').is_file() if 'tbss' in complete else None,
            'bold_scaling':bold.get('intensity_scaling','legacy_fslmaths_ing' if bold else None)}
        for key,doc in [('coverage.json',summary),('audit.json',audit),('networks.json',networks)]:
            (tmp/key).write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        for f in ['audit.json','networks.json',name,'coverage.json']:os.replace(tmp/f,d/f)
    print(n,'of',nrows,'available;',nrows-n,'nan',dict(counts),flush=True)
    if errors:raise RuntimeError(errors)

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path,help='HEAD derivatives/sub-*/ses-* directory')
    parser.add_argument('--tools',required=True,type=Path)
    a=parser.parse_args()
    out=a.out.resolve()
    if not re.fullmatch('sub-[a-zA-Z0-9]+',out.parent.name) or not re.fullmatch('ses-[a-zA-Z0-9]+',out.name):
        raise ValueError('Use one BIDS-labelled derivative session')
    if not out.is_dir():raise FileNotFoundError(out)
    check_visit(out)
    (out/'idp').mkdir(exist_ok=True)
    lock=out/'idp/.exporting'
    lock.mkdir()
    try:
        with view(out) as readable:publish(readable,a.tools.resolve())
    finally:
        lock.rmdir()

if __name__=='__main__': main()
