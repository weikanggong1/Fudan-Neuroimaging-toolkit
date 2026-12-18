"""Supplementary FNIT whole-region posterior volumes following FS 7.1.1 aggregation.

Writes only the independent output directory. Optional reference tables are
read solely to audit the aggregation rule and quantify differences.
"""
import measurement_schema as ms
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

# The FS 7.1.1 include lists were intersected with the pinned FNIT atlas LUTs.
BODY=(236,238,234,246,240,244,242,212)
HEAD=(235,233,237,203,245,243,241,239,211)
TAIL=(226,)
AMYG=(7001,7003,7005,7006,7007,7008,7009,7010,7015)
THAL=(8103,8104,8105,8106,8108,8109,8110,8111,8112,8113,8115,8116,
      8117,8118,8119,8120,8121,8122,8123,8126,8127,8128,8129,8130,8133)
STEM=(173,174,175,178)
LUT={
    'BrainstemSS':'8c343757d9ee13ed2d02daeb5f5f5fc764a6adb850b19b9d1b0ad352c96ca15b',
    'HippoSF':'5962518cb188de252a03796cf04ea8991cd444907b7733b14fc501cd898da362',
    'ThalamicNuclei':'9f480319b803a2c44606c6595c46a26fbb74726bdc800e88b443011fedb175ff'}
PACKS={'brainstem':'BrainstemSS','thalamus':'ThalamicNuclei',
       'hippo-amygdala-left':'HippoSF','hippo-amygdala-right':'HippoSF'}


def rules():
    yield ms.key(1241),'brainstem','global','Whole-brainstem',STEM
    for i,side in enumerate(('left','right')):
        h=('lh','rh')[i]
        region='hippo-amygdala-'+side
        yield str(ms.number(1235)+i),'thalamus',h,'Whole-thalamus',tuple(n+100*i for n in THAL)
        for base,name,ids in ((ms.number(1130)+10*i,'Whole-amygdala',AMYG),
                              (ms.number(1160)+22*i,'Whole-hippocampal-body',BODY),
                              (ms.number(1161)+22*i,'Whole-hippocampal-head',HEAD),
                              (ms.number(1162)+22*i,'Whole-hippocampus',BODY+HEAD+TAIL)):
            yield str(base),region,h,name,tuple(n+10000*i for n in ids)


def sha(path):
    sig=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            sig.update(block)
    return sig.hexdigest()


def read(path):
    return json.loads(path.read_text())


def emit(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(path)


def normalize(label):
    return label.replace('_','-').replace('Corticoamygdaloid-transition','Corticoamygdaloid-transitio')


def checked_volume(value):
    number=float(value)
    if not math.isfinite(number) or number<0:
        raise ValueError('Invalid tissue volume')
    return number


def native_rows(anat,region,binding):
    destination=anat/'subregions'/region
    stamp=read(destination/'completed.json')
    tsv=destination/'volumes.tsv'
    if stamp['volumes_sha256']!=sha(tsv) or stamp['hashes']!=binding:
        raise ValueError('Unmatched completion receipt for '+region)
    pack=PACKS[region]
    key='average/'+pack+'/atlas/compressionLookupTable.txt'
    if binding[key]!=LUT[pack]:
        raise ValueError('Unsupported atlas LUT '+pack)
    lut=anat/'subregions'/'prepared'/region/'compressionLookupTable.txt'
    if sha(lut)!=LUT[pack]:
        raise ValueError('LUT checksum mismatch '+pack)
    names={int(r[0]):r[2] for r in (line.split() for line in lut.read_text().splitlines())
           if r and not r[0].startswith('#')}
    values={}
    with tsv.open() as fp:
        for entry in csv.DictReader(fp,delimiter='\t'):
            key=int(entry['label_id'])
            offset=10000 if region=='hippo-amygdala-right' else 0
            expected=names[key-offset]
            if pack=='HippoSF':
                expected=region.split('-')[-1].title()+'-'+expected
            side=expected.partition('-')[0].lower() if pack!='BrainstemSS' else ''
            if (key in values or normalize(expected)!=normalize(entry['name'])
                    or side!=entry['hemisphere']):
                raise ValueError('Unexpected label or hemisphere in '+region)
            values[key]=(normalize(expected),checked_volume(entry['soft_volume_mm3']))
    required={v for _,source,_,_,ids in rules() if source==region for v in ids}
    if pack=='HippoSF':
        required.add(10215 if region.endswith('right') else 215)
    if required!=set(values):
        raise ValueError('Unexpected label set for '+region)
    return values,stamp['volumes_sha256']


def reference_values(ref,region,hemi,name,members):
    base=ref/'fs_extra'/'subjects'/(ref.parent.name+'_'+ref.name)
    folder=base/'mri'
    prefix=''
    if region=='brainstem':
        stage='brainstem'
        source='brainstemSsVolumes.v12.txt'
    elif region=='thalamus':
        stage='thalamus'
        prefix='Left-' if hemi=='lh' else 'Right-'
        source='ThalamicNuclei.v12.T1.volumes.txt'
    else:
        stage='hippoamyg'
        mode=(base/'scripts'/'head_mode').read_text().strip()
        if mode not in ('T1','T1-AN'):
            raise ValueError('Unrecognized reference protocol')
        part='amygNucVolumes' if name=='Whole-amygdala' else 'hippoSfVolumes'
        source=f'{hemi}.{part}-{mode}.v21.txt'
        members=[label.split('-',1)[1] for label in members]
    if not (base/'scripts'/('head_'+stage+'.ok')).is_file():
        return dict(reference_status='not_complete')
    values={}
    for line in (folder/source).read_text().splitlines():
        if not line.strip():
            continue
        key,value=line.split()
        key=normalize(key)
        if key in values:
            raise ValueError('Duplicate reference label')
        values[key]=checked_volume(value)
    if prefix+name not in values or not all(m in values for m in members):
        return dict(reference_status='different_labels',reference_file=source)
    published=values[prefix+name]
    components=math.fsum(values[m] for m in members)
    # FS writes each component and its independently rounded total to 6 decimals.
    tolerance=(len(members)+1)*.5e-6+1.e-8
    difference=components-published
    return dict(reference_status='verified' if abs(difference)<=tolerance else 'definition_or_atlas_mismatch',
                reference_file=source,reference_mm3=published,reference_sum_mm3=components,
                reference_sum_residual_mm3=difference,rounding_bound_mm3=tolerance)


def calculate(native,out,reference=None):
    for src in (native,reference):
        if src is not None and src.resolve() in (out.resolve(),*out.resolve().parents):
            raise ValueError('Write supplements outside source derivatives')
    if reference and (native.name!=reference.name or
                      native.parent.name.removesuffix('-FNIT')!=reference.parent.name):
        raise ValueError('Reference visit differs from FNIT visit')
    anat=native/'anat'
    out.mkdir(parents=True,exist_ok=True)
    qc=read(anat/'subregions_qc.json')
    binding=qc['hashes']
    for image in ('norm.mgz','aseg.mgz','aparc+aseg.mgz','wmparc.mgz'):
        if binding[image]!=sha(anat/'recon'/'mri'/image):
            raise ValueError('Different native recon source '+image)
    records={}
    receipts={}
    skipped={}
    for region in PACKS:
        if not (anat/'subregions'/region/'completed.json').is_file():
            skipped[region]='missing completed.json'
            continue
        records[region],receipts[region]=native_rows(anat,region,binding)
    output,rows={},[]
    for fid,region,hemi,name,ids in sorted(rules()):
        row=dict(field_id=fid,region=region,hemisphere=hemi,name=name,n_labels=len(ids),
                 label_ids=' '.join(map(str,ids)),status='missing_region')
        rows.append(row)
        if region not in records:
            continue
        items=records[region]
        labels=[items[k][0] for k in ids]
        total=math.fsum(items[k][1] for k in ids)
        output[fid]=total
        row.update(native_mm3=total,status='computed',labels=' '.join(labels))
        if reference:
            try:
                row.update(reference_values(reference,region,hemi,name,labels))
            except (OSError,ValueError,KeyError) as exc:
                row['reference_status']=type(exc).__name__
            if row['reference_status']=='verified':
                row['delta_mm3']=total-row['reference_mm3']
    for side,h in enumerate(('left','right')):
        if 'hippo-amygdala-'+h not in records:
            continue
        key=ms.number(1160)+22*side
        tail=records['hippo-amygdala-'+h][226+10000*side][1]
        if not math.isclose(output[str(key+2)],output[str(key)]+output[str(key+1)]+tail,
                            rel_tol=1e-12,abs_tol=1e-8):
            raise ArithmeticError('Hippocampal partition identity failed')
    report=dict(source='FNIT GEMS soft_volume_mm3',reference_formula='FreeSurfer v7.1.1',
                n_available=len(output),n_requested=11,missing=skipped,volume_files_sha256=receipts,
                reference_checks={row['field_id']:row.get('reference_status') for row in rows})
    emit(out/'volume_extra.json',output)
    emit(out/'volume_extra_qc.json',report)
    with (out/'volume_extra.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report,indent=2),flush=True)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,required=True,help='FNIT derivative ses-* directory')
    parser.add_argument('--reference',type=Path,help='Optional independent reference ses-*')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    calculate(args.native,args.out,args.reference)

