"""Build the fixed HEAD scalar schema from a local Oxford Showcase snapshot."""
from reference_config import field_text
from pathlib import Path
import csv, html, hashlib, json, re, sys
from collections import Counter

categories = {110:"T1w",1101:"FAST",1102:"FIRST",112:"FLAIR",119:"ASL",
              106:"task_volume",107:"dMRI",134:"TBSS",135:"AutoPtx",111:"rest_volume",
              109:"SWI_QSM",198:"task_surface",539:"PANDORA",
              **{k:"FreeSurfer" for k in range(190,198)}}

def build(src, ref, dst):
    checks = {}
    def digest(path):
        checks[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path.open(encoding='utf-8-sig', newline='')
    with digest(src/'field.txt') as f:
        meta = {r['field_id']:r for r in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)}
    with digest(ref) as f:
        keys = {r['ukb_field_id']:r['fmrib_name'] for r in csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE)}
    rows = {}
    for cat, branch in categories.items():
        with digest(src/f'{cat}.html') as f:
            pairs = re.findall(r'class="subtle" href="field.cgi\?id=(\d+)">([^<]+)</a>',f.read())
        if not pairs: raise ValueError(cat)
        for key, label in pairs:
            if key in rows: raise ValueError('Duplicate '+key)
            m = meta[key]
            if int(m['main_category']) != cat: raise ValueError(key)
            title = html.unescape(label).strip()
            if ' '.join(title.split()) != ' '.join(html.unescape(m['title']).split()):
                raise ValueError((key,title,m['title']))
            name = keys.get(key,'')
            group = branch
            if key == field_text('reconstruction_begin'): group = 'FreeSurfer'
            if key in (field_text('surface_small_corr'),field_text('surface_large_corr'),field_text('surface_small_partial'),field_text('surface_large_partial'),field_text('surface_small_amp'),field_text('surface_large_amp')): group='rest_surface'
            kind = 'cohort_flag' if cat==539 else 'bulk' if m['value_type']=='41' else 'scalar'
            rows[key]=(key,title,group,cat,kind,m['units'],m['value_type'],name)
    assert len(rows)==2347
    with (dst/'fields.tsv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(('field','title','group','category','kind','units','type','fmrib_name'))
        w.writerows(rows[k] for k in sorted(rows,key=int))
    info=dict(source='https://biobank.ndph.ox.ac.uk/ukb/',category='label.cgi?id=508',
              pages='label.cgi?id={category}',metadata='scdown.cgi?fmt=txt&id=1',
              mapping='refer.cgi?id=2006',sha256=checks,
              fields_sha256=hashlib.sha256((dst/'fields.tsv').read_bytes()).hexdigest(),
              counts=Counter(r[4] for r in rows.values()),
              scalar=Counter(r[2] for r in rows.values() if r[4]=='scalar'))
    (dst/'fields.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info['counts'],info['scalar'])
if __name__=='__main__': build(*map(Path,sys.argv[1:]))
