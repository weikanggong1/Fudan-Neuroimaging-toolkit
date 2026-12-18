"""Check a public Oxford template archive, then install the ten required files privately."""
from pathlib import Path
import argparse, hashlib, tarfile, os, shutil
URL='https://www.fmrib.ox.ac.uk/datasets/ukbiobank/fbp/templates/dckr_build/DATA_public.tar.gz'
SHA='f40414e056628784390a6a5e087ecd746253f36644332ba53fa16a117bb642c4'
def hashfile(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,epilog=URL)
    p.add_argument('--tools',type=Path,required=True)
    p.add_argument('--archive',type=Path,help='If omitted, verify already installed templates')
    a=p.parse_args()
    lines=Path(__file__).with_name('templates.sha256').read_text().splitlines()
    expected={name.removeprefix('./'):digest for digest,name in (x.split() for x in lines)}
    mapping={key.replace('idp/func/','bb_pipeline_v_2.5/bb_data/').replace('idp/gre/','bb_pipeline_v_2.5/bb_QSM_pipeline/data/'):key for key in expected}
    if a.archive:
        if hashfile(a.archive)!=SHA:raise ValueError('Oxford archive SHA-256 mismatch')
        with tarfile.open(a.archive,'r|gz') as tf:
            for item in tf:
                if item.name not in mapping:continue
                if not item.isfile():raise ValueError(item.name)
                key=mapping[item.name]
                path=a.tools/key
                path.parent.mkdir(parents=True,exist_ok=True)
                if path.exists():continue
                tmp=path.with_name(path.name+'.partial')
                with tf.extractfile(item) as src,tmp.open('xb') as dst:shutil.copyfileobj(src,dst)
                if hashfile(tmp)!=expected[key]:raise ValueError(key)
                tmp.replace(path)
    for key,digest in expected.items():
        if hashfile(a.tools/key)!=digest:raise ValueError('Installed file differs: '+key)
    print(len(expected),'IDP templates verified')
if __name__=='__main__':main()
