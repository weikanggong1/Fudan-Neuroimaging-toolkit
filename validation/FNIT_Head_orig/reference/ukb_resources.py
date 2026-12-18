"""Verify the Oxford FNIRT configurations and masks. Fetch only on explicit request."""
from pathlib import Path
import argparse,hashlib,os,tempfile,urllib.request

REV='1994e1c3bef167b1056a630a0ed188f874eab857'
URL='https://git.fmrib.ox.ac.uk/api/v4/projects/1882/repository/files/bip%2Fdata%2F'
# SHA-256 and size from the LFS pointers of BIP 1.9.2, verified against the upstream Git blob IDs.
FILES={
 'oxford_s1.cnf':(1416,'3df6320e97300f9cef8a77b6c7c6306b8256351d5a7022d9966c076f24747227'),
 'oxford_s2.cnf':(1529,'b2fe418169f8ce1dde5e277a09e8edcdb6a0dc3f3065972ae69404020ef639ec'),
 'oxford_s3.cnf':(1575,'9d304dfd224b8e48f20364dcce77c7618722cf3a9bcd40d764a6d25ee8020eaf')}

T1_FILES={
 'bb_fnirt.cnf':(2095,'41e2f1b068e4841c8f6d7934375651fbe2cf2e66ac40da3d21f3fbb9b9576e37'),
 'MNI152_T1_1mm_brain_mask.nii.gz':(125920,'4e599d7d0bd843251bb24391b0ddc636b73216f12a9ccc017a34cb0d17e287e4'),
 'MNI152_T1_1mm_brain_mask_dil_GD7.nii.gz':(130104,'1365d6747d6878501f97551ce44f143f1662b9dce3ab3f362243e5a456c5725d')}

def verify(directory,download=False,group='all'):
    base=Path(directory)
    wanted={'all':{**FILES,**T1_FILES},'tbss':FILES,'t1':T1_FILES}[group]
    for name,(n,h) in wanted.items():
        folder='dMRI%2FdMRI_reg_optimal_parameters' if name in FILES else 'fnirt' if name.endswith('.cnf') else 'MNI'
        p=base/name
        def check(data):
            if len(data)!=n or hashlib.sha256(data).hexdigest()!=h:
                raise ValueError('BIP 1.9.2 resource integrity failure: '+str(p))
        if not p.is_file() and download:
            base.mkdir(parents=True,exist_ok=True)
            with urllib.request.urlopen(URL+folder+'%2F'+name+'/raw?ref='+REV+'&lfs=true',timeout=45) as r:
                data=r.read(n+1)
            check(data)
            with tempfile.NamedTemporaryFile(dir=base,delete=False) as t:t.write(data)
            os.replace(t.name,p)
        if not p.is_file():raise FileNotFoundError('Install with ukb_resources.py --out '+str(base)+' --download')
        check(p.read_bytes())
    return base
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--download',action='store_true')
    ap.add_argument('--group',choices=('all','tbss','t1'),default='all')
    a=ap.parse_args()
    print('Verified Oxford',a.group,verify(a.out,a.download,a.group))
