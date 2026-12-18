"""Verify the HOCR build needed by the HCP MSMSulc strain configuration."""
from pathlib import Path
import os, subprocess, hashlib, argparse, tempfile, urllib.request
URL='https://github.com/ecr05/MSM_HOCR/releases/download/v3.0FSL/msm_centos_v3'
SHA='baad2b6b43dcea9fa50a067837491b62a59754cbca3ed694e487c7e51bd1214e'
def resolve(tools,fsl,download=False):
    p=Path(tools)/'MSM_HOCR_v3/msm_centos_v3'
    def check(b):
        if len(b)!=32294808 or hashlib.sha256(b).hexdigest()!=SHA:
            raise ValueError('Unexpected MSM CentOS binary '+str(p))
    if download and not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(URL,timeout=90) as f:b=f.read(32294809)
        check(b)
        with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as t:t.write(b)
        os.chmod(t.name,0o700)
        os.replace(t.name,p)
    if not p.exists():raise FileNotFoundError('Missing msm_centos_v3. See msm_hocr.py --help')
    check(p.read_bytes())
    env=os.environ.copy()
    env['LD_LIBRARY_PATH']=os.pathsep.join(x for x in (str(Path(fsl)/'lib'),env.get('LD_LIBRARY_PATH')) if x)
    env.update(OPENBLAS_NUM_THREADS='1',OPENBLAS_CORETYPE='Haswell')
    q=subprocess.run([p,'--printoptions'],capture_output=True,text=True,env=env,timeout=30,errors='replace')
    if not all(k in q.stdout+q.stderr for k in ['--regoption','--triclique','--bulkmod','--shearmod']):
        raise RuntimeError('MSM strain unavailable '+(q.stdout+q.stderr)[:230])
    return p,env
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--tools',type=Path,required=True)
    a.add_argument('--download',action='store_true')
    arg=a.parse_args()
    print('Verified MSM_HOCR v3',resolve(arg.tools,os.environ['FSLDIR'],arg.download)[0])
