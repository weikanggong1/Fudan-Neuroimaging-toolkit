"""Run a single, independent FSL FLIRT reference. Never imported by production."""
import argparse,hashlib,json,os,resource,subprocess,time
from pathlib import Path
import nibabel as nb
import numpy as np


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def axes(im):
    mm=np.diag([*im.header.get_zooms()[:3],1.])
    if np.linalg.det(im.affine[:3,:3])>0:
        mm[0,0]*=-1
        mm[0,3]=-(im.shape[0]-1)*mm[0,0]
    return mm


def details(file):
    obj=nb.load(file)
    return dict(path=str(file),sha256=sha(file),shape=list(obj.shape),affine=obj.affine.tolist(),
                spacing_mm=list(map(float,obj.header.get_zooms())),dtype=str(obj.get_data_dtype()))


def main():
    p=argparse.ArgumentParser()
    for k in ("source","target","fsldir","out"):
        p.add_argument("--"+k,required=True,type=Path)
    a=p.parse_args()
    source,target,fsl,out=[p.resolve() for p in (a.source,a.target,a.fsldir,a.out)]
    out.mkdir(exist_ok=False,parents=True)
    binary=fsl/"bin/flirt"
    command=[str(fsl/"share/fsl/bin/flirt"),"-in",str(source),"-ref",str(target),
             "-dof","6","-cost","corratio","-searchcost","corratio","-interp","trilinear",
             "-datatype","float","-omat","TOF_to_T1.mat","-out","TOF_to_T1.nii.gz"]
    env=dict(os.environ,FSLDIR=str(fsl),FSLOUTPUTTYPE="NIFTI_GZ",CUDA_VISIBLE_DEVICES="",
             PATH=str(fsl/"share/fsl/bin")+":/usr/bin:/bin",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             MKL_NUM_THREADS="1",ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="1",TMPDIR=str(out))
    info=dict(command=command,source=details(source),target=details(target),
              fsl_version=(fsl/"etc/fslversion").read_text().strip(),binary_sha256=sha(binary),
              search="FLIRT default angular ranges on all three axes, no initialization",
              thread_limits={k:env[k] for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},
              clock="whole command, includes image read, fit, resampling and writing",
              start=time.time())
    (out/"request.json").write_text(json.dumps(info,indent=2)+"\n")
    print("Starting reference",flush=True)
    with (out/"flirt.log").open("wb") as stream:
        start=time.perf_counter()
        call=subprocess.run(command,cwd=out,env=env,stdout=stream,stderr=subprocess.STDOUT)
        wall=time.perf_counter()-start
    info.update(seconds=wall,return_code=call.returncode,stop=time.time(),
                peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    (out/"timing.json").write_text(json.dumps(info,indent=2)+"\n")
    call.check_returncode()
    mat=np.loadtxt(out/"TOF_to_T1.mat")
    src,dst=nb.load(source),nb.load(target)
    world=dst.affine@np.linalg.inv(axes(dst))@mat@axes(src)@np.linalg.inv(src.affine)
    np.savetxt(out/"TOF_to_T1_RAS.mat",world,fmt="%.14g")
    transform=nb.load(out/"TOF_to_T1.nii.gz")
    assert transform.shape==dst.shape and np.allclose(transform.affine,dst.affine,atol=1e-4)
    x=np.asarray(transform.dataobj,dtype=np.float32)
    assert np.isfinite(x).all() and x.max()>0 and abs(np.linalg.det(mat[:3,:3])-1)<.001
    info.update(result=details(out/"TOF_to_T1.nii.gz"),matrix_sha256=sha(out/"TOF_to_T1.mat"),
                det=float(np.linalg.det(world[:3,:3])),world_matrix=world.tolist(),nonzero=int(np.count_nonzero(x)))
    (out/"reference.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print("Finished",wall,info["det"],info["nonzero"],flush=True)


if __name__=="__main__":main()
