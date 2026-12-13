"""Verify and score a paired raw 117-volume TBSS or MMORF result."""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import hashlib
import time
from validation.dmri_pipeline.public10_20261002 import compare_public10 as compare


def read(path):
    return json.loads(path.read_text())


def verify(ok, msg):
    if not ok:
        raise ValueError(msg)


def commandtime(path):
    start,end=map(float, (path/"start_end_s.txt").read_text().split())
    verify(end>start, "Invalid wall timer")
    return end-start


def file(path):
    return {"sha256":compare.file_hash(path)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--gpu',required=True)
    ap.add_argument('--cpu',required=True)
    ap.add_argument('--shared',required=True)
    ap.add_argument('--case',type=int,required=True)
    ap.add_argument('--branch',choices=('tbss','mmorf'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    verify(not a.out.exists(),"Cannot overwrite results")
    root=a.root
    gpu=root/a.gpu
    cpu=root/a.cpu
    shared=root/a.shared
    name="case%02d"%a.case
    inp=root/"input"/name
    raw=inp/"raw"
    templates=root/"templates"
    manifest=read(inp/"input_manifest.json")
    verify(manifest['case']==name and manifest['shape']==[120,120,68,117] and
           manifest['decoded_acquired_values_preserved'],"Input binding failed")
    for k,v in manifest['raw_files'].items():
        verify(compare.file_hash(raw/k)==v['sha256'],"Changed acquisition")
    for meta in read(templates/"manifest.json"):
        f=templates/meta['filename']
        verify(compare.file_hash(f)==meta['sha256'] and f.stat().st_size==meta['size'],"Changed template")
    cand=read(gpu/"report.json")
    verify(cand["status"]=="complete" and cand["case_id"]==name and
           cand['registration_backend']==a.branch and cand["output_contract"]["passed"],
           "Missing candidate outputs")
    verify(cand["parameters"]["eddy_gp_seed"]==12345 and cand["runtime"]["gpu_name"]=="NVIDIA H200"
           and not cand['runtime']['autocast_enabled_after_run'],"Candidate settings")
    verify(cand['memory']['peak_allocated_bytes']<=20_000_000_000,"Device budget exceeded")
    total={'fnit_command_s':commandtime(gpu),'fnit_api_s':cand['timing']['api_wall_seconds']}
    reference=read(shared/"report.json")
    verify(reference['case_id']==name and reference['status']=="complete" and
           reference['registration_backend']=='tbss' and reference['all_maps_saved_and_finite'] and
           reference['parameters']['eddy_iterations']==8 and reference['parameters']['gp_seed']==12345 and
           all(not s['uses_gpu'] and not s['returncode'] for s in reference['subprocess_steps']),
           "Incomplete CPU reference")
    if a.branch=='tbss':
        roi=templates/"FMRIB58_FA_1mm.nii.gz"
        total.update(cpu_command_s=commandtime(cpu), cpu_processing_s=reference['total_processing_seconds'])
        total['command_speedup']=total['cpu_command_s']/total['fnit_command_s']
    else:
        report=read(cpu/"reference/mmorf/official_mmorf_report.json")
        verify(report['complete'] and all(not s['exit_code'] for s in report['subprocess_steps']),
               "Incomplete CPU MMORF")
        verify(all((cpu/'reference'/k).resolve()==(shared/'reference'/k).resolve() for k in
                   ('topup','eddy','native')), "CPU native inputs changed")
        for k in compare.MAP_NAMES:
            verify(reference['outputs']['native'][k]['sha256']==report['inputs']['native_maps'][k]['sha256'],
                   "Differing CPU fit output")
        reference["input_files"]["T1w.nii.gz"]=report["inputs"]["T1"]
        reference["templates"].update(T1_reference=report["templates"]["T1"],tensor_reference=report["templates"]["tensor"])
        verify(reference["templates"]["FA_reference"]["sha256"]==report["templates"]["FA"]["sha256"],
               "Differing FA template")
        roi=templates/'MNI152_T1_1mm_brain.nii.gz'
        total.update(cpu_mmorf_command_s=commandtime(cpu),cpu_registration_s=report['total_processing_seconds'])
        total['cpu_shared_native_stages_s']=read(shared/'reference/native_ready.json')['stages']
        total['scope']="Shared CPU native stages; no independent raw MMORF CPU command or ratio"
    binding=compare.paired_input_binding(cand,reference,a.branch)
    verify(binding['status']=='matched','Input/template mismatch')
    q=compare.compare_case(SimpleNamespace(case_id=name, candidate_dir=gpu/'result',
        reference_dir=cpu/'reference',reference_roi=roi,fa_skeleton=templates/'FMRIB58_FA-skeleton_1mm.nii.gz',
        skeleton_threshold=2000,backend=a.branch,bvals=raw/'AP.bval'))
    if a.branch=='tbss':
        for space,group in reference['outputs'].items():
            for k,v in group.items():
                target=compare.map_path(cpu/'reference',a.branch,space,k,reference=True)
                verify(compare.file_hash(target)==v['sha256'],"Reference output changed")
    else:
        for k,v in report['outputs']['standard'].items():
            verify(compare.file_hash(cpu/'reference/mmorf/standard'/(k+'.nii.gz'))==v['sha256'],
                   "Reference MMORF output changed")
    q.update(input_binding=binding,times=total,candidate_commit=cand['source_commit_supplied'],
             candidate_peak_allocated=cand['memory']['peak_allocated_bytes'],
             candidate_receipt=compare.file_hash(gpu/"report.json"),
             raw_cpu_receipt=compare.file_hash(shared/"report.json"))
    with a.out.open('x') as fp:json.dump(q,fp,indent=2,allow_nan=False)
    print(a.branch,q['status'],q['map_geometry_and_finite_pairs_passed'],q['map_pairs_expected'],total)
    verify(q['status']=='complete',"Geometry or finite-value failure")


if __name__=="__main__":main()
