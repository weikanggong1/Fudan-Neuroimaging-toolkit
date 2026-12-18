#!/usr/bin/env bash
# HEAD: paired NODDI or DTI64 acquisition, one requested stage. FSL 6.0.7.4 CLI.
set -Eeuo pipefail
umask 077
export LC_ALL=C FSLOUTPUTTYPE=NIFTI_GZ PYTHONDONTWRITEBYTECODE=1
export NTHREADS="${NTHREADS:-1}" ENGINE="${ENGINE:-cpu}"
[[ $NTHREADS =~ ^[1-9][0-9]*$ ]] || { echo "Invalid NTHREADS" >&2; exit 2; }
[[ $ENGINE == cpu || $ENGINE == cuda ]] || { echo "Invalid ENGINE" >&2; exit 2; }
export OMP_NUM_THREADS="$NTHREADS" OMP_THREAD_LIMIT="$NTHREADS" OMP_DYNAMIC=FALSE
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
code=$(cd "$(dirname "$0")" && pwd -P)
stage=${1:?Specify a diffusion stage}
case "$stage" in dwi|noddi|tbss|bedpost|autoptx) ;; *) echo "Unknown diffusion stage" >&2; exit 2;; esac
: "${OUT:?}" "${FSLDIR:?}" "${HPIPE_PYTHON:?}"
[[ $OUT = /* && $OUT != / && $FSLDIR = /* ]] || { echo "Absolute paths required" >&2; exit 2; }
export PATH="$FSLDIR/share/fsl/bin:$PATH:$FSLDIR/bin"
if [[ $stage != dwi ]]; then
  acq=$("$HPIPE_PYTHON" "$code/dwi_inputs.py" acquisition)
  if [[ $acq == DTI64 && $stage == noddi ]]; then
    echo "Skipping NODDI for single-shell DTI64"
    exit 0
  fi
fi
mkdir -p "$OUT"
mkdir "$OUT/$stage"
cd "$OUT/$stage"
standard="$FSLDIR/data/standard"
need() { local name; for name in "$@"; do [[ -s $name ]] || { echo "Missing or empty $name" >&2; return 1; }; done; }
case "$stage" in
dwi)
  "$HPIPE_PYTHON" "$code/dwi_inputs.py" prepare
  topup --imain=b0pair.nii.gz --datain=acqparams.txt \
        --config="$FSLDIR/etc/flirtsch/$(cat topup_config.txt)" --out=topup \
        --fout=topup_hz --logout=topup.log --verbose
  applytopup --imain=main_b0 --datain=acqparams.txt --inindex=1 --topup=topup --method=jac --out=main_jac
  applytopup --imain=reverse_b0 --datain=acqparams.txt --inindex=2 --topup=topup --method=jac --out=reverse_jac
  "$HPIPE_PYTHON" "$code/dwi_inputs.py" topup_mean
  if [[ -f "$OUT/logs/anat.done.json" ]];then
    need "$OUT/anat/"{T1.nii.gz,T1_brain.nii.gz,wmseg.nii.gz,T1_mask.nii.gz}
    epi_reg --epi=topup_ref --t1="$OUT/anat/T1" --t1brain="$OUT/anat/T1_brain" \
        --wmseg="$OUT/anat/wmseg" --out=b0_to_T1
    convert_xfm -omat T1_to_b0.mat -inverse b0_to_T1.mat
    fslmaths "$OUT/anat/T1_mask" -thr 0.1 -kernel sphere 1.1 -dilF -bin -fillh T1_mask_dil
    flirt -in T1_mask_dil -ref topup_ref -applyxfm -init T1_to_b0.mat -interp trilinear -out T1_mask_b0
    fslmaths T1_mask_b0 -thr 0.25 -bin -fillh brain_mask
    echo 'T1 inverse BBR, 1.1 mm dilation, threshold 0.25' > mask_source.txt
  else
    bet topup_ref topup_brain -f 0.25 -m
    fslmaths topup_brain_mask -fillh -bin brain_mask
    echo 'No T1 available, BET -f 0.25 on b0' > mask_source.txt
  fi
  [[ $(fslstats brain_mask -V | awk '{print $1}') -gt 1000 ]]
  eddycmd=eddy_cpu
  if [[ $ENGINE == cuda ]]; then eddycmd=eddy_cuda; fi
  echo "EDDY engine=$eddycmd OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_THREAD_LIMIT=$OMP_THREAD_LIMIT"
  "$eddycmd" --imain="$DWI" --mask=brain_mask --acqp=acqparams.txt --index=index.txt \
    --bvals=bvals --bvecs=bvecs --topup=topup --out=eddy \
    --ref_scan_no="$(cat eddy_reference.txt)" --flm=quadratic --resamp=jac --slm=linear \
    --niter=8 --fwhm=10,8,4,2,0,0,0,0 --ff=10 --nvoxhp=1000 --repol --ol_type=sw --verbose
  need eddy.eddy_rotated_bvecs eddy.eddy_movement_rms eddy.nii.gz
  ln -s eddy.nii.gz data.nii.gz
  "$HPIPE_PYTHON" "$code/dwi_inputs.py" select
  # Tensor mode (MO) comes from the low-shell tensor, never from the AMICO ODI map.
  dtifit -k tensor.nii.gz -m brain_mask -r tensor.bvec -b tensor.bval -o dti --save_tensor --sse
  need dti_{FA,MD,MO,L1,L2,L3}.nii.gz
  fslmaths dti_L2 -add dti_L3 -div 2 dti_RD
  ln -s dti_L1.nii.gz dti_AD.nii.gz
  need dti_{AD,RD}.nii.gz topup_hz.nii.gz
  ;;
noddi)
  PYTHONPATH="$TOOLS/amico_py311" "$AMICO_PYTHON" -B "$code/noddi.py"
  need ICVF.nii.gz ISOVF.nii.gz OD.nii.gz model.json
  # Keep the tensor-mode source accessible beside the three NODDI outputs.
  need "$OUT/dwi/dti_MO.nii.gz"
  ln -s ../dwi/dti_MO.nii.gz MO.nii.gz
  ;;
bedpost)
  need "$OUT/dwi/"{data.nii.gz,model.bvec,bvals,brain_mask.nii.gz}
  mkdir input
  ln -s "$OUT/dwi/data.nii.gz" input/data.nii.gz
  ln -s "$OUT/dwi/brain_mask.nii.gz" input/nodif_brain_mask.nii.gz
  cp "$OUT/dwi/model.bvec" input/bvecs
  cp "$OUT/dwi/bvals" input/bvals
  # bedpostx submits one array task per z slice. Run the array on this host.
  cat > fsl_sub.yml <<'YAML'
method: shell
method_opts:
  shell:
    run_parallel: true
YAML
  export FSLSUB_CONF="$PWD/fsl_sub.yml" FSLSUB_PARALLEL="$NTHREADS"
  export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
  bp=bedpostx
  if [[ $ENGINE == cuda ]]; then bp=bedpostx_gpu; export FSLSUB_PARALLEL=1; fi
  "$FSLDIR/bin/fsl_sub" --show_config > fsl_sub.effective.yml
  awk '$1=="method:" && $2=="shell" {s=1}
       $1=="shell:" {in_shell=1; next}
       in_shell && $1=="run_parallel:" && tolower($2)=="true" {p=1}
       END {exit !(s && p)}' fsl_sub.effective.yml || { echo "Local parallel shell unavailable" >&2; exit 1; }
  if "$FSLDIR/bin/fsl_sub" --has_queues > /dev/null; then
    echo "Expected local fsl_sub, refusing scheduler submission" >&2
    exit 1
  fi
  printf 'method=shell\narray_worker_limit=%s\nthreads_per_worker=1\nengine=%s\n' "$FSLSUB_PARALLEL" "$bp" | tee parallel.txt
  # BEDPOSTX single-shell ball-and-sticks vs. multi-shell Gamma diffusivities.
  export BEDPOSTX_MODEL=2
  if [[ $acq == DTI64 ]]; then BEDPOSTX_MODEL=1; fi
  echo "BEDPOSTX acquisition=$acq model=$BEDPOSTX_MODEL"
  "$FSLDIR/bin/$bp" "$PWD/input" -n 3 -w 1 -b 3000 -j 1250 -s 25 -model "$BEDPOSTX_MODEL"
  # Preserve the failed fit and rerun only sparse in-mask failures with a different initializer.
  if [[ "$ENGINE" == cpu ]]; then
    "$HPIPE_PYTHON" -Bu "$code/bedpost_refit.py" > sample_check.json
  fi
  # A successful wrapper exit alone does not establish complete slice coverage.
  "$HPIPE_PYTHON" -B - <<'PY'
import json,os
from pathlib import Path
import nibabel as nb
import numpy as np
p=Path('input.bedpostX')
mask=nb.load('input/nodif_brain_mask.nii.gz')
expected=mask.shape+(50,)
if os.environ['ENGINE']=='cpu':
    commands=p/'commands.txt'
    if commands.exists() and len(commands.read_text().splitlines())!=mask.shape[2]:
        raise RuntimeError('Unexpected BEDPOSTX slice count')
for metric in ['th','ph','f']:
    for i in range(1,4):
        file=p/('merged_%s%dsamples.nii.gz'%(metric,i))
        im=nb.load(file)
        if im.shape!=expected or not np.allclose(im.affine,mask.affine,atol=.001):
            raise ValueError('Incomplete BEDPOSTX grid: '+file.name)
        if not np.isfinite(np.asanyarray(im.dataobj)).all():
            raise ValueError('Non-finite BEDPOSTX samples: '+file.name)
Path('qc.json').write_text(json.dumps(dict(shape=expected, files=9,
    bedpostx_model=int(os.environ['BEDPOSTX_MODEL']),
    local_workers_max=int(os.environ['FSLSUB_PARALLEL']), threads_per_worker=1,
    sample_check='sample_check.json' if Path('sample_check.json').is_file() else None,
    engine=os.environ['ENGINE']),indent=2)+'\n')
PY
  ;;
tbss)
  ref="$standard/FMRIB58_FA_1mm.nii.gz"
  bash "$code/ukb_tbss.sh"
  maps=(FA MD MO L1 L2 L3 RD)
  if [[ $acq == NODDI ]]; then maps+=(ICVF ISOVF OD); fi
  for k in "${maps[@]}"; do
    case "$k" in
      FA) ;;
      ICVF|ISOVF|OD) applywarp --rel --interp=trilinear -i "$OUT/noddi/$k.nii.gz" -o "${k}_MNI" -r "$ref" -w FA_to_MNI_warp ;;
      *) applywarp --rel --interp=trilinear -i "$OUT/dwi/dti_$k.nii.gz" -o "${k}_MNI" -r "$ref" -w FA_to_MNI_warp ;;
    esac
    fslmaths "${k}_MNI" -mas skeleton "${k}_skeletonised"
    need "${k}_MNI.nii.gz" "${k}_skeletonised.nii.gz"
  done
  ln -s L1_MNI.nii.gz AD_MNI.nii.gz
  ln -s L1_skeletonised.nii.gz AD_skeletonised.nii.gz
  need MNI_to_FA_warp.nii.gz FA_to_MNI_warp.nii.gz
  ;;
autoptx)
  export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
  exec "$HPIPE_PYTHON" -B "$code/tracts.py"
  ;;
esac
