#!/usr/bin/env bash
# HEAD: NODDI or DTI64, optional TOPUP, one requested stage. FSL 6.0.7.4 CLI.
set -Eeuo pipefail
umask 077
export LC_ALL=C FSLOUTPUTTYPE=NIFTI_GZ PYTHONDONTWRITEBYTECODE=1
export NTHREADS="${NTHREADS:-1}" ENGINE="${ENGINE:-cpu}"
[[ $NTHREADS =~ ^[1-9][0-9]*$ ]] || { echo "Invalid NTHREADS" >&2; exit 2; }
[[ $ENGINE == cpu ]] || { echo "Only CPU diffusion stages are enabled" >&2; exit 2; }
# NTHREADS is the worker budget. The Slurm allocation and sixteen-core cap both apply.
allocated=${SLURM_CPUS_PER_TASK:-16}
[[ $allocated =~ ^[1-9][0-9]*$ ]] || { echo "Invalid SLURM_CPUS_PER_TASK" >&2; exit 2; }
if (( NTHREADS > allocated )); then NTHREADS=$allocated; fi
if (( NTHREADS > 16 )); then NTHREADS=16; fi
export NTHREADS CUDA_VISIBLE_DEVICES='' GOTO_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS="$NTHREADS" OMP_THREAD_LIMIT="$NTHREADS" OMP_DYNAMIC=FALSE
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
code=$(cd "$(dirname "$0")" && pwd -P)
stage=${1:?Specify a diffusion stage}
case "$stage" in dwi|noddi|tbss) ;; *) echo "Unknown diffusion stage" >&2; exit 2;; esac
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
  reference=main_b0
  topup_args=()
  if [[ -n ${REV:-} ]]; then
  topup --imain=b0pair.nii.gz --datain=acqparams.txt \
        --config="$FSLDIR/etc/flirtsch/$(cat topup_config.txt)" --out=topup \
        --fout=topup_hz --logout=topup.log --verbose
  applytopup --imain=main_b0 --datain=acqparams.txt --inindex=1 --topup=topup --method=jac --out=main_jac
  applytopup --imain=reverse_b0 --datain=acqparams.txt --inindex=2 --topup=topup --method=jac --out=reverse_jac
  "$HPIPE_PYTHON" "$code/dwi_inputs.py" topup_mean
  need topup_hz.nii.gz topup_ref.nii.gz
  reference=topup_ref
  topup_args=(--topup=topup)
  else
    echo 'No matched reverse PE b0. EDDY only, no susceptibility distortion correction.'
    need main_b0.nii.gz
  fi
  if [[ -f "$OUT/logs/anat.done.json" ]];then
    need "$OUT/anat/"{T1.nii.gz,T1_brain.nii.gz,wmseg.nii.gz,T1_mask.nii.gz}
    epi_reg --epi="$reference" --t1="$OUT/anat/T1" --t1brain="$OUT/anat/T1_brain" \
        --wmseg="$OUT/anat/wmseg" --out=b0_to_T1
    convert_xfm -omat T1_to_b0.mat -inverse b0_to_T1.mat
    fslmaths "$OUT/anat/T1_mask" -thr 0.1 -kernel sphere 1.1 -dilF -bin -fillh T1_mask_dil
    flirt -in T1_mask_dil -ref "$reference" -applyxfm -init T1_to_b0.mat -interp trilinear -out T1_mask_b0
    fslmaths T1_mask_b0 -thr 0.25 -bin -fillh brain_mask
    echo 'T1 inverse BBR, 1.1 mm dilation, threshold 0.25' > mask_source.txt
  else
    bet "$reference" b0_brain -f 0.25 -m
    fslmaths b0_brain_mask -fillh -bin brain_mask
    echo 'No T1 available, BET -f 0.25 on b0' > mask_source.txt
  fi
  [[ $(fslstats brain_mask -V | awk '{print $1}') -gt 1000 ]]
  eddycmd="$FSLDIR/bin/eddy_cpu"
  [[ -x $eddycmd ]] || { echo "Missing CPU EDDY executable" >&2; exit 2; }
  echo "EDDY engine=eddy_cpu --nthr=$NTHREADS OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_THREAD_LIMIT=$OMP_THREAD_LIMIT BLAS=1"
  "$eddycmd" --nthr="$NTHREADS" --imain="$DWI" --mask=brain_mask --acqp=acqparams.txt --index=index.txt \
    --bvals=bvals --bvecs=bvecs ${topup_args[@]+"${topup_args[@]}"} --out=eddy \
    --ref_scan_no="$(cat eddy_reference.txt)" --flm=quadratic --resamp=jac --slm=linear \
    --niter=8 --fwhm=10,8,4,2,0,0,0,0 --ff=10 --nvoxhp=1000 --repol --ol_type=sw --verbose
  need eddy.eddy_rotated_bvecs eddy.eddy_movement_rms eddy.nii.gz
  need eddy.eddy_command_txt eddy.eddy_values_of_all_input_parameters eddy.eddy_parameters
  "$HPIPE_PYTHON" -IB - "$NTHREADS" <<'PY_EDDY_THREADS'
import shlex, sys
from pathlib import Path
expected = "--nthr=" + sys.argv[1]
command = shlex.split(Path("eddy.eddy_command_txt").read_text())
settings = Path("eddy.eddy_values_of_all_input_parameters").read_text().splitlines()
if not command or Path(command[0]).name != "eddy_cpu":
    raise RuntimeError("EDDY executable mismatch")
for name, lines in (("command", command), ("effective parameters", settings)):
    actual = [item.strip() for item in lines if item.strip().startswith("--nthr")]
    if actual != [expected]:
        raise RuntimeError(f"EDDY {name} reports {actual!r}, expected {expected}")
print("Verified eddy_cpu", expected, flush=True)
PY_EDDY_THREADS
  ln -s eddy.nii.gz data.nii.gz
  "$HPIPE_PYTHON" "$code/dwi_inputs.py" select
  # Tensor mode (MO) comes from the low-shell tensor, never from the AMICO ODI map.
  dtifit -k tensor.nii.gz -m brain_mask -r tensor.bvec -b tensor.bval -o dti --save_tensor --sse
  need dti_{FA,MD,MO,L1,L2,L3}.nii.gz
  fslmaths dti_L2 -add dti_L3 -div 2 dti_RD
  ln -s dti_L1.nii.gz dti_AD.nii.gz
  need dti_{AD,RD}.nii.gz
  ;;
noddi)
  PYTHONPATH="$TOOLS/amico_py311" "$AMICO_PYTHON" -B "$code/noddi.py"
  need ICVF.nii.gz ISOVF.nii.gz OD.nii.gz model.json
  # Keep the tensor-mode source accessible beside the three NODDI outputs.
  need "$OUT/dwi/dti_MO.nii.gz"
  ln -s ../dwi/dti_MO.nii.gz MO.nii.gz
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
esac
