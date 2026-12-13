#!/usr/bin/env bash
# Launch only one side at a time. External software is confined to the independent reference.
set -euo pipefail
umask 077
if (( $# != 3 )) || ! [[ "$3" =~ ^([1-9]|10)$ ]]; then
  echo "usage: bash run117.sh prepare|gpu-tbss|gpu-mmorf|ref-tbss|ref-mmorf|verify ROOT CASE" >&2
  exit 2
fi
stage=$1
P=$(realpath -m "$2")
id=$(printf '%02d' "$3")
here=$(cd "$(dirname "$0")" && pwd)
checkout=$(pwd)
V="$checkout/validation/dmri_pipeline"
I="$P/input/case$id"
T="$P/templates"
export PYTHONPATH="$checkout/src:$checkout${PYTHONPATH:+:$PYTHONPATH}"
export FSLOUTPUTTYPE=NIFTI_GZ OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
test -f "$V/public10_20261002/benchmark_fnit.py"

measure() {
  local start end
  start=$(date +%s.%N)
  "$@"
  end=$(date +%s.%N)
  printf '%s %s\n' "$start" "$end" > "$out/start_end_s.txt"
}

case "$stage" in
  prepare)
    test -n "${FNIT_STANDARD_DIR:-}" && test -n "${FNIT_SYNTHSTRIP_WEIGHTS:-}"
    python "$here/inputs.py" --root "$P" --case "$3" --standard "$FNIT_STANDARD_DIR" \
      --weights "$FNIT_SYNTHSTRIP_WEIGHTS"
    ;;
  gpu-tbss|gpu-mmorf)
    unset FS_LICENSE
    branch=${stage#gpu-}
    gpu=${FNIT_GPU_INDEX:?Supply the physical H200 GPU index}
    [[ "$gpu" =~ ^[0-9]+$ ]]
    out="$P/$stage-$id"
    test -f "$I/input.ready"
    test ! -e "$out"
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_NUM_THREADS=2
    V="$V/public10_20261002"
    if [[ "$branch" == tbss ]]; then
      opts=(--fa-skeleton "$T/FMRIB58_FA-skeleton_1mm.nii.gz")
    else
      opts=(--t1-template "$T/MNI152_T1_1mm_brain.nii.gz" \
        --tensor-template "$T/FSL_HCP1065_tensor_1mm.nii.gz")
    fi
    exec 8>"/tmp/fnit-gpu-$gpu.lock"
    while true; do
      flock 8
      info=$(nvidia-smi -i "$gpu" --query-gpu=name,utilization.gpu,memory.free --format=csv,noheader,nounits)
      IFS=, read -r model busy free <<< "$info"
      [[ "$model" == *H200* ]] || exit 2
      if ((busy < 24 && free > 32000)); then
        sleep 1
        busy=$(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
        if ((busy < 24)); then break; fi
      fi
      flock -u 8
      sleep 4
    done
    mkdir "$out"
    export CUDA_VISIBLE_DEVICES=$gpu
    measure python -u "$V/benchmark_fnit.py" \
      --case-id "case$id" \
      --backend "$branch" \
      --raw-dir "$I/raw" \
      --output-dir "$out/result" \
      --t1 "$I/T1w.nii.gz" \
      --report "$out/report.json" \
      --fa-template "$T/FMRIB58_FA_1mm.nii.gz" "${opts[@]}" \
      --synthstrip-weights "$T/synthstrip.1.pt" \
      --source-commit "$(git -C "$checkout" rev-parse HEAD)" \
      --device cuda:0 \
      --threads 4 \
      --eddy-gp-seed 12345 \
      --memory-limit-bytes 20000000000
    ;;
  ref-tbss|ref-mmorf)
    test -s "${FS_LICENSE:-}" && test -f "${FREESURFER_HOME:-}/python/scripts/mri_synthstrip" || exit 2
    test -x "${FNIT_AMICO_PYTHON:-}" && test -f "${FSLDIR:-}/etc/flirtsch/b02b0.cnf" || exit 2
    test -f "$I/input.ready"
    test -x "${FNIT_FS_GPU_PYTHON:?}" && test -n "${FNIT_FSL_GPU_LIBS:?}" || exit 2
    if [[ "$stage" == ref-tbss ]]; then
      test -x "${FNIT_EDDY_CUDA:?}" || exit 2
    else
      test -x "${FNIT_MMORF_CUDA:?}" || exit 2
    fi
    : "${FNIT_GPU_INDEX:?Supply the H200 index}"
    export PATH="$FSLDIR/bin:$PATH"
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 FSL_NUM_THREADS=8
    out="$P/$stage-$id"
    mkdir "$out"
    export HOME="$out/home" XDG_CACHE_HOME="$out/cache" TMPDIR="$out/tmp" MPLCONFIGDIR="$out/mpl"
    mkdir "$HOME" "$XDG_CACHE_HOME" "$TMPDIR" "$MPLCONFIGDIR"
    cd "$out"
    python "$here/build_reference.py" "$V/public10_20261002" "$out/drivers"
    if [[ "$stage" == ref-tbss ]]; then
      measure "$FNIT_AMICO_PYTHON" -IBu "$out/drivers/raw.py" \
      --case-id "case$id" \
      --registration-backend tbss \
      --raw-dir "$I/raw" \
      --output-dir "$out/reference" \
      --fsl-dir "$FSLDIR" \
      --topup-config "$FSLDIR/etc/flirtsch/b02b0.cnf" \
      --fa-reference "$T/FMRIB58_FA_1mm.nii.gz" \
      --fa-skeleton "$T/FMRIB58_FA-skeleton_1mm.nii.gz" \
      --config-prefix "$checkout/src/fnit/dmri_pipeline/assets/oxford" \
      --amico-runner "$V/run_official_amico.py" \
      --tbss-runner "$V/run_official_tbss.sh" \
      --report "$out/report.json" \
      --seed 12345 \
      --threads 8 \
      --brain-extractor synthstrip --synthstrip-gpu \
      --synthstrip-command "$FREESURFER_HOME/python/scripts/mri_synthstrip" \
      --synthstrip-weights "$T/synthstrip.1.pt"
    else
      shared="$P/ref-tbss-$id/reference"
      test -s "$shared/native_ready.json"
      mkdir "$out/reference"
      for subdir in native topup eddy; do
        ln -s "$shared/$subdir" "$out/reference/$subdir"
      done
      measure "$FNIT_AMICO_PYTHON" -IBu "$out/drivers/registration.py" \
      --native-dir "$shared/native" \
      --t1 "$I/T1w.nii.gz" \
      --fa-reference "$T/FMRIB58_FA_1mm.nii.gz" \
      --t1-reference "$T/MNI152_T1_1mm_brain.nii.gz" \
      --tensor-reference "$T/FSL_HCP1065_tensor_1mm.nii.gz" \
      --output-dir "$out/reference/mmorf" \
      --fsl-dir "$FSLDIR" \
      --synthstrip-command "$FREESURFER_HOME/python/scripts/mri_synthstrip" \
      --synthstrip-weights "$T/synthstrip.1.pt" \
      --threads 8
    fi
    ;;
  verify)
    for branch in tbss mmorf; do
      python "$here/score117.py" --root "$P" --gpu "gpu-$branch-$id" --reference "ref-$branch-$id" \
        --shared "ref-tbss-$id" --branch "$branch" --case "$3" --out "$P/check-$branch-$id.json"
    done
    ;;
  *) exit 2 ;;
esac
