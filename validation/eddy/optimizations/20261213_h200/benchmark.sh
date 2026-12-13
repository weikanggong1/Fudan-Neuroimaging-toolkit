#!/usr/bin/env bash
# Run from a checkout. CUDA_VISIBLE_DEVICES selects one physical GPU.
set -euo pipefail
if (( $# != 2 && $# != 3 )); then
    echo "usage: bash benchmark.sh DATA NEW_WORK_DIR [TOPUP_PREFIX]" >&2
    exit 2
fi
data=$(realpath "$1")
work=$(realpath -m "$2")
topup=${3:-}
v=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$v/../../../.." && pwd)
export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
export FSLOUTPUTTYPE=NIFTI_GZ OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir "$work"
options=(--data "$data" --profile)
scoring=(--data "$data" --out "$work/report.json")
if [[ -z "$topup" ]]; then
    threads=${NATIVE_THREADS:-8}
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads \
        python "$v/reference.py" --data "$data" --out "$work/fsl" --threads "$threads"
    scoring+=(--native "$work/fsl" --cpu-fov "$work/cpu-fov")
    count=3
else
    options+=(--default-iterations --topup "$topup")
    scoring+=(--topup "$topup")
    count=1
fi
for ((i=1; i<=count; i++)); do
    python "$v/measure.py" "${options[@]}" --out "$work/current-$i"
    scoring+=(--candidate "$work/current-$i")
done
if [[ -z "$topup" ]]; then
    python "$v/measure.py" "${options[@]}" --output-fov fsl_cpu --out "$work/cpu-fov"
fi
python "$v/compare.py" "${scoring[@]}"
