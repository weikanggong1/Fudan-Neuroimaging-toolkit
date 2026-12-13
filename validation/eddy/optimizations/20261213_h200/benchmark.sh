#!/usr/bin/env bash
# Run from any directory. CUDA_VISIBLE_DEVICES selects one physical GPU.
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
baseline=760d6eea8b92750520e550832e6e720bbfbde445
git -C "$root" cat-file -e "$baseline^{commit}"
export PYTHONPATH="$root/src:$root"
export FSLOUTPUTTYPE=NIFTI_GZ OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir "$work"
mkdir "$work/previous"
git -C "$root" archive "$baseline" src | tar -x -C "$work/previous"
options=(--data "$data" --profile)
scoring=(--data "$data" --out "$work/report.json")
if [[ -z "$topup" ]]; then
    threads=${NATIVE_THREADS:-8}
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads python "$v/reference.py" \
        --data "$data" --out "$work/fsl" --threads "$threads"
    scoring+=(--native "$work/fsl" --cpu-fov "$work/cpu-fov")
    count=3
else
    options+=(--default-iterations --topup "$topup")
    count=1
fi
for ((i=1; i<=count; i++)); do
    order=(before after)
    if (( i == 2 )); then order=(after before); fi
    for label in "${order[@]}"; do
        prefix=$root
        if [[ $label == before ]]; then prefix=$work/previous; fi
        PYTHONPATH="$prefix/src:$root" python "$v/measure.py" "${options[@]}" --out "$work/$label-$i"
    done
    scoring+=(--pair "$work/before-$i" "$work/after-$i")
    if [[ -z "$topup" && $i == 1 ]]; then
        python "$v/measure.py" "${options[@]}" --output-fov fsl_cpu --out "$work/cpu-fov"
    fi
done
python "$v/compare.py" "${scoring[@]}"
