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
gpu=${CUDA_VISIBLE_DEVICES:?choose one physical H200 index}
[[ $gpu =~ ^[0-9]+$ ]] || { echo "Select one physical GPU index" >&2; exit 2; }
exec 8>"/tmp/fnit-gpu-$gpu.lock"
flock -w 1200 8
for check in 1 2; do
    read -r busy free < <(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu,memory.free \
        --format=csv,noheader,nounits | tr -d ',')
    if (( busy >= 24 || free <= 32000 )); then
        echo "GPU $gpu is busy" >&2
        exit 1
    fi
    sleep 1
done
mkdir "$work"
options=(--data "$data" --profile)
scoring=(--data "$data" --out "$work/report.json")
if [[ -z "$topup" ]]; then
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FSL_NUM_THREADS=1 \
        python "$v/reference.py" --data "$data" --out "$work/fsl"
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
