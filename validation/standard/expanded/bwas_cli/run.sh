#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 5 ]]; then
    echo "Usage: bash run.sh DATA TOOLBOX NEW_OUTPUT REFERENCE_PYTHON H200_ID" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
data=$1
toolbox=$2
output=$3
ref_python=$4
gpu=$5
[[ $gpu =~ ^[0-9]+$ ]] && [[ -d $data && -d $toolbox && -x $ref_python ]] || exit 2
mkdir -- "$output"
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
    PYTHONPATH="" "$ref_python" -B "$here/reference_cli.py" \
    --data "$data" --toolbox "$toolbox" --out "$output/original"
CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4 \
    PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}" python -B "$here/candidate.py" \
    --data "$data" --out "$output/fnit"
CUDA_VISIBLE_DEVICES="" python -B "$here/score.py" --original "$output/original" \
    --candidate "$output/fnit" --out "$output/result.json"
