#!/usr/bin/env bash
# Usage: bash run_all.sh cases.json results [1 3 ...]
# MRTRIX_BIN and FREESURFER_LUT are used only by the two reference commands.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
manifest=${1:?provide a JSON case manifest}
output=${2:?provide a fresh output directory}
shift 2
: "${MRTRIX_BIN:?provide the independent MRtrix3 bin directory}"
: "${FREESURFER_LUT:?provide the reference FreeSurferColorLUT.txt}"
test -x "$MRTRIX_BIN/tckgen"
test -s "$FREESURFER_LUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
common=(--manifest "$manifest" --output "$output")
subset=()
if (( $# ));then subset=(--cases "$@");fi
reference=(--reference-bin "$MRTRIX_BIN" --lut "$FREESURFER_LUT")
if [[ -n "${REFERENCE_PYTHON:-}" ]];then reference+=(--reference-python "$REFERENCE_PYTHON");fi
python "$here/run.py" independent "${common[@]}" "${subset[@]}"
python "$here/../reference.py" "${common[@]}" "${reference[@]}" "${subset[@]}"
python "$here/repeat.py" "${common[@]}" "${reference[@]}" "${subset[@]}"
python "$here/score.py" "$output/reference" "$output/independent" "$output/results.json" --repeat "$output/repeat" "${subset[@]}"
if (( $# == 0 ));then
    python "$here/figure.py" "$output" "$manifest"
fi
