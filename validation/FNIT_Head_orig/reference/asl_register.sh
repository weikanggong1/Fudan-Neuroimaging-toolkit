#!/usr/bin/env bash
# Register a verified ASL reference to native T1. MNI publication is separate.
set -Eeuo pipefail
umask 077
: "${OUT:?}" "${FSLDIR:?}" "${HPIPE_PYTHON:?}" "${T1:?}" "${T1MASK:?}" "${T1BRAIN:?}"
[[ "$OUT" = /* && "$OUT" != / && "$FSLDIR" = /* ]] || exit 2
export FSLOUTPUTTYPE=NIFTI_GZ LC_ALL=C PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$FSLDIR/share/fsl/bin:$PATH:$FSLDIR/bin"
here=$(cd "$(dirname "$0")" && pwd -P)
exec "$HPIPE_PYTHON" -B "$here/mni_asl.py" --register "$OUT"
