#!/usr/bin/env bash
# HEAD resting-state BOLD. Run after FreeSurfer and bold.sh.
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
for key in SUBJECTS_DIR FS_SUBJECT OUT T1 T1BRAIN HCPPIPEDIR HPIPE_PYTHON; do
    if [[ -z "${!key:-}" ]]; then echo "Missing $key" >&2; exit 2; fi
    export "$key"
done
export SURFACE_REG="${SURFACE_REG:-MSMSulc}"
case "$SURFACE_REG" in
  MSMSulc) : ;;
  FS) ;;
  *) echo "SURFACE_REG must be MSMSulc or FS" >&2; exit 2 ;;
esac
command -v wb_command >/dev/null || { echo "Missing wb_command" >&2; exit 2; }
exec "$HPIPE_PYTHON" "$here/surface.py" "$@"
