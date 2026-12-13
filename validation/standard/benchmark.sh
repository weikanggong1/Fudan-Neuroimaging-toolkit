#!/usr/bin/env bash
# Use the current checkout, keeping relative input paths relative to the caller.
set -euo pipefail
umask 077
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"

if [[ "${1:-}" == --list ]]; then
    exec python -m validation.standard.run "$@"
fi

# The measured host needs eager execution for BEDPOSTX. Honour local overrides.
export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
defaults=()
if [[ -n "${DATA:-}" ]]; then
    defaults+=(--data "$DATA")
fi
if [[ -n "${OUT:-}" ]]; then
    defaults+=(--out "$OUT/recheck_$(date +%Y%m%d_%H%M%S)_$$")
fi
if [[ -n "${FNIT_BENCH_INPUTS:-}" ]]; then
    defaults+=(--inputs "$FNIT_BENCH_INPUTS")
fi
if [[ -n "${FS_REFERENCE:-}" ]]; then
    defaults+=(--fs-reference "$FS_REFERENCE")
fi
if [[ -n "${FNIT_BENCH_EXTRAS:-}" ]]; then
    defaults+=(--extras "$FNIT_BENCH_EXTRAS")
fi
if [[ -n "${FNIT_BENCH_EDDY_SUBSET:-}" ]]; then
    defaults+=(--eddy-subset "$FNIT_BENCH_EDDY_SUBSET")
fi
if [[ -n "${FNIT_BENCH_GPU_LOCK:-}" ]]; then
    defaults+=(--gpu-lock "$FNIT_BENCH_GPU_LOCK")
fi
exec python -u -m validation.standard.suite "${defaults[@]}" "$@"
