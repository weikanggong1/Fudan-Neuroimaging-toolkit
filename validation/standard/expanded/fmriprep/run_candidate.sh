#!/usr/bin/env bash
# Measure one previously unprocessed ds000114 case on an explicitly selected H200.
set -euo pipefail
umask 077
root=$(realpath "${1:?benchmark root}")
sequence=${2:?sequence2 or sequence3}
subject=${3:?sub-01 to sub-10}
gpu=${4:?physical GPU index}
cores=${5:?two CPU cores, e.g. 0-1}
[[ "$sequence" =~ ^sequence[23]$ && "$subject" =~ ^sub-(0[1-9]|10)$ && "$gpu" =~ ^[0-9]+$ ]]
[[ "$cores" =~ ^[0-9]+[-,][0-9]+$ ]]
here=$(cd "$(dirname "$0")" && pwd -P)
out="$root/runs/finish2226/fmri"
logs="$root/logs/finish2226/fmri"
mkdir -p "$out/$sequence" "$logs"
exec 8>>"$logs/driver.lock"
flock -n 8 || exit 3
exec 9>>"/tmp/fnit-gpu-$gpu.lock"
flock -n 9 || exit 4
for case_dir in "$out"/sequence[23]/"$subject"; do
    [[ ! -e "$case_dir" ]] || exit 5
done
log="$logs/$sequence-$subject"
[[ ! -e "$log.exit" && ! -e "$log.log" ]] || exit 6
for attempt in 1 2; do
    read -r util free model < <(nvidia-smi -i "$gpu" --query-gpu=utilization.gpu,memory.free,name --format=csv,noheader,nounits | tr -d ',')
    [[ "$model" == "NVIDIA H200" ]] && ((util < 20 && free >= 35000)) || exit 7
    if ((attempt == 1)); then sleep 2; fi
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE NUMBA_NUM_THREADS=1
export FNIT_WEIGHTS_DIR="$root/assets/standard_v1" FNIT_WEIGHTS="$root/assets/standard_v1"
export NUMBA_CACHE_DIR="$out/cache/numba" TRITON_CACHE_DIR="$out/cache/triton" MPLCONFIGDIR="$out/cache/mpl"
export HOME="$out/cache/home" TMPDIR="$out/cache/tmp" LC_ALL=C.UTF-8
mkdir -p "$NUMBA_CACHE_DIR" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" "$HOME" "$TMPDIR"
unset FS_LICENSE FREESURFER_HOME SUBJECTS_DIR FSLDIR
echo "$(date -Is) launching $subject gpu=$gpu" >> "$logs/$sequence.log"
rc=0
start=$(date +%s%N)
nice -n 15 taskset -c "$cores" python -B -P -u "$here/current_fmri.py" \
    --root "$root" --out "$out/$sequence" --subject "$subject" >"$log.log" 2>&1 || rc=$?
end=$(date +%s%N)
echo "$(date -Is) $subject exit=$rc process_ns=$((end-start))" >> "$logs/$sequence.log"
echo "$rc" > "$log.exit"
exit "$rc"
