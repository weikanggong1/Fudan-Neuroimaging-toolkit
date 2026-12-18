#!/usr/bin/env bash
# Additional FreeSurfer structural IDPs, following Oxford FBP bb_FS_segm.
# Run only after recon-all. A private copy keeps the original FS tree read-only.
set -Eeuo pipefail
umask 077
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
die() { printf 'fs_extra: %s\n' "$*" >&2; exit 1; }
need() { [[ -f "$1" && -r "$1" && -s "$1" ]] || die "missing or empty $1"; }
mode="${1:-all}"
case "$mode" in
  all|--check|thalamus|brainstem|hippoamyg) ;;
  *) die 'usage: bash fs_extra.sh [--check|all|thalamus|brainstem|hippoamyg]' ;;
esac
for key in OUT SUBJECTS_DIR FREESURFER_HOME; do
    [[ ${!key:-} =~ ^/[A-Za-z0-9_./+-]+$ ]] || die "absolute $key without spaces required"
done
id="${FS_SUBJECT:?}"
[[ "$id" =~ ^[A-Za-z0-9][A-Za-z0-9_.+-]*$ ]] || die 'invalid FS_SUBJECT'
[[ $OUT != / && -d "$OUT" ]] || die 'expected an existing derivative visit'
src="$SUBJECTS_DIR/$id"
fs="$FREESURFER_HOME"
extra="$OUT/fs_extra"
copy="$extra/subjects/$id"
[[ -f "$src/scripts/recon-all.done" ]] || die "missing recon-all.done in $src"
[[ ! -L "$extra" && ! -L "$extra/subjects" && ! -L "$copy" ]] || die 'unexpected output symlink'
[[ "$(realpath -m "$extra")/" != "$(realpath "$src")/"* ]] || die 'output must be outside the main subject'
need "$fs/MCRv84/bin/glnxa64/libmwlaunchermain.so"
for t in tcsh awk flock sha256sum; do command -v "$t" >/dev/null || die "missing $t"; done
inputs=(wmparc.mgz norm.mgz aseg.mgz transforms/talairach.xfm)
if [[ -e "$src/mri/FLAIR.mgz" ]]; then
    inputs+=(nu.mgz FLAIR.mgz)
    ha=segmentHA_T2.sh
    wrapper=run_segmentSubjectT1T2_autoEstimateAlveusML.sh
    flavor=T1-AN
else
    ha=segmentHA_T1.sh
    wrapper=run_segmentSubjectT1_autoEstimateAlveusML.sh
    flavor=T1
fi
for input in "${inputs[@]}"; do need "$src/mri/$input"; done
for cmd in checkMCR.sh fs_run_from_mcr mri_convert mri_vol2vol; do
    [[ -x "$fs/bin/$cmd" ]] || die "missing $cmd"
done
for module in thalamus brainstem hippoamyg; do
    [[ "$mode" == all || "$mode" == --check || "$mode" == "$module" ]] || continue
    case "$module" in
        thalamus) atlas=ThalamicNuclei; commands=(segmentThalamicNuclei.sh run_SegmentThalamicNuclei.sh) ;;
        brainstem) atlas=BrainstemSS; commands=(segmentBS.sh run_SegmentSubject.sh) ;;
        hippoamyg) atlas=HippoSF; commands=("$ha" "$wrapper")
            [[ "$flavor" != T1-AN ]] || commands+=(mri_robust_register) ;;
    esac
    for cmd in "${commands[@]}"; do [[ -x "$fs/bin/$cmd" ]] || die "missing $fs/bin/$cmd"; done
    for item in AtlasMesh.gz AtlasDump.mgz compressionLookupTable.txt; do
        need "$fs/average/$atlas/atlas/$item"
    done
done
echo "FS input verified; hippocampal and amygdala protocol = $flavor"
if [[ "$mode" == --check ]]; then exit 0; fi
if [[ -r "$fs/SetUpFreeSurfer.sh" ]]; then
    set --
    set +u
    set +o pipefail
    source "$fs/SetUpFreeSurfer.sh" || die 'FreeSurfer setup failed'
    set -uo pipefail
fi
export FREESURFER_HOME="$fs" PATH="$fs/bin:$PATH" SUBJECTS_DIR="$extra/subjects"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="${NTHREADS:-1}" OMP_NUM_THREADS="${NTHREADS:-1}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$extra"
exec 9>"$extra/.lock"
flock -n 9 || die 'another segmentation is running'
if [[ ! -e "$copy" ]]; then
    mkdir -p "$copy/mri/transforms" "$copy/scripts" "$copy/stats" "$extra/logs" "$extra/tmp" "$extra/mcr"
    for input in "${inputs[@]}"; do
        cp -L -- "$src/mri/$input" "$copy/mri/$input"
        [[ ! "$copy/mri/$input" -ef "$src/mri/$input" ]] || die 'source must remain independent'
    done
    (cd "$src/mri" && sha256sum -- "${inputs[@]}") > "$copy/scripts/head_input.sha256"
    printf '%s\n' "$flavor" > "$copy/scripts/head_mode"
fi
need "$copy/scripts/head_input.sha256"
[[ "$(cat "$copy/scripts/head_mode")" == "$flavor" ]] || die 'FLAIR status changed since copying'
for dir in "$copy/mri" "$copy/stats" "$copy/scripts" "$copy/mri/transforms" "$extra/tmp" "$extra/mcr" "$extra/logs"; do
    [[ -d "$dir" && ! -L "$dir" ]] || die "invalid staging directory: $dir"
done
for root in "$src/mri" "$copy/mri"; do
    (cd "$root"; sha256sum --quiet --check "$copy/scripts/head_input.sha256") || die 'input digest mismatch'
done
export TMPDIR="$extra/tmp" MCR_CACHE_ROOT="$extra/mcr"
cd "$extra"
verify_table() {
    local f="$1" expected="$2" total="$3"
    need "$f"
    awk -v n="$expected" -v required="$total" '
        NF==0 {next}
        NF!=2 || $2 !~ /^[+]?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ {bad=1;next}
        {key=$1; gsub(/_/,"-",key); if(seen[key]++) bad=1; count++; if(key ~ required && $2>0) whole++}
        # New atlas builds may list additional thalamic nuclei. The extractor
        # joins by hemisphere and label, never by position in that file.
        END {if (bad || (n==52 ? count<n : count!=n) || whole!=(n==52 ? 2 : 1)) exit 1}
    ' "$f" || die "unexpected subregion table: $f"
}
run_stage() {
    local stage="$1" marker="$copy/scripts/head_$1.ok" log="$extra/logs/$1.log"
    shift
    if [[ ! -f "$marker" ]]; then
        [[ ! -e "$log" ]] || die "previous $stage attempt retained; inspect $log"
        echo "Running $stage in copied subject"
        "$@" >"$log" 2>&1 || die "$stage failed; inspect $log"
    fi
    case "$stage" in
        thalamus) verify_table "$copy/mri/ThalamicNuclei.v12.T1.volumes.txt" 52 '^(Left|Right)-Whole-thalamus$' ;;
        brainstem) verify_table "$copy/mri/brainstemSsVolumes.v12.txt" 5 '^Whole-brainstem$' ;;
        hippoamyg)
            for hemi in lh rh; do
                verify_table "$copy/mri/$hemi.hippoSfVolumes-$flavor.v21.txt" 22 '^Whole-hippocampus$'
                verify_table "$copy/mri/$hemi.amygNucVolumes-$flavor.v21.txt" 10 '^Whole-amygdala$'
            done ;;
    esac
    if [[ ! -f "$marker" ]]; then printf 'verified\n' > "$marker"; fi
    echo "Validated $stage"
}
if [[ "$mode" == all || "$mode" == thalamus ]]; then
    run_stage thalamus "$fs/bin/segmentThalamicNuclei.sh" "$id"
fi
if [[ "$mode" == all || "$mode" == brainstem ]]; then
    run_stage brainstem "$fs/bin/segmentBS.sh" "$id"
fi
if [[ "$mode" == all || "$mode" == hippoamyg ]]; then
    if [[ "$flavor" == T1-AN ]]; then
        run_stage hippoamyg "$fs/bin/$ha" "$id" "$copy/mri/FLAIR.mgz" AN 1
    else
        run_stage hippoamyg "$fs/bin/$ha" "$id"
    fi
fi
