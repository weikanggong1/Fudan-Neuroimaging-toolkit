#!/usr/bin/env bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export FSLDIR="${FSLDIR:?Set FSLDIR for independent validation}" FSLOUTPUTTYPE=NIFTI_GZ FSLMULTIFILEQUIT=TRUE
export PATH="$FSLDIR/bin:$PATH"
export CUDA_VISIBLE_DEVICES=
out=$1
inroot=$2
config=$3
ref="$FSLDIR/data/standard/FMRIB58_FA_1mm.nii.gz"
target="$FSLDIR/data/standard/MNI152_T1_2mm.nii.gz"
skeleton="$FSLDIR/data/standard/FMRIB58_FA-skeleton_1mm.nii.gz"
mkdir -p "$out"
(cd "$inroot"; sha256sum --quiet -c input.sha256)
(cd "$config"; sha256sum --quiet -c - <<'SUM'
3df6320e97300f9cef8a77b6c7c6306b8256351d5a7022d9966c076f24747227  oxford_s1.cnf
b2fe418169f8ce1dde5e277a09e8edcdb6a0dc3f3065972ae69404020ef639ec  oxford_s2.cnf
9d304dfd224b8e48f20364dcce77c7618722cf3a9bcd40d764a6d25ee8020eaf  oxford_s3.cnf
SUM
)
process_one(){
 local id="$1"
 local files=("$inroot"/batch*/"$id"/FNIT_dtifit/1)
 test "${#files[@]}" -eq 1
 local src="${files[0]}"
 test -f "$src/fnit_FA.nii.gz"
 mkdir -p "$out/$id"
 cd "$out/$id"
 exec >run.log 2>&1
 test ! -s COMPLETE || exit 0
 sha256sum "$src"/fnit_{FA,MD,MO,L1,L2,L3}.nii.gz "$ref" "$target" "$skeleton" "$config"/oxford_s{1,2,3}.cnf >inputs.sha256
 local fa="$src/fnit_FA.nii.gz"
 local x y z
 date +%s.%N >times
 x=$(fslval "$fa" dim1); y=$(fslval "$fa" dim2); z=$(fslval "$fa" dim3)
 fslmaths "$fa" -min 1 -ero -roi 1 "$x" 1 "$y" 1 "$z" 0 1 fa
 fslmaths fa -bin mask
 fslmaths mask -dilD -dilD -sub 1 -abs -add mask mask -odt char
 date +%s.%N >>times
 flirt -ref "$ref" -in fa -inweight mask -omat affine.mat -dof 12
 date +%s.%N >>times
 fnirt --ref="$ref" --in=fa --config="$config/oxford_s1.cnf" --aff=affine.mat --intout=intensity --cout=s1 --logout=stage1.log
 date +%s.%N >>times
 fnirt --ref="$ref" --in=fa --config="$config/oxford_s2.cnf" --inwarp=s1 --intin=intensity.txt --cout=s2 --logout=stage2.log
 date +%s.%N >>times
 fnirt --ref="$ref" --in=fa --config="$config/oxford_s3.cnf" --inwarp=s2 --intin=intensity.txt --cout=warp --logout=stage3.log
 date +%s.%N >>times
 for k in FA MD MO L1 L2 L3;do
    f="$src/fnit_$k.nii.gz"
    if [ "$k" = FA ];then f=fa;fi
    applywarp -i "$f" --ref="$ref" -w warp --rel --interp=trilinear -o "${k}_1"
 done
 fslmaths FA_1 -bin -mul "$ref" -bin support
 fslmaths FA_1 -mas support FA_1
 fslmaths "$skeleton" -mas support -thr 2000 -bin skeleton
 for k in FA MD MO L1 L2 L3;do
   fslmaths "${k}_1" -mas skeleton "${k}_skel"
 done
 date +%s.%N >>times
 for k in FA MD MO L1 L2 L3;do
   applywarp -i "$src/fnit_$k.nii.gz" --ref="$target" -w warp --rel --interp=trilinear -o "${k}_2"
 done
 date +%s.%N >>times
 sha256sum --quiet -c inputs.sha256
 sha256sum *.nii.gz affine.mat intensity.txt >outputs.sha256
 date -Is >COMPLETE
}
pids=()
cases=("$inroot"/batch*/*/FNIT_dtifit/1)
test "${#cases[@]}" -eq 10
for path in "${cases[@]}";do
  subject=$(basename "$(dirname "$(dirname "$path")")")
  (process_one "$subject") &
  pids+=("$!")
done
status=0
for p in "${pids[@]}";do wait "$p" || status=1;done
exit "$status"
