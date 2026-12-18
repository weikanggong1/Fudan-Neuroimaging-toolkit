#!/usr/bin/env bash
# From the native tensor FA to UKB's 1 mm FA template. Called from an empty tbss/.
set -euo pipefail
cdir=$(cd "$(dirname "$0")" && pwd -P)
config="$TOOLS/ukb_oxford_1_9_2"
"$HPIPE_PYTHON" -B "$cdir/ukb_resources.py" --group tbss --out "$config"
ref="$FSLDIR/data/standard/FMRIB58_FA_1mm.nii.gz"
source_fa="$OUT/dwi/dti_FA.nii.gz"
x=$(fslval "$source_fa" dim1); y=$(fslval "$source_fa" dim2); z=$(fslval "$source_fa" dim3)
fslmaths "$source_fa" -min 1 -ero -roi 1 "$((x-2))" 1 "$((y-2))" 1 "$((z-2))" 0 1 fa
# Weight the brain and distant background, excluding the two-voxel peripheral band.
fslmaths fa -bin mask
fslmaths mask -dilD -dilD -sub 1 -abs -add mask mask -odt char
flirt -ref "$ref" -in fa -inweight mask -omat FA_to_MNI.mat -dof 12
for i in 1 2 3;do
  echo "$(date -Is) Oxford FNIRT stage $i/3"
  case "$i" in
    1) args=(--aff=FA_to_MNI.mat --intout=FA_int --cout=FA_to_MNI_warp_s1);;
    2) args=(--inwarp=FA_to_MNI_warp_s1 --intin=FA_int.txt --cout=FA_to_MNI_warp_s2);;
    3) args=(--inwarp=FA_to_MNI_warp_s2 --intin=FA_int.txt --cout=FA_to_MNI_warp);;
  esac
  fnirt --ref="$ref" --in=fa --config="$config/oxford_s$i.cnf" "${args[@]}" --logout="register_s$i.log"
done
invwarp --rel -w FA_to_MNI_warp -r fa -o MNI_to_FA_warp
fslmaths FA_to_MNI_warp -sqr -Tmean FA_warp_squared
fslstats FA_warp_squared -M -P 50 > FA_to_MNI_warp.msf
applywarp --rel --interp=trilinear -i fa -r "$ref" -w FA_to_MNI_warp -o FA_MNI
fslmaths FA_MNI -bin -mul "$ref" -bin support
fslmaths FA_MNI -mas support FA_MNI
fslmaths "$FSLDIR/data/standard/FMRIB58_FA-skeleton_1mm" -mas support -thr 2000 -bin skeleton
[[ $(fslstats skeleton -V | awk '{print $1}') -gt 100 ]]
sha256sum "$config"/oxford_s{1,2,3}.cnf > oxford_configs.sha256
echo "$(date -Is) Oxford registration completed"
