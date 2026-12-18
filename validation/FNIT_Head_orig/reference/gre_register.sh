#!/usr/bin/env bash
# HEAD multi-echo GRE. Initialize from scanner geometry, then refine rigidly.
set -euo pipefail
umask 077
code="$(dirname "$(realpath "$0")")"
g="$OUT/gre"
mkdir "$OUT/gre_reg"
cd "$OUT/gre_reg"
export OMP_NUM_THREADS=1
"$HPIPE_PYTHON" - <<'PY'
from pathlib import Path
import hashlib,os,json,numpy as np,nibabel as nb
g=Path(os.environ['OUT'])/'gre'
p=json.loads((g/'provenance.json').read_text())
for name,meta in p['ScannerMaps'].items():
    if name=='QSM_vendor' and (meta.get('Units')!='ppb' or not meta.get('UnitsConfirmed')):
        raise ValueError('QSM in verified ppb required before registration')
    if hashlib.sha256((g/(name+'.nii.gz')).read_bytes()).hexdigest()!=meta.get('OutputSHA256',meta['SourceSHA256']):
        raise ValueError('Mismatched '+name)
a=nb.load(g/'magnitude_rms.nii.gz')
for name in p['ScannerMaps']:
    x=nb.load(g/(name+'.nii.gz'))
    if x.shape!=a.shape or not np.allclose(x.affine,a.affine,rtol=0,atol=.001):
        raise ValueError('Scanner map and GRE reference differ: '+name)
b=nb.load(os.environ['T1'])
def axes(im):
    x=np.diag([*im.header.get_zooms()[:3],1])
    if np.linalg.det(im.affine[:3,:3])>0:
        x[0,3]=(im.shape[0]-1)*x[0,0]
        x[0,0]*=-1
    return x
M=axes(b)@np.linalg.inv(b.affine)@a.affine@np.linalg.inv(axes(a))
np.savetxt('header.mat', M)
PY
flirt -in "$g/magnitude_rms" -ref "$T1" -init header.mat -nosearch -dof 6 -cost normmi \
    -refweight "$T1MASK" -omat gre_to_t1.mat -out mag_t1
convert_xfm -omat t1_to_gre.mat -inverse gre_to_t1.mat
flirt -in "$T1MASK" -ref "$g/magnitude_rms" -applyxfm -init t1_to_gre.mat -interp nearestneighbour -out mask_from_T1
fslmaths "$g/fit_mask" -mas mask_from_T1 valid_brain
fslmaths "$g/magnitude_rms" -mas mask_from_T1 mag_brain
for f in valid_brain magnitude_echo1 magnitude_rms R2star_Hz T2star_ms QSM_vendor SWI_vendor; do
    input="$g/$f.nii.gz"
    method=trilinear
    if [[ $f = valid_brain ]]; then input="$PWD/valid_brain.nii.gz";method=nn;fi
    [[ -s "$input" ]] || continue
    applywarp --in="$input" --ref="$T1" --premat=gre_to_t1.mat --out="${f}_to_T1" --interp="$method" --datatype=float
    applywarp --in="$input" --ref="$MNI2" --premat=gre_to_t1.mat --warp="$T12MNI" --rel --out="${f}_to_MNI" --interp="$method" --datatype=float
    if [[ $f = T2star_ms || $f = QSM_vendor || $f = valid_brain ]]; then
        applywarp --in="$input" --ref="$FSLDIR/data/standard/MNI152_T1_1mm" --premat=gre_to_t1.mat --warp="$T12MNI" --rel --out="${f}_to_MNI1" --interp="$method" --datatype=float
    fi
done
# BIP IDP_all_align_to_T1 measures the already resampled first echo in
# T1 space. Do not apply the GRE affine twice or score the RMS fit here.
flirt -in magnitude_echo1_to_T1 -ref "$T1BRAIN" -refweight "$T1MASK" \
    -schedule "$FSLDIR/etc/flirtsch/measurecost1.sch" > registration_cost_bip.txt
"$HPIPE_PYTHON" "$code/gre_idp.py" --qc "$OUT"

if [[ -f "$g/QSM_vendor.nii.gz" ]]; then
    "$HPIPE_PYTHON" -Bu "$code/qsm_csf.py" --out "$OUT" --tools "$TOOLS"
fi
echo 'Masked GRE/T1 overlays and coverage statistics in gre_reg' > QC.txt
