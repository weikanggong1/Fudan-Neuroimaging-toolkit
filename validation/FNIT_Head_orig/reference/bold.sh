#!/usr/bin/env bash
# HEAD resting BOLD. Called once per subject/session using exported absolute paths.
set -Eeuo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export LC_ALL=C FSLOUTPUTTYPE=NIFTI_GZ PYTHONDONTWRITEBYTECODE=1
die() { echo "bold: $*" >&2; exit 1; }
export BOLD_SDC="${BOLD_SDC:-gre}"
case "$BOLD_SDC" in
  gre)   export FIELD_HZ="${BOLD_FIELDMAP_HZ:?}" FIELD_REF="${BOLD_FIELDMAP_MAG:?}" ;;
  topup) export FIELD_HZ="${DWI_TOPUP_HZ:?}" FIELD_REF="${DWI_TOPUP_REF:?}" ;;
  none) unset FIELD_HZ FIELD_REF
        echo "BOLD: no susceptibility distortion correction. Rigid BBR to T1 and motion correction only for native geometry." ;;
  *) die "BOLD_SDC must be gre, topup or none" ;;
esac
# Empty SBREF means the acquisition did not supply a separate reference.
# A supplied path must resolve successfully, even if a fallback could be made.
export SBREF="${SBREF:-}"
if [[ -n $SBREF ]]; then
    [[ $SBREF =~ ^/[A-Za-z0-9_./+-]+$ && -f $SBREF && -r $SBREF && -s $SBREF ]] || die "invalid explicit SBREF path"
    export BOLD_REFERENCE="$SBREF"
fi
export NTHREADS="${NTHREADS:-1}"
[[ $NTHREADS =~ ^[1-9][0-9]*$ ]] || die "NTHREADS must be positive"
for var in BOLD BOLD_JSON T1 T1BRAIN T1MASK WMSEG T12MNI MNI2 FSLDIR OUT AROMA_DIR FIELD_HZ FIELD_REF; do
    if [[ $BOLD_SDC == none && ( $var == FIELD_HZ || $var == FIELD_REF ) ]]; then continue; fi
    [[ ${!var:-} =~ ^/[A-Za-z0-9_./+-]+$ ]] || die "missing or unsafe absolute path: $var"
    [[ $var == OUT || -r ${!var} ]] || die "unreadable input $var: ${!var}"
    export "$var"
done
PY=$(command -v "${HPIPE_PYTHON:?}") || die "HPIPE_PYTHON not executable"
APY=$(command -v "${AROMA_PYTHON:?}") || die "AROMA_PYTHON not executable"
export PATH="$FSLDIR/bin:$PATH"
for c in epi_reg bet bet2 mcflirt flirt convertwarp convert_xfm applywarp fugue fslmaths fslstats \
        fslinfo fslroi fslmerge fslsplit zeropad melodic fsl_regfilt imcp imtest remove_ext; do
    if [[ $BOLD_SDC == none && ( $c == fugue || $c == convertwarp ) ]]; then continue; fi
    [[ -x "$FSLDIR/bin/$c" ]] || die "FSL program unavailable: $c"
done
command -v bc >/dev/null || die 'epi_reg requires bc'
for f in ICA_AROMA.py ICA_AROMA_functions.py mask_edge.nii.gz mask_csf.nii.gz mask_out.nii.gz; do
    [[ -s "$AROMA_DIR/$f" ]] || die "ICA-AROMA file unavailable: $f"
done
"$APY" -c 'import sys,numpy,future,past; assert sys.version_info.major == 3'
root="$OUT/func"
mkdir -p "$root"
products=(boldref_unwarped.nii.gz boldref_unwarped.json clean_native.nii.gz clean_mni.nii.gz func2t1.mat func_mask.nii.gz sbref_unwarped.nii.gz motion.par confounds.tsv nuisance.tsv nuisance.json qc.json)
for f in "${products[@]}"; do
    [[ ! -e "$root/$f" && ! -L "$root/$f" ]] || die "existing result $root/$f; choose a fresh OUT"
done
run=$(mktemp -d "$root/run.XXXXXXXX")
cd "$run"
echo "BOLD work directory $run"
trap 'echo "bold: failed on line $LINENO in $PWD" >&2' ERR
if [[ -z $SBREF ]]; then
    export BOLD_REFERENCE="$run/boldref_motion_mean.nii.gz"
fi
"$PY" - <<'PY' > params.tsv
import json,os,re,subprocess
from pathlib import Path
import nibabel as nb
import numpy as np
env=os.environ
def check(ok,text):
    if not ok: raise ValueError(text)
def grid(a,b):
    return a.shape[:3]==b.shape[:3] and np.allclose(a.affine,b.affine,atol=.002,rtol=0)
corrected=env['BOLD_SDC']!='none'
fields=('FIELD_HZ','FIELD_REF') if corrected else ()
images={k:nb.load(env[k]) for k in ('BOLD','T1','T1BRAIN','T1MASK','WMSEG','MNI2')+fields}
if env['SBREF']:
    images['SBREF']=nb.load(env['SBREF'])
for k,n in images.items():
    check(len(n.shape)==(4 if k=='BOLD' else 3),k+' dimensionality')
    check(np.isfinite(n.affine).all() and abs(np.linalg.det(n.affine[:3,:3]))>1e-6,k+' affine')
    if n.header['qform_code'] and n.header['sform_code']:
        check(np.allclose(n.get_qform(),n.get_sform(),atol=.05),k+' qform/sform disagree')
if 'SBREF' in images:
    check(grid(images['BOLD'],images['SBREF']),'explicit SBREF grid mismatch')
for a,b in (('T1','T1BRAIN'),('T1','T1MASK'),('T1','WMSEG'))+((fields,) if corrected else ()):
    check(grid(images[a],images[b]),a+' / '+b+' grid mismatch')
std=nb.load(Path(env['FSLDIR'])/'data/standard/MNI152_T1_2mm_brain.nii.gz')
check(grid(images['MNI2'],std),'MNI2 must match FSL MNI152 2mm')
for k in ('edge','csf','out'):
    n=nb.load(Path(env['AROMA_DIR'])/('mask_'+k+'.nii.gz'))
    check(grid(n,std) and np.any(np.asarray(n.dataobj)>0),'AROMA mask '+k)
n=images['BOLD']; meta=json.loads(Path(env['BOLD_JSON']).read_text())
check(str(meta.get('TaskName','')).lower().startswith('rest'),'expected resting-state TaskName')
tr=float(meta['RepetitionTime']);te=float(meta['EchoTime']); pe=meta.get('PhaseEncodingDirection')
check(n.header.get_xyzt_units()[1]=='sec' and 0<te<tr and np.isclose(n.header.get_zooms()[3],tr,atol=1e-4),'TR, TE or NIfTI units')
ees=None
pedir='NA'
if corrected:
    check(isinstance(pe,str),'Missing PhaseEncodingDirection. Confirm this BOLD acquisition before SDC.')
    check(re.fullmatch('[ijk]-?',pe) is not None,'invalid BIDS PhaseEncodingDirection')
    axis='ijk'.index(pe[0]); steps=n.shape[axis]-1
    check(steps>0,'invalid PE matrix dimension')
    check('EffectiveEchoSpacing' in meta or 'TotalReadoutTime' in meta,
          'Missing BOLD EffectiveEchoSpacing and TotalReadoutTime. Do not substitute a DWI or scanner default.')
    ees=float(meta['EffectiveEchoSpacing']) if 'EffectiveEchoSpacing' in meta else float(meta['TotalReadoutTime'])/steps
    check(0<ees<.2 and np.isclose(ees*steps,float(meta.get('TotalReadoutTime',ees*steps)),rtol=.005,atol=1e-6),'inconsistent EPI readout')
    # FSL swaps the voxel X axis internally when the NIfTI affine is right-handed.
    negative=pe.endswith('-') ^ (axis==0 and np.linalg.det(n.affine[:3,:3])>0)
    pedir=('-' if negative else '')+'xyz'[axis]
if env['BOLD_SDC']=='gre':
    sidecar=Path(re.sub(r'\.nii(\.gz)?$','.json',env['FIELD_HZ']))
    field=json.loads(sidecar.read_text())
    check(field.get('Units')=='Hz','GRE requires a direct B0 map in Hz')
    refs=field.get('IntendedFor',[])
    if isinstance(refs,str): refs=[refs]
    if refs: check(Path(env['BOLD']).name in {Path(p).name for p in refs},'GRE IntendedFor misses this BOLD')
for k in fields+('WMSEG','T1MASK'):
    x=np.asanyarray(images[k].dataobj)
    check(np.isfinite(x).all() and np.ptp(x)>0,'nonfinite or constant '+k)
check(n.shape[3]>1,'empty time series')
strength=meta.get('MagneticFieldStrength')
if strength is not None:
    strength=float(strength)
    check(np.isfinite(strength) and strength>0,'invalid MagneticFieldStrength')
record=dict(sdc_applied=corrected,magnetic_field_strength_t=strength,phase_encoding_direction=pe,
            effective_echo_spacing_s=ees,echo_spacing_source=(None if not corrected else 'EffectiveEchoSpacing'
            if 'EffectiveEchoSpacing' in meta else 'TotalReadoutTime/(N_PE-1)'),
            retained_bold_volumes=n.shape[3])
if 'SBREF' in images:
    record.update(reference_source='acquired_sbref',reference_volumes_1based=[],
                  reference_input=Path(env['SBREF']).name)
else:
    # Derive a distorted-space template from the BOLD run, never a BIDS acquisition.
    # Use the actual volume most similar to the temporal median as the rigid target.
    check(n.shape[3]>=30,'need at least 30 BOLD volumes to derive the specified reference')
    block=np.asarray(n.dataobj[...,10:30],dtype=np.float32)
    check(np.isfinite(block).all(),'non-finite source volume in BOLD reference window')
    median=np.median(block,axis=-1)
    check(np.any(median>0),'no positive BOLD signal in reference window')
    roi=median > .20*np.percentile(median[median>0],98)
    y=block[roi]
    norms=np.median(y,axis=0)
    check(np.isfinite(norms).all() and np.all(norms>0),'empty BOLD frame in reference window')
    normalized=y/norms
    scores=np.median(np.abs(normalized-np.median(normalized,axis=1,keepdims=True)),axis=0)
    anchor=int(np.argmin(scores))
    del block,median,roi,y,normalized
    def fsl(*args):
        with open('reference_motion.log','a') as log:
            subprocess.run([str(Path(env['FSLDIR'])/'bin'/args[0]),*args[1:]],
                           check=True,stdout=log,stderr=subprocess.STDOUT)
    fsl('fslroi',env['BOLD'],'reference_window','10','20')
    fsl('mcflirt','-in','reference_window','-refvol',str(anchor),'-out','reference_aligned',
        '-plots','-spline_final')
    rp=np.loadtxt('reference_aligned.par',ndmin=2)
    check(rp.shape==(20,6) and np.isfinite(rp).all(),'invalid BOLD reference motion trace')
    fsl('fslmaths','reference_aligned','-Tmean',env['BOLD_REFERENCE'],'-odt','float')
    images['SBREF']=nb.load(env['BOLD_REFERENCE'])
    check(images['SBREF'].shape==n.shape[:3] and grid(n,images['SBREF']),'derived BOLD reference grid mismatch')
    record.update(reference_source='bold_motion_corrected_mean',reference_volumes_1based=list(range(11,31)),
                  reference_input=Path(env['BOLD']).name,reference_anchor_1based=11+anchor,
                  reference_motion_max_fd_mm=float(np.max(np.sum(np.abs(np.diff(rp,axis=0))*[50,50,50,1,1,1],axis=1))))
reference=np.asanyarray(images['SBREF'].dataobj)
check(np.isfinite(reference).all() and np.ptp(reference)>0,'nonfinite or constant BOLD reference')
Path('reference.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
print(f'{tr:.9f}',(f'{ees:.10f}' if corrected else 'NA'),pedir,n.shape[3],f'{50/tr:.9f}',sep='\t')
PY
IFS=$'\t' read -r tr ees pedir nt hp_sigma < params.tsv
echo "rest BOLD: TR=$tr EES=$ees PE=$pedir N=$nt SDC=$BOLD_SDC REF=$BOLD_REFERENCE"

if [[ $BOLD_SDC == none ]]; then
    epi_reg --epi="$BOLD_REFERENCE" --t1="$T1" --t1brain="$T1BRAIN" --wmseg="$WMSEG" --noclean --out=func2t1
    [[ -s func2t1.mat && -s func2t1.nii.gz ]] || die "epi_reg missing rigid BBR output"
    cp -- "$BOLD_REFERENCE" boldref_unwarped.nii.gz
else
    # epi_reg estimates a rigid affine jointly with field-based BBR. Only the
    # resulting EPI shift field, without the T1 affine, acts on the native grid.
    bet "$FIELD_REF" fmap_brain -R -f 0.35 -m
    fslmaths fmap_brain_mask -ero fmap_inner
    fslmaths "$FIELD_HZ" -mul 6.283185307179586 -mas fmap_inner field_rads -odt float
    epi_reg --epi="$BOLD_REFERENCE" --t1="$T1" --t1brain="$T1BRAIN" --wmseg="$WMSEG" \
        --fmap=field_rads --fmapmag="$FIELD_REF" --fmapmagbrain=fmap_brain \
        --echospacing="$ees" --pedir="$pedir" --noclean --out=func2t1
    for f in func2t1.mat func2t1_fieldmaprads2epi_shift.nii.gz func2t1_warp.nii.gz; do
        [[ -s $f ]] || die "epi_reg missing $f"
    done
    shiftdir="$pedir"
    if [[ $pedir == -* ]]; then shiftdir="${pedir#-}-"; fi
    convertwarp --ref="$BOLD_REFERENCE" --shiftmap=func2t1_fieldmaprads2epi_shift --shiftdir="$shiftdir" --relout --out=sdc
    applywarp --ref="$BOLD_REFERENCE" --in="$BOLD_REFERENCE" --warp=sdc --rel --interp=spline --out=boldref_unwarped
fi
# Compatibility name for existing QC and surface code. Both links are derivatives.
ln boldref_unwarped.nii.gz sbref_unwarped.nii.gz
convert_xfm -omat t12func.mat -inverse func2t1.mat
applywarp --ref="$BOLD_REFERENCE" --in="$T1MASK" --premat=t12func.mat --interp=nn --out=mask_from_t1
bet sbref_unwarped sbref_brain -f .3 -m -R
mcflirt -in "$BOLD" -reffile "$BOLD_REFERENCE" -out motion -mats -plots -report
[[ -s motion.par && -d motion.mat ]] || die "missing motion files"
# Estimate motion in distorted space. Compose each rigid motion with the
# optional static SDC warp and interpolate that original volume just once.
mkdir parts
fslsplit "$BOLD" parts/raw -t
warp_one() {
    local j="$1"
    [[ -s "motion.mat/MAT_$j" ]] || return 1
    if [[ $BOLD_SDC == none ]]; then
        applywarp --in="parts/raw$j" --ref="$BOLD_REFERENCE" --premat="motion.mat/MAT_$j" --interp=spline --out="parts/corr$j"
    else
        applywarp --in="parts/raw$j" --ref="$BOLD_REFERENCE" --premat="motion.mat/MAT_$j" --warp=sdc --rel --interp=spline --out="parts/corr$j"
    fi
    test -s "parts/corr$j.nii.gz"
}
export -f warp_one
export OMP_NUM_THREADS=1
seq -f '%04g' 0 "$((nt-1))" | xargs -n1 -P "$NTHREADS" /bin/bash -e -c 'warp_one "$1"' _
export OMP_NUM_THREADS="$NTHREADS"
fslmerge -tr realigned parts/corr*.nii.gz "$tr"
fslmaths realigned -Tstd -bin -mas mask_from_t1 -bin func_mask
# Use FEAT's single whole-run normalization factor. Keep the HEAD native
# analysis mask separate from FEAT's stricter reference for the median.
scale=$("$PY" - "$here" <<'PY'
from pathlib import Path
import json, os, sys, tempfile
sys.path.insert(0, sys.argv[1])
from bold_qc import feat_scaling
with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="scaling-") as scratch:
    report = feat_scaling(Path.cwd(), os.environ["FSLDIR"], scratch)
Path("intensity_scaling.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
print(report["multiplier"])
PY
)
fslmaths realigned -mas func_mask -mul "$scale" scaled -odt float

# Only the ICA estimation copy is smoothed. Apply the temporal design
# non-aggressively to unsmoothed scaled.nii.gz via AROMA's -md option.
fslmaths scaled -s 2.5479654 -mas func_mask for_ica -odt float
melodic --in=for_ica.nii.gz --outdir=ica --mask=func_mask.nii.gz --tr="$tr" \
    --dim=0 --Ostats --nobet --mmthresh=0.5 --report
for f in ica/melodic_IC.nii.gz ica/melodic_mix ica/melodic_FTmix ica/stats/thresh_zstat1.nii.gz; do
    [[ -s "$f" ]] || die "missing MELODIC result $f"
done
"$APY" -c 'import os,sys,random,runpy,numpy; random.seed(0); numpy.random.seed(0); sys.argv=sys.argv[1:]; sys.path.insert(0,os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$AROMA_DIR/ICA_AROMA.py" -i "$run/scaled.nii.gz" -o "$run/aroma" -md "$run/ica" \
    -mc "$run/motion.par" -m "$run/func_mask.nii.gz" -a "$run/func2t1.mat" -w "$T12MNI" \
    -tr "$tr" -den nonaggr -np
den=aroma/denoised_func_data_nonaggr.nii.gz
[[ -s "$den" && -s aroma/feature_scores.txt && -e aroma/classified_motion_ICs.txt ]] || die 'ICA-AROMA incomplete'
fslmaths "$den" -Tmean den_mean -odt float
fslmaths "$den" -bptf "$hp_sigma" -1 -add den_mean -mas func_mask post_aroma_hp -odt float
# FAST tissue probabilities use the same inverse FLIRT matrix as mask_from_t1.
for tissue in wm csf; do
    index=2
    if [[ $tissue == csf ]]; then index=0; fi
    applywarp --ref=func_mask --in="$OUT/anat/fast/T1_brain_pve_$index.nii.gz" \
        --premat=t12func.mat --interp=trilinear --datatype=float --out="${tissue}_pve"
done
"$PY" "$here/bold_regression.py"
applywarp --in=clean_native --ref="$MNI2" --premat=func2t1.mat --warp="$T12MNI" --rel \
    --interp=spline --out=mni_unmasked
fslmaths mni_unmasked -mas "$MNI2" clean_mni -odt float
applywarp --in=func_mask --ref="$MNI2" --premat=func2t1.mat --warp="$T12MNI" --rel --interp=nn --out=mni_mask
"$PY" - "$here" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from bold_regression import binding
import json,os,nibabel as nb,numpy as np
def check(ok,text):
    if not ok: raise RuntimeError(text)
def img(p):
    return nb.load(p+'.nii.gz')
def arr(p):
    return np.asarray(img(p).dataobj)
n=nb.load(os.environ['BOLD']); nt=n.shape[3]
par=np.loadtxt('motion.par',ndmin=2)
check(par.shape==(nt,6) and np.isfinite(par).all(),'motion mismatch')
mat=np.loadtxt('func2t1.mat')
check(mat.shape==(4,4) and np.isfinite(mat).all() and np.isclose(np.linalg.det(mat[:3,:3]),1,atol=.01),'BBR matrix')
fd=np.r_[0.,np.abs(np.diff(par,axis=0)*[50,50,50,1,1,1]).sum(axis=1)]
a=arr('mask_from_t1')>0;b=arr('sbref_brain_mask')>0;mask=arr('func_mask')>0
check(mask.any() and (a&b).any(),'empty or disjoint masks')
corrected=os.environ['BOLD_SDC']!='none'
shift_p95=None
if corrected:
    shift=arr('func2t1_fieldmaprads2epi_shift')[mask]
    check(np.isfinite(shift).all() and np.ptp(shift)>0,'bad field shift')
    shift_p95=float(np.percentile(abs(shift),95))
else:
    check(not Path('sdc.nii.gz').exists() and not Path('func2t1_fieldmaprads2epi_shift.nii.gz').exists(),'unexpected SDC products')
scores=np.loadtxt('aroma/feature_scores.txt',ndmin=2)
mix=np.loadtxt('ica/melodic_mix',ndmin=2)
check(mix.shape==(nt,len(scores)) and scores.shape[1]==4 and np.isfinite(scores).all() and np.isfinite(mix).all(),'ICA features')
ictext=Path('aroma/classified_motion_ICs.txt').read_text().strip()
bad=[] if not ictext else [int(s) for s in ictext.split(',')]
check(all(1<=i<=len(scores) for i in bad) and len(set(bad))==len(bad),'invalid noise components')
check(img('aroma/melodic_IC_thr_MNI2mm').shape[3]==len(scores),'ICA spatial maps')
for k,r in [('clean_native',n),('clean_mni',nb.load(os.environ['MNI2']))]:
    x=img(k)
    check(x.shape==(*r.shape[:3],nt) and np.allclose(x.affine,r.affine,atol=.002),'output grid '+k)
    check(np.isclose(x.header.get_zooms()[3],n.header.get_zooms()[3],atol=1e-4),'output TR '+k)
    data=np.asanyarray(x.dataobj)
    check(np.isfinite(data).all() and np.ptp(data)>0,'invalid '+k)
    del data
mni=arr('mni_mask')>0; atlas=np.asanyarray(nb.load(os.environ['MNI2']).dataobj)>0
check((atlas&mni).any(),'MNI mask missed brain')
data=arr('clean_native')[mask,:]
sd=data.std(axis=-1)
check((sd>0).any(),'constant cleaned time courses')
tsnr=float(np.median(data.mean(axis=-1)[sd>0]/sd[sd>0]))
dv=np.r_[np.nan,np.sqrt((np.diff(data,axis=1)**2).mean(axis=0))]
np.savetxt('confounds.tsv',np.c_[par,fd,dv],delimiter='\t',fmt='%.8g',comments='',
           header='rot_x\trot_y\trot_z\ttrans_x\ttrans_y\ttrans_z\tfd_mm\tdvars_clean')
q=dict(n_volumes=int(nt),tr_s=float(n.header.get_zooms()[3]),sdc=os.environ['BOLD_SDC'],
       motion_fd_mean_mm=float(fd[1:].mean()),motion_fd_max_mm=float(fd.max()),
       median_temporal_snr=tsnr,mask_dice_sbref_t1=float(2*(a&b).sum()/(a.sum()+b.sum())),
       mni_mask_dice=float(2*(atlas&mni).sum()/(atlas.sum()+mni.sum())),
       abs_shift_voxels_p95=shift_p95,ica_components=len(scores),
       aroma_motion_ics=bad,aroma_mode='nonaggr',hp_sigma_s=50.,ica_fwhm_mm=6.,
       work_dir=Path.cwd().name,manual_qc='Review BBR boundaries, SDC polarity, dropout, ICA components and MNI overlap.')
ref_meta=json.loads(Path('reference.json').read_text())
q.update(ref_meta)
q["nuisance"]=binding(Path.cwd())
q["intensity_scaling"]=json.loads(Path("intensity_scaling.json").read_text())
q['mask_dice_reference_t1']=q['mask_dice_sbref_t1']
ref_meta.update(sdc=os.environ['BOLD_SDC'],description='Unwarped derivative registration target. See reference_source for acquisition provenance.')
if not corrected:
    ref_meta['description']='Native BOLD reference without susceptibility distortion correction. The unwarped filename is retained for compatibility.'
    q['manual_qc']='No susceptibility distortion correction. Inspect residual EPI distortion, cortical alignment, dropout, ICA and MNI overlap.'
Path('boldref_unwarped.json').write_text(json.dumps(ref_meta,indent=2,allow_nan=False)+'\n')
Path('qc.json').write_text(json.dumps(q,indent=2,allow_nan=False)+'\n')
if os.getenv('HEAD_COMPACT') == '1':
    Path('mni_unmasked.nii.gz').unlink(missing_ok=True)
PY
for f in "${products[@]}"; do [[ -s "$f" ]] || die "missing $f"; done
for f in "${products[@]}"; do ln "$run/$f" "$root/$f"; done
echo "BOLD outputs and qc.json available in $root"
