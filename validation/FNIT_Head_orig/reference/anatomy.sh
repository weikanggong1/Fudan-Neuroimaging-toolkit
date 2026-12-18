#!/usr/bin/env bash
# HEAD v3: full-brain T1 required; T2w and FLAIR are independent optional branches.
# No gradient unwarping. Never modify the source images or an existing run.
set -Eeuo pipefail
umask 077
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export LC_ALL=C FSLOUTPUTTYPE=NIFTI_GZ PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
die() { echo "anatomy: $*" >&2; exit 1; }
need() { local f; for f in "$@"; do [[ -s "$f" && -r "$f" ]] || die "missing or empty: $f"; done; }
absolute() {
    local k
    for k in "$@"; do
        [[ ${!k:-} =~ ^/[A-Za-z0-9_./+-]+$ ]] || die "expected an absolute path without whitespace: $k"
        export "$k"
    done
}
fsltools() {
    local t
    for t in "$@"; do [[ -x "$FSLDIR/bin/$t" ]] || die "missing FSL executable: $t"; done
}
new_dir() {
    [[ ! -e "$1" && ! -L "$1" ]] || die "output exists, retain it and choose a fresh destination: $1"
    mkdir "$1"
    cd "$1"
}
absolute OUT FSLDIR
[[ $OUT != / ]] || die "invalid OUT"
PY=$(command -v "${HPIPE_PYTHON:?}") || die "HPIPE_PYTHON unavailable"
export NTHREADS="${NTHREADS:-1}" ANAT_MM="${ANAT_MM:-1.0}"
[[ $NTHREADS =~ ^[1-9][0-9]*$ ]] || die "NTHREADS must be a positive integer"
export OMP_NUM_THREADS="$NTHREADS" ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$NTHREADS"
export PATH="$FSLDIR/bin:$PATH"
anat="$OUT/anat"
std="$FSLDIR/data/standard"

prepare_grid() {
    # All secondary images get their own working grid before estimating rigid registration.
    "$PY" - "$1" "$2" <<'PY'
import json, os, sys
from pathlib import Path
import nibabel as nb
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

def fsl_axes(im):
    scale=np.diag([*im.header.get_zooms()[:3],1.]).astype(float)
    if np.linalg.det(im.affine[:3,:3])>0:
        scale[0,3]=(im.shape[0]-1)*scale[0,0]
        scale[0,0]*=-1
    return scale

def grid(name,key):
    raw=nb.load(os.environ[key])
    if len(raw.shape)!=3 or (not raw.header['sform_code'] and not raw.header['qform_code']):
        raise ValueError('Need a 3D NIfTI with a spatial transform: '+key)
    if not np.isfinite(raw.affine).all() or abs(np.linalg.det(raw.affine[:3,:3]))<1e-8:
        raise ValueError('Invalid affine: '+key)
    x=nb.as_closest_canonical(raw)
    if nb.aff2axcodes(x.affine)!=('R','A','S'):
        raise ValueError('Cannot determine RAS orientation for '+key)
    orig_spacing=nb.affines.voxel_sizes(x.affine)
    shape=np.ceil(np.round(np.array(x.shape)*orig_spacing/mm,4)).astype(int)
    aff=nb.affines.rescale_affine(x.affine,x.shape,[mm]*3,shape)
    aff[:3,3]=nb.affines.apply_affine(x.affine,(np.array(x.shape)-1)/2)-aff[:3,:3]@((shape-1)/2)
    vox=np.linalg.inv(x.affine)@aff
    data=x.get_fdata(dtype=np.float32,caching='unchanged')
    if not np.isfinite(data).all() or data.max()<=0:
        raise ValueError('Empty or nonfinite image: '+key)
    sigma=np.sqrt(np.maximum((mm/orig_spacing)**2-1,0))/np.sqrt(8*np.log(2))
    gaussian_filter(data,sigma,mode='nearest',output=data)
    down=affine_transform(data,vox[:3,:3],offset=vox[:3,3],output_shape=tuple(shape),
                          mode='nearest',order=1,prefilter=False)
    img=nb.Nifti1Image(down,aff)
    img.header.set_xyzt_units('mm')
    img.set_qform(aff,1); img.set_sform(aff,1)
    nb.save(img,name+'_iso.nii.gz')
    raw2iso=fsl_axes(img)@np.linalg.inv(img.affine)@raw.affine@np.linalg.inv(fsl_axes(raw))
    np.savetxt(name+'_raw_to_iso.mat',raw2iso,fmt='%.12g')
    np.savetxt(name+'_iso_to_raw.mat',np.linalg.inv(raw2iso),fmt='%.12g')
    return dict(input=Path(os.environ[key]).name,shape_raw=raw.shape,shape_iso=img.shape,
                spacing_raw_mm=nb.affines.voxel_sizes(raw.affine).tolist(),
                smoothing_sigma_source_voxels=sigma.tolist())

mm=float(os.environ['ANAT_MM'])
if mm not in (0.8,1.): raise ValueError('ANAT_MM must be 1 or 0.8')
std=nb.load(os.path.join(os.environ['FSLDIR'],'data','standard','MNI152_T1_2mm.nii.gz'))
ref=nb.load(os.environ['MNI2'])
if ref.shape!=std.shape or not np.allclose(ref.affine,std.affine,atol=1e-4):
    raise ValueError('MNI2 must use the FSL MNI152 T1 2mm grid')
name,key=sys.argv[1:]
Path(name+'_grid.json').write_text(json.dumps(grid(name,key),indent=2)+'\n')
PY
}

register_secondary() {
    local s=$1
    flirt -in "${s}_iso" -ref T1_iso -dof 6 -cost normmi -omat "${s}_initial.mat"
    flirt -in "${s}_iso" -ref T1_brain_pre -refweight T1_mask -dof 6 -cost normmi \
        -nosearch -init "${s}_initial.mat" -omat "${s}_iso_to_T1.mat"
    flirt -in "${s}_iso" -ref T1 -applyxfm -init "${s}_iso_to_T1.mat" \
        -interp spline -out "${s}_registered"
    "$PY" "$code/secondary_guard.py" "$s"
    convert_xfm -omat "${s}_raw_to_T1.mat" -concat "${s}_iso_to_T1.mat" "${s}_raw_to_iso.mat"
    convert_xfm -omat "T1_to_${s}_raw.mat" -inverse "${s}_raw_to_T1.mat"
    fslmaths "${s}_registered" -thr 0 -mas T1_mask "${s}_brain_pre" -odt float
    if [[ "$s" == FLAIR ]]; then
        # UKB shares the T1 FAST field with registered FLAIR.
        fslmaths FLAIR_registered -thr 0 -div T1_bias_safe FLAIR -odt float
        ln -s FLAIR.nii.gz FLAIR_unbiased.nii.gz
    else
        fast -t 2 -n 3 -b -o fast/T2w T2w_brain_pre
        need fast/T2w_bias.nii.gz
        fslmaths fast/T2w_bias -thr 0.001 -binv -add fast/T2w_bias T2w_bias_safe -odt float
        fslmaths T2w_registered -thr 0 -div T2w_bias_safe T2w -odt float
    fi
    fslmaths "$s" -mas T1_mask "${s}_brain" -odt float
    applywarp --rel --in="${s}_brain" --ref="$MNI2" --warp=T1_to_MNI_warp \
        --interp=spline --out="${s}_brain_to_MNI"
}

mask_qc() {
    "$PY" - <<'PY'
import json
from pathlib import Path
import numpy as np
import nibabel as nb
t=nb.load('T1_iso.nii.gz')
def read_mask(filename):
    m=nb.load(filename)
    if t.shape!=m.shape or not np.allclose(t.affine,m.affine,rtol=0,atol=.001):
        raise ValueError('Mask geometry mismatch: '+filename)
    x=np.asarray(m.dataobj)
    if not np.isfinite(x).all() or not np.all((x==0)|(x==1)):
        raise ValueError('Nonbinary mask: '+filename)
    return x>0
bet=read_mask('T1_bet_mask.nii.gz')
template=read_mask('T1_mask.nii.gz')
a,b=int(bet.sum()),int(template.sum())
intersection=int(np.count_nonzero(bet & template))
dice=(2.*intersection/(a+b)) if a and b else 0.
record=dict(bet_voxels=a,template_voxels=b,intersection_voxels=intersection,
            bet_template_dice=dice,min_dice=.90,passed=dice>=.90)
Path('mask_qc.json').write_text(json.dumps(record,indent=2)+'\n')
print('T1 BET vs inverse-warped template mask, Dice %.6f' % dice,flush=True)
if not record['passed']:
    raise SystemExit('STOP: T1 mask Dice %.6f < 0.90; inspect geometry, registration and BET before continuing' % dice)
PY
}

# Oxford bb_sienax and BIP struct_T1/T1_sienax.py. Use the first FAST fit,
# inverse nonlinear registration and pre-bias brain. Pairreg estimates only
# the scaling factor. No separate BET/FAST tissue segmentation is fitted.
sienax_ukb() (
    set -Eeuo pipefail
    local dest="${1:?sienax output directory}" inv="$anat/MNI_to_T1_warp.nii.gz"
    [[ "$dest" = /* && "$dest" != / ]] || die "use a new absolute SIENAX directory"
    if [[ ! -s "$inv" ]]; then inv="$OUT/mni/transforms/anat/MNI_to_T1_warp.nii.gz"; fi
    need "$inv" "$anat/T1_iso.nii.gz" "$anat/T1_brain_pre.nii.gz" \
        "$anat/fast/"T1_brain_pve_{0,1,2}.nii.gz \
        "$std"/MNI152_T1_2mm_{brain,skull,strucseg,strucseg_periph}.nii.gz
    fsltools bet pairreg fslmaths fslstats applywarp
    new_dir "$dest"
    bet "$anat/T1_iso" scale_brain -s
    need scale_brain_skull.nii.gz
    pairreg "$std/MNI152_T1_2mm_brain" "$anat/T1_brain_pre" \
        "$std/MNI152_T1_2mm_skull" scale_brain_skull I2std.mat > pairreg.log 2>&1
    need I2std.mat
    applywarp --rel --interp=trilinear --in="$std/MNI152_T1_2mm_strucseg_periph" \
        --ref="$anat/T1_iso" --warp="$inv" --out=periph --datatype=float
    fslmaths periph -thr 0.5 -bin periph -odt char
    # Threshold after NN resampling. This is identical to sampling thresholded
    # labels and avoids writing the intermediate standard-space image.
    applywarp --rel --interp=nn --in="$std/MNI152_T1_2mm_strucseg" \
        --ref="$anat/T1_iso" --warp="$inv" --out=vent --datatype=float
    fslmaths vent -thr 4.5 -bin vent -odt char
    fslmaths "$anat/fast/T1_brain_pve_1" -mas periph pgrey -odt float
    fslmaths "$anat/fast/T1_brain_pve_0" -mas vent vcsf -odt float
    "$PY" - "$anat" "$inv" <<'PY'
from pathlib import Path
import json, hashlib, subprocess, sys
import numpy as np
a,inv=map(Path,sys.argv[1:])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
matrix=np.loadtxt('I2std.mat')
if matrix.shape!=(4,4) or not np.isfinite(matrix).all():raise ValueError('pairreg matrix')
scale=float(np.linalg.det(matrix[:3,:3]))
if scale<=0:raise ValueError('Invalid head scaling')
def volume(path):
    mean,count,mm3=map(float,subprocess.check_output(['fslstats',str(path),'-m','-v'],text=True).split())
    if not (0<mean<=1 and count>0 and mm3>0):raise ValueError(str(path))
    return mean*mm3
raw={k:volume(path) for k,path in [('pgrey','pgrey'),('vcsf','vcsf'),
     ('GREY',a/'fast/T1_brain_pve_1'),('WHITE',a/'fast/T1_brain_pve_2')]}
raw['BRAIN']=raw['GREY']+raw['WHITE']
rows=['VSCALING %.12g'%scale,'tissue volume unnormalised-volume']
for k,v in raw.items():rows.append('%s %.9f %.9f'%(k,scale*v,v))
report=Path('report.sienax')
report.write_text('\n'.join(rows)+'\n')
inputs=[a/'T1_iso.nii.gz',a/'T1_brain_pre.nii.gz',inv]+[a/f'fast/T1_brain_pve_{i}.nii.gz' for i in range(3)]
proof=dict(method='BIP_pairreg_FAST_v1',report_sha256=sha(report),
           sources={p.name:sha(p) for p in inputs},matrix_sha256=sha(Path('I2std.mat')))
Path('ukb_reference.json').write_text(json.dumps(proof,indent=2)+'\n')
print(report.read_text())
PY
)

first_branch() {
    cd first
    printf 'method: shell\n' > fsl_sub.yml
    export FSLSUB_CONF="$PWD/fsl_sub.yml" FSLSUB_PARALLEL="$1"
    export OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
    fsl_sub --show_config | awk '$1=="method:" && $2=="shell" {local_run=1} END {exit !local_run}' \
        || die "FIRST requires fsl_sub to use the local shell"
    ln -s ../T1_brain.nii.gz T1_brain.nii.gz
    run_first_all -i T1_brain -b -o T1_first
    need T1_first_all_fast_firstseg.nii.gz
}

# Work on disjoint output names, with a bounded CPU budget. Jobs depend only on
# the validated T1 products. Drain every child before deciding the stage status.
parallel_branches() {
    local -a tasks=(first sienax) pids=() names=()
    local name n count slots share remainder pid index failed=0
    if [[ ${T2_AVAILABLE} == 1 ]]; then tasks+=(T2w); fi
    if [[ ${FLAIR_AVAILABLE} == 1 ]]; then tasks+=(FLAIR); fi
    count=${#tasks[@]}
    slots=$((NTHREADS < count ? NTHREADS : count))
    share=$((NTHREADS / slots))
    remainder=$((NTHREADS % slots))
    for name in "${tasks[@]}"; do
        n=$share
        if [[ "$name" == first ]]; then n=$((n+remainder)); fi
        (
            set -Eeuo pipefail
            export OMP_NUM_THREADS="$n" ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$n"
            case "$name" in
                first) first_branch "$n" ;;
                sienax) sienax_ukb "$anat/sienax"; need sienax/report.sienax sienax/ukb_reference.json ;;
                T2w) prepare_grid T2w T2_RAW; register_secondary T2w ;;
                FLAIR) prepare_grid FLAIR FLAIR_RAW; register_secondary FLAIR ;;
            esac
        ) > "${name}.log" 2>&1 &
        pid=$!
        pids+=("$pid"); names+=("$name")
        printf 'Started %s (PID %s, threads %s)\n' "$name" "$pid" "$n"
        if (( ${#pids[@]} >= slots )) || [[ "$name" == "${tasks[count-1]}" ]]; then
            for index in "${!pids[@]}"; do
                if wait "${pids[index]}"; then
                    echo "Finished ${names[index]}"
                else
                    echo "Failed ${names[index]}; inspect $anat/${names[index]}.log" >&2
                    tail -n 12 "${names[index]}.log" >&2 || true
                    failed=1
                fi
            done
            pids=(); names=()
        fi
    done
    ((failed==0)) || die "one or more anatomy branches failed"
}

anatomy() {
    absolute T1_RAW MNI2
    export T2_AVAILABLE=0 FLAIR_AVAILABLE=0
    if [[ -n ${T2_RAW:-} && -e "$T2_RAW" ]]; then
        absolute T2_RAW; need "$T2_RAW"; export T2_AVAILABLE=1
    else
        echo "No T2w file; skipping T2w registration"
    fi
    if [[ -n ${FLAIR_RAW:-} && -e "$FLAIR_RAW" ]]; then
        absolute FLAIR_RAW; need "$FLAIR_RAW"; export FLAIR_AVAILABLE=1
    else
        echo "No FLAIR file; skipping FLAIR registration and BIANCA"
    fi
    # The FNIRT fitting lattice is independent of both the native T1 grid
    # and the legacy 2 mm comparison images used by the BOLD branch.
    export HEAD_T1_FNIRT_MM="${HEAD_T1_FNIRT_MM:-1}"
    local cfg fit_refmask
    local -a fit_options=() mask_options=()
    case "$HEAD_T1_FNIRT_MM" in
        1)
            absolute TOOLS
            local upstream="$TOOLS/ukb_oxford_1_9_2"
            cfg="$upstream/bb_fnirt.cnf"
            fit_refmask="$upstream/MNI152_T1_1mm_brain_mask_dil_GD7.nii.gz"
            export T1FIT_MASK="$upstream/MNI152_T1_1mm_brain_mask.nii.gz"
            fit_options=(--interp=spline --fout=T1_to_MNI_warp)
            mask_options=(--datatype=float)
            ;;
        2)
            cfg="$FSLDIR/etc/flirtsch/T1_2_MNI152_2mm.cnf"
            fit_refmask="$std/MNI152_T1_2mm_brain_mask_dil.nii.gz"
            export T1FIT_MASK="$std/MNI152_T1_2mm_brain_mask.nii.gz"
            ;;
        *) die "HEAD_T1_FNIRT_MM must be 1 or 2" ;;
    esac
    export T1FIT_REF="$std/MNI152_T1_${HEAD_T1_FNIRT_MM}mm.nii.gz"
    need "$fit_refmask" "$T1FIT_MASK" "$T1FIT_REF" "$std/MNI152_T1_${HEAD_T1_FNIRT_MM}mm_brain.nii.gz"
    need "$T1_RAW" "$MNI2" "$cfg" "$code/inverse.py" \
        "$std"/MNI152_T1_2mm{,_brain_mask,_brain_mask_dil,_skull}.nii.gz
    fsltools bet robustfov flirt convert_xfm fnirt convertwarp applywarp fslmaths fast run_first_all fsl_sub pairreg fslstats
    command -v dc >/dev/null || die "BET -R requires dc"
    mkdir -p "$OUT"
    new_dir "$anat"
    mkdir fast first
    prepare_grid T1 T1_RAW
    # Single-volume T1: there is no time series for motion estimation.
    "$PY" "$code/t1_start.py"
    # Both --ref and --refmask must override the legacy entries in bb_fnirt.cnf.
    fnirt --config="$cfg" --in=T1_iso --ref="$T1FIT_REF" \
        --refmask="$fit_refmask" --aff=T1_to_MNI_linear.mat \
        --cout=T1_to_MNI_coeff --jout=T1_to_MNI_jac --logout=fnirt.log "${fit_options[@]}"
    if [[ $HEAD_T1_FNIRT_MM = 2 ]]; then
        convertwarp --ref="$T1FIT_REF" --warp1=T1_to_MNI_coeff --relout --out=T1_to_MNI_warp
    fi
    need T1_to_MNI_{coeff,warp,jac}.nii.gz
    "$PY" "$code/inverse.py"
    need MNI_to_T1_warp.nii.gz
    applywarp --rel --in="$T1FIT_MASK" --ref=T1_iso \
        --warp=MNI_to_T1_warp --out=T1_mask_soft --interp=trilinear "${mask_options[@]}"
    fslmaths T1_mask_soft -thr 0.5 -bin T1_mask -odt char
    "$PY" - <<'PYJ'
import nibabel as nb, os, numpy as np,json
from pathlib import Path
j=nb.load("T1_to_MNI_jac.nii.gz")
mask=nb.load(os.environ["T1FIT_MASK"])
if j.shape!=mask.shape or not np.allclose(j.affine,mask.affine,rtol=0,atol=.001):raise ValueError("Jacobian grid")
v=j.get_fdata()[mask.get_fdata()>.5]
if not np.isfinite(v).all():raise ValueError("Nonfinite Jacobian")
report=dict(percentiles=np.percentile(v,[0,1,50,99,100]).tolist(),nonpositive=int(np.count_nonzero(v<=0)),
            resolution_mm=int(os.environ['HEAD_T1_FNIRT_MM']),mask_voxels=int(v.size),
            mask_source=json.loads(Path('affine_qc.json').read_text())['registration']['inputs']['mask'])
Path('jacobian_qc.json').write_text(json.dumps(report,indent=2))
if report['nonpositive']:raise ValueError('Nonpositive T1 Jacobian within MNI brain')
PYJ
    mask_qc
    fslmaths T1_iso -mas T1_mask T1_brain_pre -odt float
    fast -t 1 -n 3 -b -o fast/T1_brain T1_brain_pre
    need fast/T1_brain_{bias,pve_0,pve_1,pve_2}.nii.gz
    fslmaths fast/T1_brain_pve_2 -thr 0.5 -bin -mas T1_mask wmseg -odt char
    fslmaths fast/T1_brain_bias -thr 0.001 -binv -add fast/T1_brain_bias T1_bias_safe -odt float
    fslmaths T1_iso -div T1_bias_safe T1 -odt float
    fslmaths T1 -mas T1_mask T1_brain -odt float
    ln -s T1.nii.gz T1_unbiased.nii.gz
    ln -s T1_brain.nii.gz T1_unbiased_brain.nii.gz
    applywarp --rel --in=T1_brain --ref="$MNI2" --warp=T1_to_MNI_warp --out=T1_brain_to_MNI --interp=spline
    parallel_branches
    "$PY" - <<'PY'
from pathlib import Path
import json,nibabel as nb,numpy as np,os
t=nb.load("T1.nii.gz"); ref=nb.load(os.environ["T1FIT_REF"])
secondary={key:os.environ[flag]=='1' for key,flag in [('T2w','T2_AVAILABLE'),('FLAIR','FLAIR_AVAILABLE')]}
fit=json.loads(Path('affine_qc.json').read_text())['registration']
grids=dict(working_spacing_mm=float(os.environ['ANAT_MM']),GDC=False,fnirt=fit,
           motion_estimation='not applicable to one 3D T1w')
for name in ['T1']+[k for k,present in secondary.items() if present]:
    grids[name]=json.loads(Path(name+'_grid.json').read_text())
Path('grids.json').write_text(json.dumps(grids,indent=2)+'\n')
mask_qc=json.loads(Path('mask_qc.json').read_text())
if not mask_qc['passed'] or mask_qc['bet_template_dice']<.90:
    raise ValueError('Insufficient BET/template overlap')
qc=dict(secondary=secondary,bet_template_dice=mask_qc['bet_template_dice'],GDC=False,
        fnirt=fit,jacobian=json.loads(Path('jacobian_qc.json').read_text()))
if Path('inverse_qc.json').is_file():
    qc['inverse']=json.loads(Path('inverse_qc.json').read_text())
for vol in ['T1','T1_brain','T1_mask','wmseg','first/T1_first_all_fast_firstseg']+[k for k,present in secondary.items() if present]:
    im=nb.load(vol+'.nii.gz')
    if im.shape!=t.shape or not np.allclose(im.affine,t.affine,atol=.001):
        raise ValueError('T1 geometry mismatch: '+vol)
    x=np.asanyarray(im.dataobj)
    if not np.all(np.isfinite(x)) or not np.any(x>0): raise ValueError('Bad image: '+vol)
    if vol in ('wmseg','T1_mask'):
        if np.any((x!=0)&(x!=1)): raise ValueError('Nonbinary '+vol)
        qc[vol+'_mm3']=int(x.sum())*abs(float(np.linalg.det(im.affine[:3,:3])))
warp=nb.load("T1_to_MNI_warp.nii.gz")
if warp.shape!=ref.shape+(3,) or not np.allclose(warp.affine,ref.affine,atol=.001) or not np.isfinite(np.asanyarray(warp.dataobj)).all():
    raise ValueError('Invalid relative T1 to MNI warp')
qc['sienax']={}
for line in Path("sienax/report.sienax").read_text().splitlines():
    row=line.split()
    if row and row[0] in ('BRAIN','GREY','WHITE'):
        values=[float(v) for v in row[1:3]]
        if len(values)!=2 or not np.all(np.isfinite(values)) or min(values)<=0: raise ValueError(line)
        qc['sienax'][row[0]]=dict(normalized_mm3=values[0],original_mm3=values[1])
if len(qc['sienax'])!=3: raise RuntimeError('Incomplete SIENAX report')
Path('qc.json').write_text(json.dumps(qc,indent=2)+'\n')
PY
}

bianca() {
    need "$anat/qc.json"
    if [[ ! -s "$anat/FLAIR_unbiased.nii.gz" ]]; then
        "$PY" - "$anat/qc.json" <<'PY'
import sys,json
if json.load(open(sys.argv[1])).get('secondary',{}).get('FLAIR') is not False:
    raise SystemExit('Missing FLAIR product for a session without a verified FLAIR skip')
print('Skipping BIANCA because this visit did not include FLAIR')
PY
        return 0
    fi
    absolute BIANCA_MODEL
    need "$BIANCA_MODEL" "${BIANCA_MODEL}_labels" "$anat/qc.json" \
        "$std/bianca/bianca_exclusion_mask.nii.gz" "$std/bianca/HarvardOxford-1mm-latvent-dilated.nii.gz"
    fsltools bianca make_bianca_mask fslmaths fslstats bianca_perivent_deep distancemap
    command -v bc >/dev/null || die "make_bianca_mask requires bc"
    new_dir "$OUT/bianca"
    local f
    for f in T1_unbiased.nii.gz T1_unbiased_brain.nii.gz FLAIR_unbiased.nii.gz T1_to_MNI_linear.mat \
        MNI_to_T1_warp.nii.gz fast/T1_brain_pve_0.nii.gz; do
        need "$anat/$f"
        ln -s "../anat/$f" "${f##*/}"
    done
    make_bianca_mask T1_unbiased.nii.gz T1_brain_pve_0.nii.gz MNI_to_T1_warp.nii.gz
    need T1_unbiased_bianca_mask.nii.gz T1_unbiased_ventmask.nii.gz
    printf '%s\n' 'T1_unbiased_brain.nii.gz FLAIR_unbiased.nii.gz T1_to_MNI_linear.mat' > masterfile.txt
    "$FSLDIR/bin/bianca" --singlefile=masterfile.txt --querysubjectnum=1 --brainmaskfeaturenum=1 \
        --loadclassifierdata="$BIANCA_MODEL" --matfeaturenum=3 --featuresubset=1,2 -o bianca_probability
    need bianca_probability.nii.gz
    fslmaths bianca_probability -mul T1_unbiased_bianca_mask -thr 0.8 -bin WMH_mask -odt char
    bianca_perivent_deep WMH_mask.nii.gz T1_unbiased_ventmask.nii.gz 0 2 "$PWD"
    need pwmh_dwmh_output/{deepwm_map_10mm,perivent_map_10mm}.nii.gz pwmh_dwmh_output/WMH_tot_pvent_deep_10mm.txt
    "$PY" - <<'PY'
import numpy as np,nibabel as nb
im=nb.load("WMH_mask.nii.gz")
def same(name):
    x=nb.load(name+".nii.gz")
    if x.shape!=im.shape or not np.allclose(x.affine,im.affine,atol=.001): raise ValueError(name)
    return np.asanyarray(x.dataobj)
p=same('bianca_probability')
include=same('T1_unbiased_bianca_mask')>0
vent=same('T1_unbiased_ventmask')>0
if not np.isfinite(p).all() or p.min()<0 or p.max()>1.00001: raise ValueError('Bad BIANCA probability')
if not include.any() or not vent.any(): raise ValueError('Empty inclusion or ventricle mask')
lesion=np.asanyarray(im.dataobj)>0
if not np.array_equal(lesion,(p>=np.float32(.8))&include): raise ValueError('Unexpected threshold result')
voxel=float(np.prod(im.header.get_zooms()[:3],dtype=np.float64))
peri=same('pwmh_dwmh_output/perivent_map_10mm')>.5
deep=same('pwmh_dwmh_output/deepwm_map_10mm')>.5
if np.any(peri & deep) or not np.array_equal(lesion,peri | deep):raise ValueError('BIANCA partition')
vols=np.loadtxt('pwmh_dwmh_output/WMH_tot_pvent_deep_10mm.txt')
if vols.shape!=(3,) or not np.allclose(vols,[x.sum()*voxel for x in (lesion,peri,deep)],atol=.001,rtol=1e-6):
    raise ValueError('WMH volumes do not match the three masks')
with open('wmh_volume.tsv','w') as f:
    print('region','voxels','volume_mm3',sep='\t',file=f)
    for (name,x),volume in zip([('total',lesion),('periventricular',peri),('deep',deep)],vols):
        print(name,int(x.sum()),'%.6f'%volume,sep='\t',file=f)
PY
}

freesurfer() {
    absolute FREESURFER_HOME SUBJECTS_DIR
    [[ ${FS_SUBJECT:-} =~ ^[A-Za-z0-9][A-Za-z0-9_.+-]*$ ]] || die "invalid FS_SUBJECT"
    local id="$FS_SUBJECT" sd="$SUBJECTS_DIR" subj="$SUBJECTS_DIR/$FS_SUBJECT"
    need "$anat/qc.json" "$anat/T1_unbiased.nii.gz"
    local half=$((NTHREADS>1 ? NTHREADS/2 : 1))
    local -a fsflags=(-all -sd "$sd" -s "$id")
    if ((NTHREADS>=2)); then fsflags+=(-parallel); fi
    fsflags+=(-openmp "$half" -itkthreads "$half" -i "$anat/T1_unbiased.nii.gz")
    if [[ -s "$anat/FLAIR_unbiased.nii.gz" ]]; then
        fsflags+=(-FLAIR "$anat/FLAIR_unbiased.nii.gz" -FLAIRpial)
    else
        "$PY" - "$anat/qc.json" <<'PY'
import sys,json
if json.load(open(sys.argv[1])).get('secondary',{}).get('FLAIR') is not False:
    raise SystemExit('Expected FLAIR missing, will not silently change the reconstruction protocol')
print('FreeSurfer T1-only reconstruction for a visit without FLAIR')
PY
    fi
    [[ ! -e "$subj" && ! -L "$subj" ]] || die "retain existing FreeSurfer subject: $subj"
    [[ -x "$FREESURFER_HOME/bin/recon-all" ]] || die "missing recon-all"
    if [[ -r "$FREESURFER_HOME/SetUpFreeSurfer.sh" ]]; then
        set --
        set +u
        set +o pipefail
        source "$FREESURFER_HOME/SetUpFreeSurfer.sh" || die "FreeSurfer environment failed"
        set -uo pipefail
    fi
    export SUBJECTS_DIR="$sd" PATH="$FREESURFER_HOME/bin:$PATH"
    mkdir -p "$sd"
    cd "$OUT"
    export OMP_NUM_THREADS="$half" ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$half"
    "$FREESURFER_HOME/bin/recon-all" "${fsflags[@]}"
    need "$subj"/mri/{brainmask,aseg,aparc+aseg,orig}.mgz "$subj"/surf/{lh,rh}.{white,pial,sphere.reg} \
        "$subj"/stats/{aseg,lh.aparc,rh.aparc}.stats "$subj/scripts/recon-all.done"
}

case "${1:-}" in
    anat) anatomy ;;
    sienax_audit) sienax_ukb "${2:?new SIENAX directory}" ;;
    bianca) bianca ;;
    freesurfer) freesurfer ;;
    *) die "usage: bash anatomy.sh anat|bianca|freesurfer|sienax_audit [new_directory]" ;;
esac
