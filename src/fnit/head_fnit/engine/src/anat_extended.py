"""Optional HEAD/FNIT T1 surface reconstruction and white-matter lesion mapping."""
import measurement_schema as ms
import csv
import hashlib
import json
import math
import time

import nibabel as nb
import numpy as np
import torch
import torch.nn.functional as F

from anat import dev, dump, get_tensor, put, largest, clean


def save_stage(out, key, values, report):
    """The WMH and surface workers may run in different processes."""
    path = out/'idps.json'
    from directory_lock import directory_lock
    with directory_lock(out/'.anat.lock', wait=120.):
        all_fields = json.loads(path.read_text())
        stage_path = out/(key+'_idps.json')
        if stage_path.exists():
            for idx in json.loads(stage_path.read_text()):
                all_fields.pop(idx, None)
        all_fields.update(values)
        dump(stage_path, values)
        dump(path, all_fields)
        report['n_fields'] = len(values)
        dump(out/(key+'_qc.json'), report)
    print(key, 'fields', len(values), flush=True)


def norm_label(name):
    return name.strip().replace('_and_', '+').replace('_', '-').replace('&', '+')


def read_stats(path):
    """Read FNIT mesh table by structure name and column header, never row order."""
    measures, rows, columns = {}, {}, []
    if not path.is_file():
        return measures, rows
    for line in path.read_text().splitlines():
        if line.startswith('# Measure '):
            fields = [x.strip() for x in line[10:].split(',')]
            if len(fields) >= 5:
                measures[fields[1]] = float(fields[-2])
        elif line.startswith('# ColHeaders '):
            columns = line.split()[2:]
        elif columns and line.strip() and not line.startswith('#'):
            fields = line.split()
            if len(fields) != len(columns):
                continue
            rec = dict(zip(columns, fields))
            name = norm_label(rec.pop('StructName'))
            rows[name] = {} if name in rows else {k:float(v) for k,v in rec.items()}
    return measures, rows


def aseg_metric(measures, rows, hemi, metric, label):
    globals_by_name = dict(BrainSeg='BrainSegVol', BrainSegNotVent='BrainSegVolNotVent',
        BrainSegNotVentSurf='BrainSegVolNotVentSurf', SubCortGray='SubCortGrayVol',
        TotalGray='TotalGrayVol', SupraTentorial='SupraTentorialVol',
        SupraTentorialNotVent='SupraTentorialVolNotVent',
        EstimatedTotalIntraCranial='eTIV', VentricleChoroid='VentricleChoroidVol',
        Cortex=hemi+'CortexVol', CerebralWhiteMatter=hemi+'CerebralWhiteMatterVol',
        HolesBeforeFixing=hemi+'SurfaceHoles')
    if label in globals_by_name or metric == 'volume-ratio':
        return measures.get(globals_by_name.get(label, label))
    prefix = dict(lh='Left-', rh='Right-', global_='').get(hemi, '')
    row = rows.get(prefix+label)
    if not row and label == 'Thalamus-Proper':
        alt = rows.get(prefix+'Thalamus', {})
        if alt.get('SegId') == {'lh':10,'rh':49}[hemi]:
            row = alt
    if row and metric == 'intensity':
        return row.get('normMean',row.get('Mean'))
    if row and metric == 'volume':
        return row.get('Volume_mm3')


def surface_metric(root, measures, rows, atlas, hemi, metric, label):
    if label in ('TotalSurface','GlobalMeanThickness'):
        pial = atlas == 'aparc-pial'
        column = ('PialSurfArea' if pial else 'WhiteSurfArea') if label == 'TotalSurface' else 'MeanThickness'
        if column in measures:
            return measures[column]
        suffix = ('area.pial' if pial else 'area') if label == 'TotalSurface' else 'thickness'
        f = root/'surf'/(hemi+'.'+suffix)
        mask = root/'label'/(hemi+'.cortex.label')
        if not f.is_file() or not mask.is_file():
            return None
        cortex = torch.as_tensor(nb.freesurfer.read_label(mask).astype('int64'), device=dev)
        data = torch.as_tensor(nb.freesurfer.read_morph_data(f).astype('float32'), device=dev)
        data = data[cortex].double()
        return float(data.sum() if label == 'TotalSurface' else data.mean())
    if atlas == 'wg':
        for key in (label,'ctx-'+hemi+'-'+label,hemi+'-'+label):
            if key in rows:
                return rows[key].get('Mean')
        return None
    if atlas == 'BA-exvivo' and label+'-exvivo' in rows:
        label += '-exvivo'
    column = dict(volume='GrayVol', thickness='ThickAvg', area='SurfArea')[metric]
    return rows.get(label, {}).get(column)


def mesh_fields(root, assets, *, flair_used=False, volume_method='table'):
    if volume_method not in ('table', 'th3'):
        raise ValueError('Expected volume_method=table or th3')
    th3_cache = None
    if volume_method == 'th3':
        from fnit.recon_all.surface_roi_gpu import roi_th3_gray_volume
        from fnit.recon_all.surface_stats_cache import SurfaceStatsCache
        th3_cache = SurfaceStatsCache(device=dev)
    suffixes = {'aparc-Desikan':'aparc', 'aparc-DKTatlas':'aparc.DKTatlas',
                'aparc-a2009s':'aparc.a2009s', 'aparc-pial':'aparc.pial',
                'wg':'w-g.pct', 'BA-exvivo':'BA_exvivo'}
    with (ms.path('struct_fields.tsv')).open() as stream:
        entries = list(csv.DictReader(stream, delimiter='\t'))
    values, missing, cache = {}, {}, {}
    for entry in entries:
        name, idx = entry['fmrib_name'], entry['field_id']
        if idx == ms.key(1021):
            values[idx] = float(flair_used)  # only after checking both final pial surfaces
            continue
        if not ms.number(1021) <= int(idx) <= ms.number(2293):
            continue
        atlas, hemi, metric, label = name.split('_',3)
        if atlas != 'aseg' and atlas not in suffixes:
            missing[idx] = 'Independent subregion segmentation unavailable for '+atlas
            continue
        filename = 'aseg.stats' if atlas == 'aseg' else hemi+'.'+suffixes[atlas]+'.stats'
        if filename not in cache:
            cache[filename] = read_stats(root/'stats'/filename)
            if th3_cache is not None and suffixes.get(atlas) in ('aparc', 'aparc.DKTatlas', 'aparc.a2009s', 'BA_exvivo'):
                measures, rows = cache[filename]
                volumes = roi_th3_gray_volume(
                    root/'surf'/f'{hemi}.volume',
                    root/'label'/f'{hemi}.{suffixes[atlas]}.annot',
                    root/'label'/f'{hemi}.cortex.label', device=dev, cache=th3_cache)
                by_label = {norm_label(region):vol for region, vol in volumes.items()}
                if len(by_label) != len(volumes) or set(by_label) != set(rows):
                    raise ValueError('TH3 label coverage differs from '+filename)
                # mris_anatomical_stats reports integer mm³. Only replace this
                # measure in memory, leaving the saved reconstruction untouched.
                cache[filename] = measures, {
                    region:dict(row, GrayVol=float(round(by_label[region])))
                    for region, row in rows.items()}
        m, r = cache[filename]
        if atlas == 'aseg':
            value = aseg_metric(m,r,hemi,metric,label)
        else:
            value = surface_metric(root,m,r,atlas,hemi,metric,label)
        if value is None or not math.isfinite(value):
            missing[idx] = 'No finite, unique measurement in '+filename+' for '+name
        else:
            values[idx] = float(value)
    return values, missing


@torch.no_grad()
def project_aseg(root, iso, out):
    """Nearest anatomical labels on the T1 grid, using scanner-world geometry."""
    aseg = nb.load(root/'mri'/'aseg.mgz')
    data = get_tensor(aseg)
    transform = torch.as_tensor(np.linalg.solve(aseg.affine,iso.affine),
                                dtype=torch.float64,device=dev)
    axes = [torch.arange(n,device=dev,dtype=torch.float64) for n in iso.shape]
    result = torch.empty(iso.shape,dtype=torch.int16,device=dev)
    for start in range(0,iso.shape[0],16):
        xyz = torch.stack(torch.meshgrid(axes[0][start:start+16],*axes[1:],indexing='ij'),dim=-1)
        index = (xyz @ transform[:3,:3].T + transform[:3,3]).round().long()
        x,y,z = index.unbind(-1)
        valid = (x>=0)&(x<aseg.shape[0])&(y>=0)&(y<aseg.shape[1])&(z>=0)&(z<aseg.shape[2])
        index[~valid] = 0
        values = data[x,y,z]
        values[~valid] = 0
        result[start:start+16] = values.short()
    put(result,iso,out/'aseg_to_T1.nii.gz')
    labels = [10,11,12,13,17,18,26,49,50,51,52,53,54,58]
    counts = torch.bincount(result.long().flatten(),minlength=59)
    return {str(k):int(counts[k]) for k in labels}


def mesh(session, out, assets, *, volume_method='table'):
    from fnit.recon_all.mesh_recon_gpu import run_mesh_recon
    from flair_pial import FlairPial, flair_report_valid
    has_flair = any((session/'anat').glob('*_FLAIR.nii.gz'))
    flair = out/'FLAIR.nii.gz'
    if has_flair != flair.is_file():
        raise ValueError('FLAIR acquisition and aligned T1-space derivative disagree')
    iso = nb.load(out/'T1_iso.nii.gz')
    if has_flair:
        flair_image = nb.load(flair)
        if flair_image.shape != iso.shape or not np.allclose(flair_image.affine, iso.affine, rtol=0, atol=1.e-4):
            raise ValueError('FLAIR is not on the input T1 grid')
    t1 = out/'mesh_input_T1.nii.gz'
    # A static T1 has no time series. FNIT import requires known temporal units.
    iso.header.set_xyzt_units('mm','sec')
    if not t1.is_file():
        nb.save(iso,t1)
    else:
        prior = nb.load(t1)
        if (prior.header.get_xyzt_units()!=('mm','sec') or
                not np.allclose(prior.affine,iso.affine) or
                not torch.equal(get_tensor(iso),get_tensor(prior))):
            raise ValueError('Inconsistent mesh input for existing run')
    root = out/'recon'
    report = root/'mesh_report.json'
    if report.is_file():
        qc = json.loads(report.read_text())
        if qc['input_sha256'] != hashlib.sha256(t1.read_bytes()).hexdigest():
            raise ValueError('Different T1 image in completed reconstruction')
        if not qc['all_paths_present'] or not all((root/name).is_file() for name in qc['generated']):
            raise ValueError('Incomplete previous reconstruction')
    else:
        print('Starting FNIT mesh reconstruction', flush=True)
        qc = run_mesh_recon(t1, root, assets/'meshdata', weights_dir=assets/'meshweights',
                            device=dev, local_mesh_repair=True, pial_refinement=FlairPial(flair) if has_flair else None)
    if has_flair != ('flair_pial' in qc):
        raise ValueError('Completed reconstruction used a different pial contrast')
    if has_flair and not flair_report_valid(root, flair):
        raise ValueError('Missing FLAIR pial provenance')
    counts = project_aseg(root, iso, out)
    values, missing = mesh_fields(root, assets, flair_used=has_flair, volume_method=volume_method)
    fields = ('profile','complete_recon_all','limitations','total_seconds','seconds',
              'peak_allocated_bytes','all_paths_present','input_sha256')
    save_stage(out, 'mesh', values, {**{f:qc[f] for f in fields}, 'missing':missing, 'aseg_T1_voxels':counts,
                                    'screen_pass':qc['screen_pass'],
                                    **({'gray_volume_method':'th3'} if volume_method=='th3' else {}),
                                    'flair_pial':qc.get('flair_pial', {'used':False})})


def extended(session, out, assets):
    return bianca(out, assets)


def classifier(assets):
    """Read the one BINBYTES payload of each pinned Oxford array without pickle execution."""
    import pickletools
    items = [('bianca_class_data', 5, '0888831fb6a4cae5a1bb1081d5b6d30f092cd669baf2bfb78c4bae905965e333'),
             ('bianca_class_data_labels', 1, '3cf39eb31b87135297e5773f6f8cf308f0a08b62de068600b7a89862ebd3b6a1')]
    arrays = []
    for filename, ncol, sha in items:
        data = (assets/filename).read_bytes()
        if len(data) != 163+8*144000*ncol or hashlib.sha256(data).hexdigest()!=sha:
            raise ValueError('Invalid BIANCA asset '+filename)
        raw, = [arg for op,arg,_ in pickletools.genops(data) if op.name=='BINBYTES']
        x = np.frombuffer(raw,dtype='<f8').reshape(144000,ncol)
        arrays.append(torch.as_tensor(x.copy(),device=dev).double())
    train, labels = arrays
    if not bool(torch.isfinite(train).all() & ((labels==0)|(labels==1)).all()):
        raise ValueError('Invalid BIANCA data')
    return train, labels[:,0]


def query_features(t1, flair, ref, affine):
    query = t1 > 0
    intensities = []
    for im in (t1,flair):
        std, mean = torch.std_mean(im[im>0].double(), correction=0)
        if not std>0:
            raise ValueError('Constant input')
        intensities.append((im[query].double()-mean)/std)
    # FSL scaled-mm coordinates use a right/left swap for positive determinants.
    xyz = query.nonzero().double()
    if np.linalg.det(ref.affine[:3,:3]) > 0:
        xyz[:,0] = ref.shape[0]-1-xyz[:,0]
    xyz *= xyz.new_tensor(ref.header.get_zooms()[:3])
    mat = torch.as_tensor(np.loadtxt(affine),device=dev,dtype=torch.float64)
    xyz = xyz @ mat[:3,:3].T + mat[:3,3]
    # MNI152_T1_1mm voxel-to-world, origin disappears on standardisation.
    xyz[:,0].neg_()
    std, mean = torch.std_mean(xyz, dim=0, correction=0)
    features = torch.cat((torch.stack(intensities,dim=1),(xyz-mean)/std),dim=1).double()
    if not features.isfinite().all():
        raise ValueError('Nonfinite BIANCA features')
    return query, features


def knn_votes(train,labels,features,block_size=4096):
    """Exact 40-neighbour votes. A box is skipped only if its lower bound exceeds a proven upper bound."""
    if train.shape!=(144000,5) or not train.is_cuda or not features.is_cuda:raise ValueError('Expected pinned CUDA BIANCA inputs')
    dtype=torch.float64
    points=train.to(dtype);query=features.to(dtype)
    groups=torch.arange(len(points),device=points.device).view(1,-1)
    for factor in (3,5,2,2,2,2,2,2,2):
        x=points[groups]
        axis=(x.amax(1)-x.amin(1)).argmax(1)
        values=x.gather(2,axis[:,None,None].expand(-1,x.shape[1],1)).squeeze(-1)
        groups=groups.gather(1,values.argsort(dim=1)).reshape(len(groups)*factor,-1)
    assert groups.shape==(1920,75)
    boxes=points[groups]
    lo=boxes.amin(1);hi=boxes.amax(1)
    result=torch.zeros(len(query),device=points.device,dtype=torch.float32)
    # Conservative FP32 bounds evaluated against actual FP64 distances.
    low=lo.float();high=hi.float()
    def dists(q,idx):
        ids=groups[idx].flatten(1)
        return (points[ids]-q[:,None,:]).square().sum(-1),ids
    for first in range(0,len(query),block_size):
        q=query[first:first+block_size]
        qf=q.float()
        lb=torch.zeros((len(q),len(groups)),device=points.device)
        for i in range(5):
            delta=torch.maximum(low[:,i]-qf[:,i,None],qf[:,i,None]-high[:,i]).clamp_min_(0.)
            lb.addcmul_(delta,delta)
        initial=lb.topk(5,largest=False,sorted=False).indices
        upper=dists(q,initial)[0].kthvalue(40,dim=1).values
        promising=lb <= upper.float()[:,None]*1.00002+1.e-5
        counts=promising.sum(1)
        order=counts.argsort()
        # Compact leaf IDs once per query. Guards never round down.
        sizes=counts[order]
        refs=promising[order].nonzero()[:,1]
        offsets=sizes.cumsum(0)-sizes
        span=sizes.cpu().tolist()
        for start in range(0,len(q),256):
            ids=order[start:start+256]
            lim=span[min(start+255,len(q)-1)]
            take=torch.arange(lim,device=q.device)[None,:]
            valid=take<sizes[start:start+256,None]
            select=offsets[start:start+256,None]+torch.where(valid,take,0)
            d,which=dists(q[ids],refs[select])
            d.view(len(ids),lim,-1).masked_fill_(~valid[:,:,None],float('inf'))
            near=d.topk(40,dim=1,largest=False,sorted=False).indices
            result[first+ids]=labels[which.gather(1,near)].mean(1).float()
        if first%(block_size*40)==0:print('Exact BIANCA 40NN',first,len(query),flush=True)
    return result

def probability(train,labels,query,features):
    output=torch.zeros(query.shape,dtype=torch.float32,device=query.device)
    output[query]=knn_votes(train,labels,features)
    return output


def component_labels(binary, coronal=False):
    """GPU union-find for 26-neighbour volumes or independent 4-neighbour coronal planes."""
    import itertools
    index = torch.arange(binary.numel(),device=dev).reshape(binary.shape)
    start, end = [], []
    offsets = [(1,0,0),(0,0,1)] if coronal else [
        off for off in itertools.product((-1,0,1),repeat=3) if off>(0,0,0)]
    for off in offsets:
        a = tuple(slice(max(0,-delta),n-max(0,delta)) for n,delta in zip(binary.shape,off))
        b = tuple(slice(max(0,delta),n-max(0,-delta)) for n,delta in zip(binary.shape,off))
        valid = binary[a] & binary[b]
        start.append(index[a][valid])
        end.append(index[b][valid])
    first, second = torch.cat(start), torch.cat(end)
    root = index.flatten()
    while True:
        x,y = root[first],root[second]
        update = root.clone()
        update.scatter_reduce_(0, torch.maximum(x,y), torch.minimum(x,y), reduce='amin')
        update = update[update]
        if torch.equal(root,update):
            break
        root = update
    return (root.reshape(binary.shape)+1)*binary


def ventricles(csf, atlas):
    high = csf >= .9
    regions = component_labels(high & (atlas>0))
    sizes = torch.bincount(regions[regions>0],minlength=high.numel()+1)
    seed = sizes[regions]>=10
    if not seed.any():
        raise ValueError('No high-CSF ventricle overlap')
    y = min(int(seed.any(dim=(0,2)).nonzero().min())+3, seed.shape[1]-1)
    # Grow posteriorly, continuing up to two components with >=5 shared pixels.
    planes = component_labels(high[:,:y+1],coronal=True)
    last = seed[:,y].clone()
    seed[:,:y+1] = False
    for p in range(y,-1,-1):
        labels = planes[:,p]
        overlap = labels[last & (labels>0)]
        ids, sizes = overlap.unique(return_counts=True)
        if not len(ids):
            break
        counts, loc = sizes.topk(min(2,len(ids)))
        selected = ids[loc[counts>=5]]
        if not len(selected):
            break
        last = (labels[...,None]==selected).any(-1)
        seed[:,p] = last
    # Fill only enclosed voids. Crop to the ventricle bounding box to bound the flood fill.
    a,b = torch.aminmax(seed.nonzero(),dim=0)
    roi = tuple(slice(lo,hi+1) for lo,hi in zip(a.tolist(),b.tolist()))
    background = F.pad(~seed[roi],(1,1,1,1,1,1),value=True)
    outer = background.clone()
    outer[1:-1,1:-1,1:-1] = False
    while True:
        expanded = (F.max_pool3d(outer.float()[None,None],3,1,1)[0,0]>0) & background
        if torch.equal(expanded,outer):
            break
        outer = expanded
    seed[roi] = ~outer[1:-1,1:-1,1:-1]
    return seed


def squared_edt(sites, spacing):
    """Exact separable squared Euclidean distance on an orthogonal grid (mm²)."""
    distance = torch.where(sites,0.,torch.inf)
    for axis,mm in enumerate(spacing):
        n = sites.shape[axis]
        pos = torch.arange(n, device=dev, dtype=torch.float32)*float(mm)
        cost = (pos[:,None]-pos[None,:]).square()
        lines = distance.movedim(axis,-1).contiguous()
        for block in lines.view(-1,n).split(512):
            block.copy_((block[:,None,:]+cost).amin(-1))
        distance = lines.movedim(-1,axis)
    return distance


def wm_mask(csf, brain, vent, include, spacing):
    outer = (F.max_pool3d(brain[None,None].float(),3,1,1)[0,0]>0) & ~brain
    nonvent = ((csf>=.9)&~vent) | outer
    vent_distance = squared_edt(vent,spacing)
    nonvent_distance = squared_edt(nonvent,spacing)
    cortical_csf = (csf>=.1) & include & (nonvent_distance<=vent_distance)
    csf_rim = largest(((cortical_csf | nonvent)&brain)|outer)
    near_rim = squared_edt(csf_rim,spacing)<=9
    eligible=include & ~near_rim & ~vent
    return (eligible.float()-torch.where(csf>=.9,csf,0.)>0), vent_distance


@torch.no_grad()
def ventricle_inputs(out,assets,qc):
    from fnit.applywarp import TorchApplyWarp
    def read(name):
        return nb.load(out/(name+'.nii.gz'))
    t1 = read('T1_brain')
    ref = get_tensor(t1)
    csf = get_tensor(read('T1_brain_pve_0'))
    brain=ref>0
    reference=ref[brain & (csf<.9)]
    threshold=reference.kthvalue(len(reference)//2+1).values
    csf=torch.where(brain & (ref<=threshold),csf,0.)
    qc['t1_median']=float(threshold)
    spacing = t1.header.get_zooms()[:3]
    if nb.aff2axcodes(t1.affine)!=('R','A','S'):
        raise ValueError('Expected RAS working grid')
    sample = TorchApplyWarp(device=dev)
    warp = read('MNI_to_T1_warp')
    def atlas(filename):
        im = sample(nb.load(assets/filename),t1,warp=warp,warp_convention='relative')
        return get_tensor(im.image)
    vent = ventricles(csf,atlas('HarvardOxford-1mm-latvent-dilated.nii.gz'))
    put(vent.byte(),t1,out/'T1_ventmask.nii.gz')
    return t1,ref,csf,brain,vent,spacing,atlas,read


def bianca(out, assets):
    from fnit.applywarp import TorchApplyWarp
    start = time.monotonic()
    qc = dict(k=40,threshold=.8,periventricular_mm=10,training_rows=144000,
              implementation='FNIT/PyTorch adaptation of BIANCA and make_bianca_mask')
    qc['classifier']='Exact FP64 40-NN with bounding boxes'
    t1,ref,csf,brain,vent,spacing,atlas,read=ventricle_inputs(out,assets,qc)
    inside = (atlas('bianca_exclusion_mask.nii.gz')>=.5) & brain
    include, dist = wm_mask(csf,brain,vent,inside,spacing)
    if not (include.any() and vent.any()):
        raise ValueError('Empty BIANCA inclusion or ventricular mask')
    put(include.byte(),t1,out/'T1_bianca_mask.nii.gz')
    clean()
    qc['ventricle_voxels'] = int(vent.sum())
    qc['inclusion_voxels'] = int(include.sum())
    qc['seconds_mask'] = time.monotonic()-start
    print('BIANCA mask',qc,flush=True)
    train, labels = classifier(assets)
    query, features = query_features(ref,get_tensor(read('FLAIR')),t1,out/'T1_to_MNI_linear.mat')
    probs = probability(train,labels,query,features)
    lesion = include & (probs>=.8)
    peri = lesion & (dist<=100)
    deep = lesion & ~peri
    for key, data in [('bianca_probability',probs),('WMH_mask',lesion.byte()),
                      ('WMH_periventricular',peri.byte()),('WMH_deep',deep.byte())]:
        put(data,t1,out/(key+'.nii.gz'))
    voxel = abs(float(np.linalg.det(t1.affine[:3,:3])))
    volumes = {}
    with (out/'wmh_volume.tsv').open('w') as fp:
        print('region','voxels','volume_mm3',sep='\t',file=fp)
        for key, name, data in [(ms.key(878),'total',lesion),(ms.key(123),'periventricular',peri),(ms.key(124),'deep',deep)]:
            n = int(data.sum())
            volumes[key] = n*voxel
            print(name,n,format(n*voxel,'.6f'),sep='\t',file=fp)
    qc['seconds_total'] = time.monotonic()-start
    qc['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    save_stage(out, 'bianca', volumes, qc)


@torch.no_grad()
def measurecost1(source, target, weight, init=None, *, return_details=False):
    """Measure FLIRT default weighted cost at init, with no registration search.

    The three images must be 3D nibabel images. Weight lives in target space.
    The 4x4 init matrix maps source to target in FSL scaled millimetres.
    """
    from fnit.flirt.core import _DefaultFLIRTEngine
    def matrix(im):
        if im.ndim!=3:
            raise ValueError('measurecost1 requires 3D images')
        return np.ascontiguousarray(np.asanyarray(im.dataobj),dtype=np.float32)
    if target.shape!=weight.shape or not np.allclose(target.affine, weight.affine,atol=.001):
        raise ValueError('Reference weight geometry')
    engine = _DefaultFLIRTEngine(matrix(source),matrix(target),source.affine,target.affine,
        source.header.get_zooms()[:3],target.header.get_zooms()[:3],
        device=dev, initial_matrix=init, reference_weight=matrix(weight),
        execution='cuda_fast', angular_search=False, candidate_batch_size=1,
        memory_budget_gb=12)
    # The default initial level is 8 mm. FLIRT retains this level when 1 mm is
    # below the available minimum sampling, then refreshes the moving image.
    engine.set_scale(1.)
    engine.level.cost.smooth_size = 1.
    value, _ = engine._schedule_measure([(0.,np.eye(4))])[0]
    if not math.isfinite(value):
        raise ValueError('Nonfinite alignment cost')
    details = dict(reference_sizes=engine.level.reference_sizes,
                   bins=int(engine.level.cost.bins))
    return (float(value),details) if return_details else float(value)


@torch.no_grad()
def alignment(session, out, assets):
    """FLIRT measurecost1 schedule using the pinned FNIT correlation-ratio engine."""
    start = time.monotonic()
    def read(name, root=out):
        return nb.load(root/(name+'.nii.gz'))
    t1 = read('T1_brain_pre')
    mask = read('T1_mask')
    flair = put(get_tensor(read('FLAIR_registered'))*(get_tensor(mask)>0),t1,out/'FLAIR_brain_pre.nii.gz') if (out/'FLAIR_registered.nii.gz').exists() else None
    ref = read('MNI152_T1_1mm_brain',assets)
    standard_mask = read('MNI152_T1_1mm_brain_mask',assets)
    linear = np.loadtxt(out/'T1_to_MNI_linear.mat')
    values, details = {}, {}
    for key, source, target, weight, init in (
        (ms.key(848), t1, ref, standard_mask, linear),
        (ms.key(849), read('T1_brain_pre_to_MNI'), ref, standard_mask, np.eye(4)),
        (ms.key(853), flair, t1, mask, np.eye(4)),
    ):
        if source is None:continue
        values[key], details[key] = measurecost1(source, target, weight, init, return_details=True)
        clean()
    save_stage(out,'alignment',values,dict(seconds_total=time.monotonic()-start,
               schedule='measurecost1',levels=details,peak_allocated_bytes=torch.cuda.max_memory_allocated()))

