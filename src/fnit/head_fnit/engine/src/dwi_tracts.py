"""FNIT CUDA BEDPOSTX and protocol-based tractography for HEAD diffusion scans."""
import json
from pathlib import Path
from decimal import Decimal
from time import monotonic
import torch
import torch.nn.functional as F
import nibabel as nb
from dwi import D, PARAMS, bindings, ensure, save, tensor, write


def bedpost(out):
    """Fit three fibre populations per voxel using all diffusion shells."""
    from fnit.bedpostx import FNIT_bedpostx
    folder = out / 'bedpost_input'
    folder.mkdir(exist_ok=True)
    for target, source in {
        'data.nii.gz': out / 'eddy/data.nii.gz',
        'nodif_brain_mask.nii.gz': out/'eddy/nodif_brain_mask.nii.gz',
        'bvals': out / 'bids_input/AP.bval',
        'bvecs': out/'bids_input/AP.bvec',
    }.items():
        path = folder / target
        if not path.exists():
            path.symlink_to(source)
        ensure(source.is_file() and path.samefile(source), f'wrong input {path}')
    config = dict(nfibres=3, model=2, burnin=3000, njumps=1250, sample_every=25,
                  ard_weight=1., chunk_size=8192, seed=8665904, cuda_summary=True)
    result = FNIT_bedpostx(device=D, threads=2, **config)(
        subject_dir=folder, output_dir=out/'bedpostX', overwrite=True)
    ensure(result.nsamples == 50 and result.nvoxels > 0, 'invalid BEDPOSTX samples')
    return dict(config=config, nvoxels=result.nvoxels, nsamples=result.nsamples)


def protocols(assets, mapping):
    root = assets / 'bb_autoPtx'
    items = {}
    for line in (root/'structureList').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        name, multiplier, _ = line.split()
        ensure(('FA', name) in mapping and name not in items, 'unknown or repeated tract')
        masks = root / 'protocols' / name
        files = {k: masks/(k+'.nii.gz') for k in ('seed', 'target', 'exclude')}
        if (masks/'stop.nii.gz').is_file():
            files['stop'] = masks/'stop.nii.gz'
        for path in files.values():
            ensure(path.is_file(), f'missing AutoPtx ROI {path}')
        items[name] = (int(300 * Decimal(multiplier)), (masks/'invert').exists(), files)
    ensure(len(items) == 27, 'expected all 27 UKB tract protocols')
    return items


def map_protocols(out, folder, items):
    """Share the FNIT forward/inverse fields across the 27 protocols."""
    from fnit.probtrackx.mni_masks import prepare_mni_masks
    files = [f for _, _, masks in items.values() for f in masks.values()]
    prepared, _ = prepare_mni_masks(
        out/'bedpostX', folder, mni_reference=None, diff2struct_mat=None,
        struct2mni_warp=None, diff2mni_warp=None, dmri_pipeline_dir=out,
        registration_backend='tbss', device=D, overwrite=True, waypoints=files)
    result = dict(zip(files, prepared['waypoints'], strict=True))
    save(folder/'mask_index.json', {str(k):str(v) for k, v in result.items()})
    return result


def walk(model, starts, generator, reverse=None):
    """Call the native FNIT CUDA kernel without transferring path histories to host."""
    from fnit.probtrackx._triton import _walk_kernel
    count = len(starts)
    half = model.nsteps // 2
    history = torch.full((count, half), -1, dtype=torch.int32, device=D)
    first = torch.zeros_like(starts, memory_format=torch.contiguous_format)
    seed = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=D, generator=generator)
    _walk_kernel[((count+127)//128,)](
        starts.contiguous(), reverse if reverse is not None else starts.contiguous(),
        model._mask, model._theta, model._phi, model._fraction, history, first, seed,
        count, half, *model._shape, model._ntime, model._theta.shape[0],
        *model._step_voxel, model.cthr, model.fibthresh, reverse is not None,
        model.fibst - 1 + (16 if model.usef else 0) +
        (0 if model.fibst_explicit else 32 * model.randfib), 128, num_warps=4)
    return history, first


def filter_half(path, target, exclude, stop):
    """Apply FNIT single-waypoint and stop rules on the GPU."""
    valid = path >= 0
    if stop is not None:
        ends = stop[path] & valid
        ends[:, 0] = False
        valid[:, 1:] &= ends[:, :-1].cumsum(1, dtype=torch.int32) == 0
    valid &= ~((exclude[path] & valid).any(1, keepdim=True))
    hit = (target[path[:, 1:]] & valid[:, 1:]).any(1)
    return valid, hit


def count_paths(forward, backward, target, exclude, stop, density):
    valid_a, hit_a = filter_half(forward, target, exclude, stop)
    valid_b, hit_b = filter_half(backward, target, exclude, stop)
    keep = hit_a | hit_b
    forward.masked_fill_(~(valid_a & hit_a[:, None]), -1)
    backward.masked_fill_(~(valid_b & keep[:, None]), -1)
    # FNIT counts each voxel once per accepted streamline, across both halves.
    ordered = torch.cat([forward[keep], backward[keep]], dim=1).sort(dim=1).values
    unique = ordered >= 0
    unique[:, 1:] &= ordered[:, 1:] != ordered[:, :-1]
    indices = ordered[unique].long()
    density.scatter_add_(0, indices, torch.ones_like(indices, dtype=density.dtype))
    return keep.sum()


def track(model, masks, nsamples, inverted, random_seed):
    # Model uses FSL radiological indices. Convert storage orientation once.
    def mask(name):
        value = tensor(masks[name]) > 0
        ensure(tuple(value.shape) == tuple(model._shape), 'diffusion ROI grid mismatch')
        return value.flip(0) if model._flip_x else value
    src, dst = ('target', 'seed') if inverted else ('seed', 'target')
    seed = mask(src)
    target = mask(dst).reshape(-1)
    avoid = mask('exclude').reshape(-1)
    stop = mask('stop').reshape(-1) if 'stop' in masks else None
    coords = seed.permute(2, 1, 0).nonzero().flip(1).float()
    generator = torch.Generator(device=D).manual_seed(random_seed)
    density = torch.zeros(model._mask.numel(), dtype=torch.int32, device=D)
    total = torch.zeros((), dtype=torch.long, device=D)
    if bool(target.any()):
        particles = len(coords) * nsamples
        for start in range(0, particles, model.batch_size):
            end = min(start + model.batch_size, particles)
            idx = torch.arange(start, end, device=D) // nsamples
            starts = model._jitter_seed(coords[idx], generator).contiguous()
            forward, first = walk(model, starts, generator)
            backward, _ = walk(model, starts, generator, first)
            total += count_paths(forward, backward, target, avoid, stop, density)
    result = density.view(model._shape)
    if model._flip_x:
        result = result.flip(0)
    return result, dict(inverted=inverted, seed_voxels=len(coords),
                        nsamples=nsamples, random_seed=random_seed, waytotal=int(total))


def weighted_means(tract, density, reference, maps, mapping):
    if tract == 'mcp':
        # Erode the standard FA >=1000 support twice using the full 3x3x3 cube.
        mask = (tensor(reference) >= 1000).float()[None,None]
        mask = -F.max_pool3d(-F.pad(mask, (2,)*6), 5, stride=1)
        density = density * mask[0,0]
    values = density[density > 0]
    if not values.numel():
        return {}, None
    rank = min(int(values.numel() * .99), values.numel()-1)
    cap = float(f'{float(values.kthvalue(rank+1).values):.6f}')
    if cap <= 0:
        return {}, cap
    weight = (density.clamp_max(cap) * 1e6) / cap
    keep = weight >= 1e5
    w = weight[keep]
    if not w.numel():
        return {}, cap
    den = w.double().sum()
    means = {mapping[key, tract]:float((param[keep]*w).double().sum()/den)
             for key, param in maps.items()}
    return means, cap


@torch.no_grad()
def tracts(out, assets, ids):
    """Use all original UKB AutoPtx volume protocols on FNIT diffusion posteriors."""
    from fnit.probtrackx import FNIT_probtrackx2
    from fnit.applywarp import TorchApplyWarp
    ensure((out/'bedpost.done.json').is_file(), 'missing BEDPOSTX receipt')
    folder = out/'autoPtx'
    folder.mkdir(exist_ok=True)
    mapping = bindings(assets)
    items = protocols(assets, mapping)
    lookup = map_protocols(out, folder, items)
    tracker = FNIT_probtrackx2(device=D, nsteps=2000, steplength=.5, sampvox=.5, batch_size=16384)
    tracker._load_samples(out/'bedpostX')
    reference = nb.load(assets/'FMRIB58_FA_1mm.nii.gz')
    warp = nb.load(out/'registration/dti_FA_to_MNI_warp.nii.gz')
    plan = TorchApplyWarp(device=D).prepare(
        tracker._reference, reference, warp=warp, interpolation='trilinear',
        warp_convention='relative')
    maps = {k:tensor(out/'registration/standard'/(k+'.nii.gz')) for k in PARAMS}
    ensure(all(torch.isfinite(x).all() for x in maps.values()), 'nonfinite MNI maps')
    fields, missing = {}, []
    # Fix each seed by protocol order and write a receipt after each run.
    for ix, (name, (nsamples, invert, files)) in enumerate(items.items()):
        dest = folder/name
        dest.mkdir(exist_ok=True)
        receipt = dest/'track.done.json'
        if receipt.is_file():
            record = json.loads(receipt.read_text())
        else:
            started = monotonic()
            print('TRACK', name, nsamples, invert, flush=True)
            masks = {k:lookup[v] for k,v in files.items()}
            totals = []
            for repeat in range(1+int(invert)):
                density, data = track(tracker, masks, nsamples, bool(repeat), 1977+2*ix+repeat)
                combined = density if not repeat else combined+density
                totals.append(data)
            n = sum(x['waytotal'] for x in totals)
            record = dict(tract=name, runs=totals, waytotal=n, idps={})
            if n:
                native = write(combined.float()/n, tracker._reference, dest/'tractsNorm_dwi.nii.gz')
                warped = plan.apply(native, reference=reference).image
                nb.save(warped, dest/'tractsNorm.nii.gz')
                record['idps'], record['p99'] = weighted_means(name, tensor(warped), reference, maps, mapping)
            record['seconds'] = monotonic()-started
            save(receipt, record)
            print('TRACKED', name, n, len(record['idps']), record['seconds'], flush=True)
        fields.update(record['idps'])
        if not record['idps']:
            missing.append(name)
        save(out/'idps.json', dict(ids, **fields))
    return dict(idps=fields, no_density=missing, tract_count=len(items),
                protocol='FNIT CUDA native diffusion grid + TBSS warp to 1 mm',
                loopcheck=False)

