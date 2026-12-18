"""FLAIR-assisted pial placement on an existing FNIT mesh. No external commands."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import time
import numpy as np
import nibabel as nb
import torch
import torch.nn.functional as F
from fnit.recon_all.mesh_collisions_gpu import Grid, Solver
from fnit.recon_all.mesh_deform_gpu import normals
from fnit.recon_all.mesh_refinement_gpu import _geometry, _sample


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _tensor(image, device):
    array = np.array(image.dataobj, dtype=np.float32, order='C', copy=True)
    _check(array.ndim == 3 and np.isfinite(array).all(), 'Expected a finite 3D FLAIR')
    return torch.as_tensor(array, device=device)


def _resample(volume, source, reference):
    """Pull registered T1-grid FLAIR onto the subject's conformed grid using scanner RAS."""
    matrix = torch.as_tensor(np.linalg.solve(source.affine,reference.affine), device=volume.device,
                             dtype=torch.float64)
    axes = [torch.arange(n,device=volume.device,dtype=torch.float64) for n in reference.shape]
    result = volume.new_empty(reference.shape)
    scale = matrix.new_tensor(source.shape)-1
    for idx in axes[0].split(12):
        coords = torch.stack(torch.meshgrid(idx,axes[1],axes[2],indexing='ij'),-1)
        grid = (2*(coords@matrix[:3,:3].T+matrix[:3,3])/scale - 1).flip(-1)
        block = F.grid_sample(volume[None,None], grid.float()[None],mode="bilinear",
                              padding_mode="zeros",align_corners=True)[0,0]
        result[idx.long()] = block
    return result


def prepare_images(subject, image, flair, device, *, normalized=False):
    """Use the anatomical pipeline's existing FLAIR registration. Never infer the contrast."""
    p = Path(flair)
    src = nb.load(p)
    tk = np.array([[-1,0,0,128],[0,0,1,-128],[0,-1,0,128],[0,0,0,1]],dtype=float)
    _check(image.shape == (256,256,256) and np.allclose(image.header.get_vox2ras_tkr(), tk),
           'FLAIR pial placement requires conformed 1 mm tkRAS geometry')
    seg_image = nb.load(subject/'mri/aseg.presurf.mgz')
    _check(seg_image.shape == image.shape and np.allclose(seg_image.affine,image.affine,atol=1.e-4),
           'Inconsistent presurface segmentation')
    seg = torch.as_tensor(np.array(seg_image.dataobj,dtype=np.int16,order='C'),device=device)
    raw = _tensor(src,device)
    if src.shape == image.shape and np.allclose(src.affine,image.affine,atol=1e-5):
        aligned = raw
    else:
        _check(not normalized, 'Reference FLAIR and matched surface grids differ')
        aligned = _resample(raw,src,image)
    wm = (seg==2) | (seg==41)
    gm = (seg==3) | (seg==42)
    _check(wm.sum()>10000 and gm.sum()>10000,'Missing white or cortical gray matter')
    coverage = float(((aligned>0)&gm).sum()/gm.sum())
    _check(coverage>.90, 'Insufficient FLAIR support on the cortical gray matter mask')
    center = aligned[wm].median()
    _check(center>0, 'No usable white-matter FLAIR')
    factor = 1. if normalized else float(110./center)
    aligned = aligned.clamp_min(0).mul_(factor)
    stats = torch.quantile(aligned[gm],aligned.new_tensor([.1,.5,.9]))
    _check(stats[2]>stats[0] and stats[1]>0, 'No usable cortical FLAIR contrast')
    return aligned,seg,dict(source_sha256=digest(p),scale=factor,gm_coverage=coverage,
                            gm_q10_q50_q90=stats.tolist(),normalized_reference=normalized)


def graph_for_surface(faces, n):
    """Build incident faces and one-ring neighborhoods for arbitrary matched reference meshes."""
    source = faces.flatten()
    other = faces.roll(-1,1).flatten()
    order = source.argsort(stable=True)
    degree = torch.bincount(source,minlength=n)
    width = int(degree.max())
    _check(degree.min()>=3 and width<100,'Malformed surface connectivity')
    slot = torch.arange(len(source),device=faces.device)-(degree.cumsum(0)-degree)[source[order]]
    incident = faces.new_full((n,width),len(faces))
    incident[source[order],slot] = order//3
    neighbors = faces.new_full((n,width),n)
    neighbors[source[order],slot] = other[order]
    return SimpleNamespace(faces=faces,incident=incident,neighbors=[(neighbors,degree)]*8)


def _neighbors(graph):
    table,degree = graph.neighbors[7]
    valid = torch.arange(table.shape[1],device=table.device)[None] < degree[:,None]
    return torch.where(valid,table,torch.arange(len(table),device=table.device)[:,None])


def _local_thresholds(volume, seg, mid):
    """Estimate the low shoulders of the FLAIR gray-matter peak in a 15 mm box."""
    line = torch.arange(-7,8,device=mid.device)
    offset = torch.cartesian_prod(line,line,line)
    vox = torch.stack((128-mid[:,0],128-mid[:,2],128+mid[:,1]),1).round().long()
    gray = (seg==3)|(seg==42)
    fallback = volume[gray].median().clamp(110,250)
    # The histogram width is 2 normalized intensity units. Smooth before peak finding.
    quantized = torch.where(gray, (volume*.5).round().clamp(1,159).short(),0).view(-1)
    bins = torch.arange(160,device=mid.device)[None]
    filt = mid.new_tensor([1,2,3,4,5,4,3,2,1])[None,None]/25
    valid_peak = (bins>=52)&(bins<=112)
    out = []
    for center in vox.split(768):
        points = center[:,None,:]+offset
        valid = (points.amin(2)>=0)&(points.amax(2)<256)
        xyz = points.clamp_(0,255)
        idx = (xyz[...,0]*256+xyz[...,1])*256+xyz[...,2]
        values = torch.where(valid, quantized[idx], 0).long()
        hist = mid.new_zeros((len(center),160))
        hist.scatter_add_(1, values, torch.ones_like(values,dtype=mid.dtype))
        hist[:,0] = 0
        smooth = F.conv1d(hist[:,None],filt,padding=4)[:,0]
        peak,pos = torch.where(valid_peak,smooth,0.).max(1)
        ok = (hist.sum(1)>=50)&(peak>1.)
        def crossing(frac):
            low = (bins<pos[:,None]) & (smooth < peak[:,None]*frac)
            return 2.*torch.where(low,bins,0).amax(1)
        lower = torch.where(ok,crossing(.01),fallback*.75).clamp(110,230)
        upper = torch.where(ok,crossing(.50),fallback*.90).clamp(130,260)
        out.append(torch.stack((lower,upper),1))
    return torch.cat(out).unbind(1)


def _profiles(volume, seg, white, pial, graph, cortex, side):
    """Search within the T1 ribbon and out along the normal, in millimetres."""
    n = len(white)
    axis = normals(pial,graph)
    vector = pial-white
    length = vector.norm(dim=1)
    unit = F.normalize(vector,dim=1)
    eligible = cortex & (length>.8) & (length<6) & ((axis*unit).sum(1)>.2)
    low,high = _local_thresholds(volume,seg,(white+pial)*.5)
    allowed = (seg==0)|(seg==3 if side=='lh' else seg==42)
    gap = torch.arange(0,31,device=white.device,dtype=white.dtype)*.1
    deltas = []
    for ix in torch.arange(n,device=white.device).split(10000):
        ray = unit[ix]
        inward = pial[ix,None,:]-gap[None,:,None]*ray[:,None,:]
        interior = _sample(volume,inward[None])[0]
        invalid = (interior<low[ix,None]) | (interior>300)
        # Find the first sustained transition to non-gray signal, scanning from white towards pial.
        pairs = invalid[:,:-1]&invalid[:,1:]
        deep = gap[None,1:]<(length[ix,None]-.7)
        last_dark = torch.where(pairs&deep,gap[None,1:],0.).amax(1)
        outward = pial[ix,None,:]+gap[None,:,None]*axis[ix,None,:]
        exterior = _sample(volume,outward[None])[0]
        origin = outward.round().long()
        a,b,c = origin.unbind(-1)
        xyz = torch.stack((128-a,128-c,128+b),2)
        ok = (xyz.amin(2)>=0) & (xyz.amax(2)<256)
        tissue = allowed[tuple(xyz.clamp(0,255).unbind(-1))]
        gray = (exterior>=high[ix,None]) & (exterior<=300) & ok & tissue
        outward_step = (gray.int().cumprod(1).sum(1)-1).clamp_min(0)*.1
        # Keep the local T1 solution where neither side provides a sustained decision.
        step = torch.where(last_dark>.05,-last_dark,torch.where(outward_step>=.2,outward_step,0.))
        deltas.append(step)
    displacement = torch.cat(deltas)
    limit = torch.minimum(length*.55,length.new_full(length.shape,1.25))
    target = torch.where(eligible,displacement.clamp(-limit,limit),0.)
    # Regularize in mesh space while pinning the medial wall.
    neighbors = _neighbors(graph)
    regular = target.clone()
    for _ in range(8):
        regular = torch.where(eligible,.18*target + .82*regular[neighbors].mean(1),0.)
    step = torch.where(eligible,.70*regular.clamp(-limit,limit),0.)
    candidate = torch.where((step<0)[:,None],pial+step[:,None]*unit,pial+step[:,None]*axis)
    return candidate,dict(eligible=int(eligible.sum()),inside_threshold_median=float(low.median()),
             outside_threshold_median=float(high.median()),inward_targets=int((target<0).sum()),
             outward_targets=int((target>0).sum()),mean_requested_mm=float(step[eligible].mean()))


def _screen(white, pial, solver, white_grid, white_self):
    pial_grid = Grid(pial,solver.faces)
    wi,pi = solver.intersections(white,pial_grid,same=False)
    pj,wj = solver.intersections(pial,white_grid,same=False)
    return torch.stack((wi|wj,pi|pj,white_self,solver.intersections(pial,pial_grid)))


def _face_normals(x,faces):
    a,b,c = x[faces].unbind(1)
    return torch.linalg.cross(b-a,c-a)


def _safe_update(white, pial, candidate, solver):
    graph = solver.graph
    tri = solver.faces
    near = _neighbors(graph)
    wm = Grid(white,tri)
    baseline = _screen(white,pial,solver,wm,solver.intersections(white,wm))
    pinned = baseline.any(0)[near].any(1)
    initial = _face_normals(pial,tri)
    initial_norm = initial.norm(dim=1)
    direction = candidate-pial
    xyz = torch.where(pinned[:,None],pial,candidate)
    # Backtrack only incident proposals. A final rollback to the actual T1 coordinates
    # bounds both movement and the set of previously affected vertices.
    accepted = False
    for iteration in range(26):
        current = _screen(white,xyz,solver,wm,baseline[2])
        bad = (current & ~baseline).any(0)
        norm = _face_normals(xyz,tri)
        ratio = norm.norm(dim=1)/initial_norm.clamp_min(1e-12)
        wrong = ((norm*initial).sum(1)<=0) | (ratio<.20) | (ratio>4.)
        wrong &= initial_norm>1e-10
        bad[tri[wrong].reshape(-1)] = True
        if not bad.any():
            accepted = True
            break
        if iteration<10:
            # Attenuate a one-ring around each current invalid triangle. Never grow
            # an old pinned patch into unaffected cortex between iterations.
            restore = bad | bad[near].any(1)
            xyz = torch.where(restore[:,None],torch.lerp(xyz,pial,.5),xyz)
        else:
            pinned |= bad | bad[near].any(1)
            xyz = torch.where(pinned[:,None],pial,xyz)
    _check(accepted, f'Unresolved FLAIR geometry: {int(bad.sum())} vertices, {int(wrong.sum())} faces')
    dist = (xyz-pial).norm(dim=1)
    _check(torch.isfinite(xyz).all() and dist.max()<=1.251, 'Displacement exceeded the safety bound')
    _check((dist>1.e-4).any(), 'No supported FLAIR update')
    summary = dict(initial=baseline.sum(1).tolist(),final=current.sum(1).tolist(),passes=iteration,
                   restored_vertices=int(((direction.norm(dim=1)>1e-4)&(dist<=1e-4)).sum()))
    return xyz,summary


@torch.no_grad()
def refine_hemisphere(white, pial, cortex, volume, labels, side, solver):
    _check(side in ('lh','rh') and white.is_cuda and pial.is_cuda, 'Expected one CUDA hemisphere')
    _check(white.shape==pial.shape==(len(cortex),3) and cortex.dtype==torch.bool and cortex.any(),
           'Invalid cortical surface or ROI')
    proposed,record = _profiles(volume,labels,white,pial,solver.graph,cortex,side)
    final,screen = _safe_update(white,pial,proposed,solver)
    _check(torch.equal(final[~cortex],pial[~cortex]), 'Movement outside the initial cortical mask')
    displacement = final-pial
    dist = displacement[cortex].norm(dim=1)
    record.update(cortex_vertices=int(cortex.sum()),moved_vertices=int((dist>1e-4).sum()),
          mean_mm=float(dist.mean()),maximum_mm=float(dist.max()),
          p95_mm=float(torch.quantile(dist,.95)),screen=screen,
          final_intersection_free=not any(screen['final']),
          signed_mean_mm=float((displacement*normals(pial,solver.graph)).sum(1)[cortex].mean()))
    return final,record


def flair_report_valid(subject, flair):
    report_path = subject/'scripts/flair_pial.json'
    if not report_path.exists():
        return False
    info = json.loads(report_path.read_text())
    _check(info['used'] and info['input']['source_sha256']==digest(flair),
           'Existing FLAIR refinement is from another acquisition')
    for rel,h in info['digests'].items():
        _check(digest(subject/rel)==h,'Changed FLAIR refinement intermediate')
    for side in ('lh','rh'):
        a,f = nb.freesurfer.read_geometry(subject/f'surf/{side}.pial')
        b,g = nb.freesurfer.read_geometry(subject/f'surf/{side}.pial.FLAIR')
        _check(np.array_equal(a,b) and np.array_equal(f,g),'Final pial geometry mismatch')
    return True


class FlairPial:
    """Optional run_mesh_recon hook. Refinement precedes every definitive morphometric output."""
    def __init__(self, image_path):
        self.image_path = Path(image_path)

    @torch.no_grad()
    def __call__(self, root, image, solver, surfaces, cortex):
        start = time.perf_counter()
        white,pial = surfaces
        device = white.device
        volume,labels,info = prepare_images(root,image,self.image_path,device)
        dst = root/'mri/FLAIR.mgz'
        nb.save(nb.MGHImage(volume.cpu().numpy(),image.affine),dst)
        paths = [dst]
        screens = {}
        qc = dict(input=info,method='FNIT FLAIR local gray peak thresholds and bounded profile update',
                  white_changed=False,hemispheres={},used=True,
                  registration='pre-aligned T1-space FLAIR, sampled on orig.mgz by scanner RAS')
        refined = []
        for i,side in enumerate(('lh','rh')):
            final,details = refine_hemisphere(white[i],pial[i],cortex[i],volume,labels,side,solver)
            refined.append(final)
            qc['hemispheres'][side] = details
            counts = details['screen']
            screens[side+'.between'] = counts
            for name,idx in (('white',2),('pial',3)):
                screens[side+'.'+name] = dict(initial_vertices=counts['initial'][idx],
                                              residual_vertices=counts['final'][idx])
            _geometry(root,side+'.pial.FLAIR',final,solver.graph.faces,image.header)
            paths.extend([root/f'surf/{side}.pial.T1',root/f'surf/{side}.pial.FLAIR'])
        qc['digests'] = {str(p.relative_to(root)):digest(p) for p in paths}
        qc['seconds'] = time.perf_counter()-start
        qc['screen_pass'] = all(r['final_intersection_free'] for r in qc['hemispheres'].values())
        (root/'scripts').mkdir(exist_ok=True)
        (root/'scripts/flair_pial.json').write_text(json.dumps(qc,indent=2,allow_nan=False)+'\n')
        return torch.stack(refined),qc,screens
