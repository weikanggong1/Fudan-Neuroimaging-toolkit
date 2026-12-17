"""FIRST 336-subject shape and conditional appearance model, evaluated on CUDA."""
from __future__ import annotations

import io
import math
import numpy as np
import torch
import torch.nn.functional as F

from .registration import check_resource
from fnit.connectome.masks import maskfilter_six_connected


DEVICE = "cuda:0"
# run_first_all order controls ties when labels overlap.
LABELS = {"L_Accu":26,"L_Amyg":18,"L_Caud":11,"L_Hipp":17,"L_Pall":13,"L_Puta":12,
          "L_Thal":10,"R_Accu":58,"R_Amyg":54,"R_Caud":50,"R_Hipp":53,
          "R_Pall":52,"R_Puta":51,"R_Thal":49,"BrStem":16}
NMODES = {"Accu":50,"Amyg":50,"Caud":30,"Hipp":30,"Pall":40,"Puta":40,"Thal":40,"BrStem":40}


def model_spec(name):
    structure = name.split("_")[-1]
    reference = None
    fast = structure not in ("Thal","Puta","Pall")
    if not fast:
        model = f"05mm/{name}_05mm.bmv"
    elif structure in ("Amyg","Caud","Hipp"):
        model = f"intref_thal/{name}.bmv"
        reference = name[0]+"_Thal"
    else:
        model = f"{name}_bin.bmv"
    return f"first/models_336_bin/{model}", NMODES[structure], reference, fast


def read_bmv(path):
    """Parse Oxford's little-endian BMV variant, without external VTK readers."""
    raw = io.BytesIO(path.read_bytes())
    if (not raw.readline().startswith(b"# vtk") or raw.readline()[:4] != b"*\x00\x00\x00"
            or raw.readline().strip()!=b"BINARY" or raw.readline().strip()!=b"DATASET POLYDATA"):
        raise ValueError(f"Unsupported FIRST binary header: {path}")

    def read_array(shape, dtype="<f4"):
        count = math.prod(shape)
        return np.frombuffer(raw.read(count*4), dtype=dtype, count=count).reshape(shape)

    vertices = read_array((int(raw.readline().split()[1]), 3))
    cells = read_array((int(raw.readline().split()[1]), 4), "<i4")
    fields = {}
    for _ in range(int(raw.readline().split()[-1])):
        name, rows, cols, dtype = raw.readline().split()
        if dtype != b"float":
            raise ValueError("Expected float32 BMV fields")
        fields[name.decode()] = read_array((int(rows), int(cols)))
    n = int(fields["numSubjects"].item())
    if (n != 336 or len(vertices) != int(fields["numPoints"].item())
            or not (cells[:, 0] == 3).all() or cells[:, 1:].min()<0 or cells[:, 1:].max()>=len(vertices)):
        raise ValueError("Invalid mesh geometry or unexpected training set")

    def modes(prefix):
        return np.stack([fields[prefix+str(i)] for i in range(n)])
    return dict(points=vertices, triangles=cells[:,1:], shape=modes("mode"),
                appearance=modes("Imode"), eigen=fields["eigenValues"].ravel()[:n],
                mean=fields["Imean"], precision=fields["iCondPrec0"],
                variance=fields["iCondEigs0"].ravel(), noise=fields["ErrPriors0"][0,1],
                label=int(fields["labels"].item()), count=n)


def _scan(start, delta, step):
    """Sample every segment at fixed physical distances, retaining the origin."""
    lengths = torch.linalg.vector_norm(delta, dim=1)
    direction = delta/lengths.clamp_min(1e-12)[:,None]
    index, k = torch.where(torch.arange(int(lengths.max()/step)+1,device=DEVICE)[None,:]*step
                           <= lengths[:,None])
    return start[index] + direction[index]*(k[:,None]*step), index


def rasterize(vertices, cells, spacing, shape):
    """FIRST mesh scan conversion and six-connected exterior flood fill in a local ROI."""
    a,b,c = vertices[cells].unbind(1)
    scale = float(spacing.min())
    edge, face = _scan(b, a-b, .5*scale)
    points, _ = _scan(c[face], edge-c[face], .25*scale)
    vox = torch.floor(points/spacing + .5).long()
    lo, hi = vox.amin(0)-2, vox.amax(0)+3
    if (lo<0).any() or (hi>torch.tensor(shape,device=DEVICE)).any():
        raise ValueError("FIRST mesh or padding outside T1 grid, check registration")
    region = tuple(slice(i,j) for i,j in zip(lo.tolist(), hi.tolist()))
    surface = torch.zeros((hi-lo).tolist(), device=DEVICE, dtype=torch.bool)
    surface[tuple((vox-lo).T)] = True
    exterior = ~surface
    exterior[1:-1,1:-1,1:-1] = False
    while True:
        prior = exterior
        for _ in range(4):
            exterior = maskfilter_six_connected(exterior, "dilate", passes=1) & ~surface
        if torch.equal(prior,exterior):
            break
    inside = ~(surface|exterior)
    if not inside.any():
        raise ValueError("No interior voxels after mesh rasterization")
    return region, inside, surface


def local_mode(image, roi):
    """Mode of intensities strictly inside the mesh using 128 equal-width bins."""
    region, inside, _ = roi
    selected = image[region][inside]
    low, high = torch.aminmax(selected)
    if not high > low:
        raise ValueError("Constant intracranial intensities")
    width = (high-low)/128.
    index = ((selected-low)/width).long().clamp_(0,128)
    best = torch.bincount(index,minlength=129)[:128].argmax()
    return low+(best+.5)*width


def _incident_faces(triangles, vertex_count):
    """Each row enumerates faces at one vertex. The last (zero) face pads short rows."""
    faces = np.asarray(triangles, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or not (0 <= faces.min() and faces.max() < vertex_count):
        raise ValueError("Invalid model triangle indices")
    # Retain corner order, then face order. Concurrent index_add_ reductions in
    # float32 can perturb the two-sided probes enough to change the search path.
    vertices = faces.T.reshape(-1)
    order = np.argsort(vertices, kind="stable")
    counts = np.bincount(vertices, minlength=vertex_count)
    if not counts.min() or counts.max() > 128:
        raise ValueError("Invalid FIRST mesh valence")
    offsets = np.repeat(np.cumsum(counts) - counts, counts)
    table = np.full((vertex_count, counts.max()), len(faces), dtype=np.int64)
    table[vertices[order], np.arange(len(order)) - offsets] = order % len(faces)
    return table


class Shape:
    def __init__(self, root, name, t1_to_std):
        relative, self.dims, self.ref, self.use_fast = model_spec(name)
        data = read_bmv(check_resource(root,relative))
        self.name, self.count = name, data["count"]
        if data["label"] != LABELS[name]:
            raise ValueError(f"Wrong structure label: {name}")
        def to_gpu(key, dtype=torch.float32):
            return torch.as_tensor(np.array(data[key], copy=True), device=DEVICE, dtype=dtype)
        self.faces = to_gpu("triangles", torch.long)
        affine = torch.as_tensor(t1_to_std, device=DEVICE, dtype=torch.float64)
        inv = torch.linalg.inv(affine)
        self.mean = (to_gpu("points",torch.float64) @ inv[:3,:3].T + inv[:3,3]).float()
        p = len(self.mean)
        self.incident = torch.as_tensor(_incident_faces(data['triangles'], p), device=DEVICE)
        # Decompose weighted transformed shape modes on a 336 x 336 Gram matrix.
        # This recovers the same covariance eigenspace as two consecutive SVDs.
        original = to_gpu("shape",torch.float64)
        mapped = (original @ inv[:3,:3].T).reshape(self.count,-1)
        mapped *= to_gpu("eigen",torch.float64).sqrt()[:,None]
        eig, modes = torch.linalg.eigh(mapped @ mapped.T)
        modes = modes[:,-self.dims:].flip(1)
        self.scale = eig[-self.dims:].flip(0).sqrt().float()
        transformed = modes.T @ mapped
        self.displacement = transformed.float()
        native_basis = (transformed.view(self.dims,p,3) @ affine[:3,:3].T).reshape(self.dims,-1)
        coupling = native_basis @ original.reshape(self.count,-1).T
        self.intensity_modes = (coupling @ to_gpu("appearance",torch.float64).reshape(self.count,-1)).float()
        self.appearance = to_gpu("mean").flatten()
        self.precision = to_gpu("precision")
        self.noise = 0.5/float(data["noise"])
        self.adjust = to_gpu("variance").reciprocal()-self.noise
        if self.precision.shape != (self.count,p*13) or not torch.isfinite(self.scale).all():
            raise ValueError("Invalid conditional intensity model")
        self.distance = torch.linspace(-3,3,13,device=DEVICE)[None,None,:,None]

    def vertices(self, parameters):
        return self.mean + (parameters @ self.displacement).reshape(-1, len(self.mean),3)

    def costs(self, parameters, normalized, spacing, mode):
        points = self.vertices(parameters)
        tri = points[:,self.faces]
        normals = torch.linalg.cross(tri[:,:,2]-tri[:,:,0], tri[:,:,1]-tri[:,:,0])
        padded = F.pad(normals, (0, 0, 0, 1))
        area = padded[:, self.incident].sum(dim=2, dtype=torch.float64).float()
        unit = F.normalize(area, dim=2)
        grid = (points[:,:,None,:] + self.distance * unit[:,:,None,:]) / spacing
        grid = grid * self.voxel_to_normalized - 1.
        samples = F.grid_sample(normalized,grid[None,...],align_corners=True,
                                padding_mode="zeros",mode="bilinear")[0,0].flatten(1)
        predicted = self.appearance + parameters @ self.intensity_modes
        residual = samples - predicted - mode
        # The low-rank conditional precision correction nearly cancels the
        # isotropic term. Use FP64 for this contraction and scalar reductions.
        residual = residual.double()
        projected = residual @ self.precision64.T
        likelihood = (projected.square() * self.adjust).sum(1) + self.noise*residual.square().sum(1)
        alpha = self.count - 1./self.count
        shape_norm = parameters.double().square().sum(1) * alpha/(alpha-2.)
        ni, ns = len(self.appearance), self.mean.numel()
        denominator = alpha + shape_norm
        return (.5*ni*torch.log(denominator/(alpha+ns))
                +.5*(alpha+ni+ns)*torch.log1p((self.count-1)*likelihood/denominator)
                +.5*(alpha+ns)*torch.log1p(shape_norm/alpha)).float()

    def fit(self, image, spacing, reference=None, *, ref_fit=False):
        """Joint shape/appearance optimization with batched two-sided mode probes."""
        n = 10 if ref_fit else self.dims
        spacing = torch.as_tensor(spacing,device=DEVICE,dtype=torch.float32)
        normalized = image.permute(2,1,0).contiguous()[None,None]
        self.voxel_to_normalized = 2./(torch.tensor(image.shape,device=DEVICE)-1)
        self.precision64 = self.precision.double()
        if reference is None:
            mode = local_mode(image, rasterize(self.mean, self.faces, spacing, image.shape))
            step = .5
        else:
            mode, step = reference
        basis = torch.eye(self.dims, device=DEVICE)[:n]
        probes = torch.cat((basis,-basis))
        zero = torch.zeros((self.dims,),device=DEVICE)
        line = torch.arange(30,device=DEVICE)[:,None]

        def evaluate(x):
            return self.costs(x, normalized, spacing, mode)

        def gradient(x):
            costs = evaluate(torch.cat([x[None],x+step*probes]))
            plus, minus = costs[1:].chunk(2)
            slope = (minus-plus)/(2*step*self.scale[:n])
            slope[(plus>costs[0]) & (minus>costs[0])] = 0.
            return F.pad(F.normalize(slope, dim=0),(0,self.dims-n)), costs[0]

        x = zero
        direction, initial = gradient(x)
        prior = direction
        cumulative = 0.
        final = initial
        for iteration in range(40):
            if not torch.isfinite(direction).all():
                raise ValueError("Nonfinite search direction")
            candidates = (x+line*step*direction).clamp(-60,60)
            path = evaluate(candidates)
            # Stop after four consecutive unsuccessful line probes.
            record = path < F.pad(path[:-1].cummin(0).values,(1,0),value=math.inf)
            best_at = (record*line[:,0]).cummax(0).values
            viable = ((line[:,0]-best_at)>=4).cumsum(0)==0
            idx = path.masked_fill(~viable,math.inf).argmin()
            selected = candidates[idx]
            distance = float((x-selected).square().sum())
            x, final = selected, path[idx]
            if distance < .01:
                step *= .5
                if step < .15:
                    break
            new, _ = gradient(x)
            cumulative = cumulative + prior.square().sum()
            gamma = (2*new.square().sum()-(new*prior).sum())/cumulative.clamp_min(1e-12)
            direction = (1+gamma)*new
            prior = new
        if not torch.isfinite(final):
            raise ValueError(f"Failed FIRST objective: {self.name}")
        points = self.vertices(x)[0]
        roi = rasterize(points, self.faces, spacing, image.shape)
        return points, roi, dict(iterations=iteration+1,initial_cost=float(initial),
                                 cost=float(final),intensity_mode=float(mode),last_step=step,
                                 coefficients=x[:n].tolist())
