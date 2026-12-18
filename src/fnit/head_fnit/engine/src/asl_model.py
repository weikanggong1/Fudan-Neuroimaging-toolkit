"""FNIT CUDA multi-PLD continuous-label ASL kinetics.

Delta is control minus label. Durations are seconds. This is an independent
profile-likelihood fit of the consensus equation, not an invocation of BASIL.
"""
from __future__ import annotations

import math
import torch

def _check(condition, message):
    if not condition:
        raise ValueError(message)

def _positive(x, name):
    x=float(x)
    _check(math.isfinite(x) and x>0, name+' must be positive and finite')
    return x

def _design(delays, duration, t1, step, macrovascular):
    """Tissue response per unit signal rate, plus optional arterial windows."""
    last=float(delays[-2])+duration
    grid=torch.arange(0.,last,step,dtype=delays.dtype,device=delays.device)
    # Include every change point exactly. At the upper endpoint only the
    # final delay still has signal; later transit times cannot be separated.
    knots=torch.cat((delays,delays+duration))
    grid=torch.unique(torch.cat((grid,knots[knots<=last],delays.new_tensor([last]))),sorted=True)
    # Use expm1 for a short delivered bolus.
    arrival=torch.maximum(grid[:,None],delays[None,:])
    delivered=(duration+delays[None,:]-arrival).clamp_min(0)
    response=-t1*torch.exp(-arrival/t1)*torch.expm1(-delivered/t1)
    cells=torch.empty_like(grid)
    cells[1:-1]=(grid[2:]-grid[:-2])/2
    cells[0]=(grid[1]-grid[0])/2
    cells[-1]=(grid[-1]-grid[-2])/2
    gates=[]
    if macrovascular:
        # With boxcar boluses, aBAT is identifiable only as an interval.
        # Within one such interval exp(-aBAT/T1b) is absorbed in a positive
        # fitted arterial amplitude. No point aBAT or aBV is inferred.
        boundaries=torch.unique(knots[knots<=last],sorted=True)
        for lo,hi in zip(boundaries[:-1].tolist(),boundaries[1:].tolist()):
            mid=(lo+hi)/2
            gate=((delays<mid)&(delays+duration>mid)).double()
            if gate.any():
                gates.append((lo,hi,gate))
    return grid,cells,response,gates

def _fit_block(y, grouping, counts, grid, cells, b, gates, first, upper):
    """All repetitions retained. The grouped sums are sufficient for the fit."""
    n=y.shape[1]
    sums=y@grouping
    means=sums/counts
    energy=y.square().sum(1,keepdim=True)
    floor=energy.clamp_min(1.e-30)*1.e-14
    q=(b.square()*counts).sum(1).clamp_min(1.e-20)
    cross=sums@b.T
    rate=(cross/q).clamp_min(0)
    sse=(energy-cross*rate).maximum(floor)
    best_sse=sse
    active=torch.zeros_like(sse,dtype=torch.int32)
    precision=q.expand_as(sse)
    art=torch.zeros_like(sse)
    # BIC compares a rate and a transit time against those two parameters
    # plus arterial amplitude and one discrete arterial arrival interval.
    penalty=math.exp(2.*math.log(n)/n)
    penalized=sse
    for code,(lo,hi,gate) in enumerate(gates,1):
        total=(gate.square()*counts).sum()
        shared=b@(gate*counts)
        arterial=sums@gate[:,None]
        orth=q-shared.square()/total
        candidate=(cross-arterial*(shared/total))/orth.clamp_min(1.e-20)
        amplitude=(arterial-candidate*shared)/total
        residual=(energy-candidate*cross-amplitude*arterial).maximum(floor)
        # If the optimum has zero tissue there is no tissue ATT evidence.
        # Keep the arterial-only optimum to detect such cases explicitly.
        no_tissue=(candidate<=0)&(arterial>0)
        residual=torch.where(no_tissue,(energy-arterial.square()/total).maximum(floor),residual)
        amplitude=torch.where(no_tissue,arterial/total,amplitude)
        eligible=(grid>lo)&(orth>1.e-8*q)&(amplitude>0)
        take=eligible&(penalty*residual<penalized)
        best_sse=torch.where(take,residual,best_sse)
        penalized=torch.where(take,penalty*residual,penalized)
        rate=torch.where(take,candidate.clamp_min(0),rate)
        art=torch.where(take,amplitude,art)
        precision=torch.where(take,orth,precision)
        active=torch.where(take,code,active)
    loss,index=penalized.min(1)
    rows=torch.arange(len(y),device=y.device)
    def selected(matrix):
        return matrix[rows,index]
    mode=grid[index]
    mode_rate=selected(rate)
    macro=selected(active)
    raw=selected(best_sse)
    # Normalized profile support with quadrature cell widths. The resulting
    # spread is a model-based approximation, not a Bayesian posterior.
    distance=n*(penalized/loss[:,None]).clamp_min(1.).log()
    profile=torch.exp(-.5*distance)*cells
    profile=profile/profile.sum(1,keepdim=True)
    tbar=(profile*grid).sum(1,keepdim=True)
    # Do not claim infinite precision when a sharp optimum occupies one
    # grid cell. Include that cell's uniform quantization variance.
    spread=(profile*((grid-tbar).square()+cells.square()/12.)).sum(1).sqrt()
    fbar=(profile*rate).sum(1,keepdim=True)
    variance=raw/(n-2.-2.*(macro>0).double())
    fvar=(profile*((rate-fbar).square()+variance[:,None]/precision.clamp_min(1.e-20))).sum(1)
    accepted=distance<=3.841458820694124
    low=torch.where(accepted,grid,torch.inf).amin(1)
    high=torch.where(accepted,grid,-torch.inf).amax(1)
    # Exact flat minima can differ by a few ulps after dot products.
    boundary_left=(distance[:,0]<=1.e-7)|(mode<=first+1.e-8)
    boundary_right=(distance[:,-1]<=1.e-7)|(mode>=upper-1.e-8)
    positive=(mode_rate>0)&(energy[:,0]>0)
    valid=positive&~boundary_left&~boundary_right&torch.isfinite(spread)&(spread>0)
    reliable=valid&(low>first+1.e-8)&(high<upper-1.e-8)
    # Coefficient of determination on delay means weighted by pair counts;
    # RMSE includes all repetitions, even where repeats disagree strongly.
    within=(y-means@grouping.T).square().sum(1)
    total=(counts*(means-y.mean(1,keepdim=True)).square()).sum(1)
    lack=(raw-within).clamp_min(0)
    defined=total>floor[:,0]
    r2=1.-lack/total.clamp_min(1.e-30)
    valid=valid&defined&torch.isfinite(r2)
    reliable=reliable&valid
    lo_art,hi_art=torch.zeros_like(mode),torch.zeros_like(mode)
    for code,(left,right,_) in enumerate(gates,1):
        use=macro==code
        lo_art[use]=left
        hi_art[use]=mode[use].clamp_max(right)
    return dict(att_s=mode,att_sd_s=spread,att_lo_s=low,att_hi_s=high,
                flow_signal=mode_rate,flow_signal_sd=fvar.sqrt(),
                r2=r2,rmse=(raw/n).sqrt(),repeat_noise_sd=(within/(n-len(counts))).sqrt(),
                macro_signal=selected(art),macro_selected=macro>0,
                arterial_window_lo_s=lo_art,arterial_window_hi_s=hi_art,
                valid=valid,reliable=reliable,left_censored=positive&boundary_left,
                right_censored=positive&boundary_right,nonpositive=~positive)

@torch.no_grad()
def fit_asl(delta,pld_s,mask,*,label_duration_s=1.8,labeling='PCASL',blood_t1_s,
            m0=None,efficiency=None,partition_ml_g=None,m0_scale=None,
            background_suppression=None,conditional=False,macrovascular=False,
            grid_step_s=.01,block_size=1024):
    """Fit a single 3D multi-delay run. See bench/ASL_MODEL.md.

    delta and mask are co-located CUDA tensors, [*spatial,pairs] and [*spatial].
    Each pld_s element corresponds to a difference image, not an original
    control/label volume. No intensity clipping or sign flipping is performed.
    Calibration uses M0_tissue = m0 * m0_scale. efficiency is the effective
    labeling efficiency including suppression losses. Conditional fits never
    emit absolute CBF. Use the returned validity masks for all summaries.
    """
    _check(isinstance(delta,torch.Tensor) and delta.is_cuda,'delta must be a CUDA tensor')
    _check(isinstance(mask,torch.Tensor) and mask.device==delta.device,'mask must be on the delta CUDA device')
    _check(delta.ndim>=2 and delta.shape[:-1]==mask.shape,'Spatial shape mismatch')
    _check(mask.dtype==torch.bool or torch.isfinite(mask).all(),'Nonfinite mask')
    _check(isinstance(block_size,int) and 1<=block_size<=2048,'block_size must be 1..2048')
    _check(isinstance(conditional,bool) and isinstance(macrovascular,bool),'Invalid mode flags')
    _check(background_suppression is None or isinstance(background_suppression,bool),'Background suppression must be True, False or None')
    _check(labeling in ('PCASL','CASL','CONTINUOUS_CONDITIONAL'),'Only continuous label trains are supported')
    _check(conditional or (labeling!='CONTINUOUS_CONDITIONAL' and background_suppression is not None),
           'Unknown labeling or suppression requires conditional=True')
    tau=_positive(label_duration_s,'label_duration_s')
    t1=_positive(blood_t1_s,'blood_t1_s')
    step=_positive(grid_step_s,'grid_step_s')
    _check(.002<=step<=.1,'grid_step_s outside 0.002..0.1 s')
    torch.backends.cuda.matmul.allow_tf32=True
    pld=torch.as_tensor(pld_s,dtype=torch.float64,device=delta.device)
    _check(pld.ndim==1 and len(pld)==delta.shape[-1] and torch.isfinite(pld).all() and (pld>=0).all(),
           'One finite nonnegative PLD per control-minus-label pair is required')
    delays,group,counts=torch.unique(pld,sorted=True,return_inverse=True,return_counts=True)
    _check(len(delays)>=(5 if macrovascular else 3) and counts.min()>=2,
           'At least two pairs per delay and three distinct delays (five for macrovascular mode) required')
    _check((float(delays[-1])+tau)/step<4096,'Check time units or increase grid step')
    first=float(delays[0])
    upper=float(delays[-2])+tau
    grouping=(group[:,None]==torch.arange(len(delays),device=delta.device)).double()
    counts=counts.double()
    grid,cells,b,gates=_design(delays,tau,t1,step,macrovascular)
    inside=(mask>0).reshape(-1)
    ix=torch.where(inside)[0]
    _check(len(ix)>0,'Empty ASL mask')
    y=delta.reshape(-1,len(pld))
    out={}
    flags=('valid','reliable','macro_selected','left_censored','right_censored','nonpositive')
    for ib in ix.split(block_size):
        x=y[ib].double()
        _check(torch.isfinite(x).all(),'Nonfinite difference in analysis mask')
        estimates=_fit_block(x,grouping,counts,grid,cells,b,gates,first,upper)
        for k,v in estimates.items():
            if k not in out:
                out[k]=torch.zeros(mask.numel(),device=delta.device,dtype=torch.bool if k in flags else torch.float32)
            if k in flags:
                out[k][ib]=v
            else:
                out[k][ib]=torch.where(estimates['valid'],v,0.).float()
    out={k:v.reshape(mask.shape) for k,v in out.items()}
    out['macro_selected']&=out['valid']
    out['cbf']=out['cbf_sd']=out['cbf_valid']=None
    complete=all(v is not None for v in (m0,efficiency,m0_scale,partition_ml_g))
    calibrated=complete and not conditional
    if calibrated:
        _check(isinstance(m0,torch.Tensor) and m0.shape==mask.shape and m0.device==delta.device,
               'M0 must be aligned with the ASL data and on the same CUDA device')
        alpha=_positive(efficiency,'efficiency')
        _check(alpha<=1,'Effective efficiency must not exceed one')
        lam=_positive(partition_ml_g,'partition_ml_g')
        scale=_positive(m0_scale,'m0_scale')
        valid=out['valid']&torch.isfinite(m0)&(m0>0)
        conversion=6000.*lam/(2.*alpha*scale*m0[valid].double())
        out['cbf_valid']=valid
        for key,rate in [('cbf','flow_signal'),('cbf_sd','flow_signal_sd')]:
            value=torch.zeros_like(out[rate])
            value[valid]=(conversion*out[rate][valid].double()).float()
            _check(torch.isfinite(value).all(),'Nonfinite calibrated flow')
            out[key]=value
    out['meta']=dict(method='Continuous boxcar consensus kinetic equation, nonnegative profiled least squares',
                     labeling=labeling,conditional=conditional,background_suppression=background_suppression,
                     blood_t1_s=t1,label_duration_s=tau,grid_step_s=step,grid_upper_s=upper,
                     pld_s=delays.tolist(),pairs_per_delay=counts.long().tolist(),pairs=len(pld),
                     macrovascular=macrovascular,arterial_selection='BIC discrete windows' if macrovascular else 'disabled',
                     calibrated=calibrated,cbf_unit='mL/100g/min' if calibrated else None,
                     calibration_reason=('conditional protocol' if conditional else
                                         'provided effective efficiency and tissue M0' if calibrated else 'incomplete calibration'),
                     efficiency=float(efficiency) if calibrated else None,
                     partition_ml_g=float(partition_ml_g) if calibrated else None,
                     m0_scale=float(m0_scale) if calibrated else None,
                     flow_signal_unit='difference signal units/s',att_unit='s',
                     uncertainty='normalized profile spread and conditional rate variance; fixed input constants',
                     mask_voxels=len(ix),**{k+'_voxels':int(out[k].sum()) for k in flags})
    return out

@torch.no_grad()
def precision_weighted_mean(values,sd,roi,valid):
    """Region summary with inverse estimated-variance weights. Never impute an empty ROI."""
    _check(isinstance(values,torch.Tensor) and values.is_cuda,'CUDA values required')
    _check(all(isinstance(x,torch.Tensor) and x.shape==values.shape and x.device==values.device
               for x in (sd,roi,valid)),'Region inputs must match values')
    region=roi>0
    keep=region&valid.bool()&torch.isfinite(values)&torch.isfinite(sd)&(sd>0)
    n=int(keep.sum())
    result=dict(n_roi=int(region.sum()),n_used=n,weighted_mean=None,unweighted_mean=None,effective_n=None)
    if n:
        w=sd[keep].double().square().reciprocal()
        w/=w.sum()
        x=values[keep].double()
        result.update(weighted_mean=float(w@x),unweighted_mean=float(x.mean()),effective_n=float(1./w.square().sum()))
    return result
