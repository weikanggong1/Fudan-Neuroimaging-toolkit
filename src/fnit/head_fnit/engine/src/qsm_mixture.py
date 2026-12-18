"""Ventricular reference for susceptibility maps, in native scanner units."""
import math
import torch


@torch.no_grad()
def centre(samples, *, max_iter=301, tolerance=1e-8):
    """Fit a Gaussian centre with separate positive and negative inverse-gamma tails.

    Pass a vector of finite nonzero CSF measurements on the T1 grid.
    The refit diagnostic also accepts zero after subtraction.
    """
    if samples.ndim!=1 or samples.numel()<100 or not samples.isfinite().all():
        raise ValueError("Need at least 100 finite ventricular samples")
    v=samples.double()
    sd,avg=torch.std_mean(v,correction=0)
    if sd<=0 or tolerance<=0 or max_iter<2:
        raise ValueError("Check CSF dispersion or convergence parameters")
    x=(v-avg)/sd
    loc=x.new_tensor([0.,5.,-5.])
    var=x.new_tensor([1.,2.,2.])
    mix=x.new_full((3,),1./3.)
    r=x.abs().clamp_min(1e-14)
    side=torch.stack((x>=1e-14,x<=-1e-14))
    points=x.unsqueeze(0)
    ll_previous=None
    converged=False
    for k in range(max_iter):
        central=-.5*((x-loc[0]).square()/var[0]+(var[0]*(2*math.pi)).log())
        tail_mu=loc[1:].abs().view(-1,1)
        tail_var=var[1:].view(-1,1)
        # Moment inversion, including the variance increments used for shape >160.
        tail_var=tail_var+((tail_mu.square()/158.-tail_var)*1000).ceil().clamp_min(0)*.001
        shape=2.+tail_mu.square()/tail_var
        scale=tail_mu*(shape-1.)
        tails=shape*scale.log()-torch.lgamma(shape)-(shape+1.)*r.log()-scale/r
        log_pdf=torch.cat((central[None],tails.masked_fill(~side,-torch.inf)))
        resp=(log_pdf+mix.log()[:,None]).softmax(dim=0)
        mass=resp.sum(1)
        mix=mass/mass.sum()
        loc=(resp*points).sum(1)/mass
        var=(resp*(points-loc[:,None]).square()).sum(1)/mass
        joint=log_pdf+mix.log()[:,None]
        ll=(resp*torch.where(joint.isfinite(),joint,0.)).sum()
        if ll_previous is not None:
            change=((ll-ll_previous)/ll_previous).abs()
            if change<tolerance:
                converged=True
                break
        ll_previous=ll
    if not (loc.isfinite().all() and (var>0).all() and (mix>0).all() and
            (loc[1]>0) and (loc[2]<0) and torch.isfinite(change)):
        raise ValueError("Degenerate CSF distribution")
    value=loc[0]*sd+avg
    if not v.min()<=value<=v.max():
        raise ValueError("Invalid ventricular reference")
    return value,dict(method="Gaussian and two signed inverse-gamma tails, method of moments",
                      mean=float(avg),std=float(sd),median=float(v.quantile(.5)),weights=mix.tolist(),
                      gaussian_sd=float(sd*var[0].sqrt()),iterations=k+1,converged=converged,
                      convergence=float(change),reference=float(value))

