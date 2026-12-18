"""Check sensitivity of native TOF connectivity to the two masks. Validation only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nb
import numpy as np
from scipy import ndimage as ndi


def check_connectivity(orig, fnit, out):
    reference = nb.as_closest_canonical(nb.load(orig/"mra/desc-vessels_mask.nii.gz"))

    def array(root, key):
        image = nb.as_closest_canonical(nb.load(root/"mra"/(key+".nii.gz")))
        if image.shape != reference.shape or not np.allclose(image.affine,reference.affine,atol=.0001):
            raise ValueError("Native TOF grids differ")
        return np.asarray(image.dataobj)

    kernel = np.ones((3,3,3),np.uint8)
    def describe(seg):
        lab,n = ndi.label(seg,kernel)
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        rank = np.argsort(-counts)
        sizes = counts[rank[:6]]
        if not n:
            raise ValueError("Empty TOF mask")
        return dict(components=int(n),top=sizes[sizes>0].tolist(),
                    largest_fraction=float(sizes[0]/counts.sum())),lab,rank

    a = np.asarray(reference.dataobj)>0
    b = array(fnit,"desc-vessels_mask")>0
    u = array(orig,"desc-brain_mask")>0
    v = array(fnit,"desc-brain_mask")>0
    common = u&v
    scores = [array(root,"desc-vesselness_map")[common] for root in (orig,fnit)]
    ref,labels,rank = describe(a)
    prior = labels==rank[0]
    del labels
    here,labels,rank = describe(b)
    related = np.bincount(labels[prior])
    data = dict(reference=ref,fnit=here,
                reference_largest_in_fnit=dict(outside=int(related[0]),
                                                top=sorted(related[1:].tolist(),reverse=True)[:6]),
                xor=int((a^b).sum()),in_both_masks=int(((a^b)&common).sum()),
                orig_only_outside_fnit=int((a&~v).sum()),fnit_only_outside_orig=int((b&~u).sum()),
                threshold_xor_on_common_support=int(((scores[0]>=.1)!=(scores[1]>=.1)).sum()))
    del scores
    # An ablation only. Never write the restricted masks as visit derivatives.
    data["orig_restricted_to_fnit"] = describe(a&v)[0]
    data["fnit_plus_orig_outside_support"] = describe(b|(a&~v))[0]
    out.mkdir(exist_ok=True,parents=True)
    (out/"connectivity.json").write_text(json.dumps(data,indent=2)+"\n")
    bg = "#091523"
    fig,axes = plt.subplots(1,3,figsize=(13,6.6),facecolor=bg)
    fig.subplots_adjust(left=.02,right=.98,bottom=.11,top=.84,wspace=.045)
    for ax in axes:
        ax.set_axis_off()
    axes[0].imshow(prior.any(2).T,origin="lower",cmap="gray",interpolation="nearest")
    axes[0].set_title(f"orig    /    largest {100*ref['largest_fraction']:.1f}%",color="white")
    rgb = np.zeros((*b.shape[:2],3),np.float32)
    rgb[(labels==rank[0]).any(2)] = [.24,.85,.83]
    if here["components"]>1:
        rgb[(labels==rank[1]).any(2)] = [1.,.64,.29]
    axes[1].imshow(rgb.transpose(1,0,2),origin="lower",interpolation="nearest")
    axes[1].set_title(f"FNIT    /    largest {100*here['largest_fraction']:.1f}%",color="white")
    rgb[:] = 0
    rgb[(a|b).any(2)] = [.32,.36,.40]
    rgb[(a&~v).any(2)] = [1.,.64,.29]
    rgb[(b&~u).any(2)] = [.24,.85,.83]
    axes[2].imshow(rgb.transpose(1,0,2),origin="lower",interpolation="nearest")
    axes[2].set_title("Candidates outside other support",color="white")
    fig.text(.025,.926,"Vessel connectivity    /    Native 3D components",size=18,color="white",weight="bold")
    fig.text(.025,.069,"Axial projection, subject left on left.   Center shows FNIT first (cyan) and second (orange) components.",
             color="white",size=11)
    fig.text(.025,.036,"On the right, orange = orig outside FNIT support, cyan = FNIT outside orig support. Overlapping projections may obscure voxels.",
             color="#9bdad8",size=10)
    fig.savefig(out/"connectivity.png",dpi=154,metadata={"Software":"FNIT"})
    plt.close(fig)
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("orig","fnit","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    if any(args.out.resolve().is_relative_to(d.resolve()) for d in (args.orig,args.fnit)):
        parser.error("Choose a separate validation directory")
    print(check_connectivity(**vars(args)))

