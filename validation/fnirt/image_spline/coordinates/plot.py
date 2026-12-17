"""Plot paired T1 measurements without image or subject identifiers."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    import sys
    root=Path(sys.argv[1])
    data=json.loads((root/"cases.json").read_text())
    fig,axes=plt.subplots(1,4,figsize=(12,4.2),layout="constrained")
    settings=[
        ("dense_mean_mm","Same field\nmean distance (mm)","log"),
        ("external_mean_mm","Against FSL\nmean distance (mm)","linear"),
        ("image_mae","Resampled T1\nmean absolute error","linear"),
        ("ms","Coordinate conversion\nwall time (ms)","log"),
    ]
    for ax,(key,title,scale) in zip(axes,settings):
        values=np.array([[row[step][key] for step in ("before","after")] for row in data])
        ax.set_yscale(scale)
        ax.plot([0,1],values.T,color="#90a4ba",lw=1,marker="o",ms=4,alpha=.68)
        ax.plot([0,1],values.mean(0),color="#0d6a6a",lw=2.5,marker="o",ms=6)
        ax.set_xticks((0,1),("Before","After"))
        ax.set_xlim(-.25,1.25)
        if scale=="linear":
            ax.set_ylim(bottom=0)
        ax.set_title(title,fontweight="medium",fontsize=11)
        ax.grid(axis="y",linewidth=.6,alpha=.35)
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.suptitle("World-RAS conversion  /  10 paired scans, fixed coefficients   ·   teal marks the mean",
                 fontsize=14,fontweight="medium")
    fig.savefig(root/"paired.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":main()
