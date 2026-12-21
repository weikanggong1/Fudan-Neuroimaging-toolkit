"""Standalone review gallery. Only read the current FNIT visit."""
import csv
import html
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nb
import numpy as np
from PIL import Image

DARK = "#091523"
GOLD = "#ffb04b"
BLUE = "#70dfdc"


def _grid(nrows, ncols, title, subtitle):
    fig, panels = plt.subplots(nrows, ncols, figsize=(3.35*ncols, 3.38*nrows+1.4),
                               squeeze=False, facecolor=DARK)
    fig.subplots_adjust(left=.025, right=.975, top=1-1.33/fig.get_figheight(),
                        bottom=.033, wspace=.055, hspace=.20)
    fig.text(.03, 1-.40/fig.get_figheight(), title, color="white", fontsize=18, weight="bold")
    fig.text(.03, 1-.73/fig.get_figheight(), subtitle, color=BLUE, fontsize=10)
    for panel in panels.flat:
        panel.set_axis_off()
    return fig, panels


def _finish(fig, path):
    fig.savefig(path, dpi=142, facecolor=DARK, metadata={"Software": "FNIT"})
    plt.close(fig)


def _display(panel, layer, label, cmap="gray", limits=None, aspect=1):
    use = layer[np.isfinite(layer) & (layer != 0)]
    if limits is None:
        limits = np.percentile(use, (1, 99.6)) if use.size else (0, 1)
    panel.imshow(layer.T, origin="lower", cmap=cmap, interpolation="nearest",
                 vmin=limits[0], vmax=max(limits[1], limits[0]+1e-10), aspect=aspect)
    panel.set_title(label, loc="left", fontsize=10.5, color="white", pad=5)


def _line(panel, layer, color, width=.65):
    if layer.any() and not layer.all():
        panel.contour(layer.T.astype(float), levels=[.5], linewidths=width, colors=[color])


def _read(path):
    return np.asarray(nb.load(path).dataobj)


def _overview(root, output):
    source = root / "mni/voxel_files.tsv"
    if not source.exists():
        return
    with source.open() as stream:
        files = {(r["group"], r["label"]): root/r["file"] for r in csv.DictReader(stream, delimiter="\t")}
    if ("anat", "desc-brain_mask") not in files:
        return
    brain = _read(files["anat", "desc-brain_mask"]) > 0
    items = [
        ("anat","T1w","T1w"), ("anat","T2w","T2w"), ("anat","FLAIR","FLAIR  +  WMH"),
        ("anat","label-GM_probseg","GM fraction"),
        ("dwi","desc-eddy_b0","Corrected b0"), ("dwi","model-dti_FAmap","DTI  /  FA"),
        ("dwi","model-dti_MDmap","DTI  /  MD"), ("dwi","model-NODDI_ICVFmap","NODDI  /  ICVF"),
        ("gre","desc-scanner_SWI","SWI"), ("gre","R2starmap","R2*"),
        ("qsm","desc-CSFreferenced_QSM","QSM  /  CSF (ppb)"), ("perf","M0","ASL  /  M0"),
        ("func","task-rest_desc-mean_map","Rest  /  mean"),
        ("func","task-rest_desc-tSNR_map","Rest  /  tSNR"),
        ("func","task-rest_desc-std_map","Rest  /  SD"), ("mra","angio","TOF  /  MIP"),
    ]
    items = [v for v in items if v[:2] in files]
    if not items:
        return
    fig, axes = _grid((len(items)+3)//4, 4, "Multimodal review    /    MNI152",
                      "Axial z = 10 mm   ·   Image left = subject right   ·   Cyan = T1 brain   ·   Amber = WMH   ·   Separate contrast per panel")
    for ax, (group, label, title) in zip(axes.flat, items):
        mm = 2 if group in ("func","dwi") else 1
        sl = 82 // mm
        values = _read(files[group, label])
        if values.shape != brain[::mm,::mm,::mm].shape:
            raise ValueError(f"Unexpected MNI grid for {label}")
        region = brain[::mm,::mm,::mm][:,:,sl]
        if group == "mra":
            region = brain.any(axis=2)
            view = np.where(brain, values, 0).max(axis=2)
        else:
            view = np.where(region,values[:,:,sl],0)
        cut = np.s_[12//mm:171//mm, 12//mm:210//mm]
        _display(ax, view[cut], title, "magma" if group == "func" and "mean" not in label else "gray")
        _line(ax, region[cut], BLUE, .55)
        if label == "FLAIR" and ("wmh","desc-WMHmask_mask") in files:
            _line(ax, _read(files["wmh","desc-WMHmask_mask"])[:,:,sl][cut] > 0, GOLD, 1)
    _finish(fig, output / "01_multimodal.png")


def _tof(root, output, anat):
    folder = root / "mra"
    if not (folder / "qc.json").exists():
        return
    info = json.loads((folder / "qc.json").read_text())["measurements"]
    standard = root / "mni/mra"
    def canonical(path):
        img = nb.as_closest_canonical(nb.load(path))
        return np.asarray(img.dataobj), img.header.get_zooms()[:3]
    score, spacing = canonical(folder/"desc-vesselness_map.nii.gz")
    vessels, _ = canonical(folder/"desc-vessels_mask.nii.gz")
    mask = vessels > 0
    t1, _ = canonical(anat/"T1.nii.gz")
    region = canonical(anat/"T1_mask.nii.gz")[0] > 0
    coverage = canonical(folder/"space-T1w_desc-coverage_mask.nii.gz")[0] > 0
    aligned = canonical(folder/"space-T1w_angio.nii.gz")[0]
    segment = canonical(folder/"space-T1w_desc-vessels_mask.nii.gz")[0] > 0
    title = "3D TOF angiography    /    Coverage and vessel candidates"
    subtitle = (f"T1 brain covered {100*info['brain_coverage']:.1f}%   ·   Cyan = coverage   ·   "
                "Amber = candidates   ·   Image left = subject left")
    fig, axes = _grid(3, 3, title, subtitle)
    for k, (name, axis) in enumerate((("Axial",2),("Coronal",1))):
        ratio = float(spacing[1 if axis == 2 else 2]/spacing[0])
        mip = score.max(axis=axis)
        binary = mask.any(axis=axis)
        _display(axes[0,k], mip, name+"  /  native response", "magma", (0,.85), ratio)
        _display(axes[1,k], binary, name+"  /  native mask", "gray", (0,1), ratio)
    observed = np.where(region & coverage,aligned,0)
    _display(axes[0,2], observed.max(2), "TOF  /  T1 space MIP")
    mni = canonical(next(standard.glob("*_desc-vessels_mask.nii.gz")))[0]
    _display(axes[1,2], mni.max(2), "Vessels  /  MNI 1 mm", "gray", (0,1))
    counts = segment.sum((0,1))
    z = int(counts.argmax()) if counts.any() else int(observed.max((0,1)).argmax())
    y = int((region & coverage).sum((0,2)).argmax())
    _display(axes[2,0], np.where(region[:,:,z],t1[:,:,z],0), "T1w  /  axial")
    _line(axes[2,0], segment[:,:,z], GOLD, .9)
    _display(axes[2,1], observed[:,:,z], "TOF  /  same plane")
    _line(axes[2,1], segment[:,:,z], GOLD, .9)
    _display(axes[2,2], np.where(region[:,y,:],t1[:,y,:],0), "T1w  /  coronal coverage")
    _line(axes[2,2], coverage[:,y,:] & region[:,y,:], BLUE, 1.)
    _line(axes[2,2], segment[:,y,:], GOLD, .8)
    _finish(fig, output / "02_tof.png")


def gallery(root, anat=None):
    from mni import digest
    root = Path(root)
    output = root / "qc"
    output.mkdir(exist_ok=True)
    _overview(root, output)
    _tof(root, output, Path(anat) if anat else root/"anat")
    for src, dest in (("comparison/wmh_native.png","03_wmh.png"),
                      ("comparison/qsm_csf.png","04_qsm.png"),
                      ("gre/reconstruction.png","04b_qsm_reconstruction.png"),
                      ("comparison/asl_maps_MNI1.png","05_asl.png"),
                      ("perf/registration_qc.png","06_asl_registration.png"),
                      ("func/alignment.png","07_bold.png"),
                      ("comparison/msmall/cortical_qc.png","08_surface.png"),
                      ("comparison/mra/comparison.png","09_tof_validation.png"),
                      ("mni/mra/mni_mra_qc.png","10_tof_mni.png"),
                      ("mra/mip.png","11_tof_projections.png"),
                      ("mra/mra_qc.png","12_tof_registration.png"),
                      ("comparison/mra/connectivity.png","13_tof_connectivity.png")):
        if (root/src).is_file():
            shutil.copyfile(root/src, output/dest)
    rows, sections = [], []
    selection = root/"validation/mra_selection.json"
    if not selection.exists():
        selection = root/"selection.json"
    status = json.loads(selection.read_text()) if selection.exists() else {}
    message = ("TOF 已处理。候选掩膜需要结合覆盖范围检查。"
               if (output/"02_tof.png").exists() else "TOF 跳过。"+status.get("reason","无可用结果"))
    if (root/"mra/metrics.json").exists():
        stats = json.loads((root/"mra/metrics.json").read_text())
        message += (f"已覆盖 T1 脑区的 {100*stats['brain_coverage']:.1f}%。"
                    f"最大连通域占候选体素的 {100*stats['largest_component_fraction']:.1f}%。"
                    "掩膜边界和部分覆盖可能使同一血管分为多段。")
    for path in sorted(output.glob("*.png")):
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        rows.append(dict(file=path.name, width=width, height=height, sha256=digest(path)))
        title = html.escape(path.stem[3:].replace("_"," ").upper())
        sections.append(f'<section><h2>{title}</h2><a href="{path.name}"><img alt="{title}" src="{path.name}"></a></section>')
    (output/"manifest.json").write_text(json.dumps(dict(files=rows),indent=2)+"\n")
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>FNIT 访视质控</title>'
            '<style>body{font:17px system-ui;background:#091523;color:white;margin:4% auto;width:92%;max-width:1240px}'
            'img{max-width:100%}h2{font-size:16px;color:#70dfdc;margin-top:2.4rem}</style>'
            '<h1>FNIT 访视质控</h1><p>'+html.escape(message)+'</p><p>点击图像查看原尺寸。各图按标注的空间和方向独立显示。</p>')
    (output/"index.html").write_text(page+"".join(sections)+"</html>\n",encoding="utf-8")
    return rows

