# MNI152 辅助分割与表面准备图

## 1. 功能

`mesh_aux_gpu` 在 FNIT 的表面重建流程中生成被试到 MNI152 的仿射、双侧大脑中动脉附近的硬膜标签、静脉窦标签，以及供白质面和软脑膜面定位使用的强度图。

```mermaid
flowchart LR
  A[orig] --> B[非零包围盒与 SynthMorph 仿射]
  B --> C[重采样三个先验]
  D[nu] --> E[裁切与 U-Net 分割]
  C --> E
  E --> F[双侧 MCA 与硬膜]
  E --> G[静脉窦]
  H[synthseg.rca] --> I[排除皮层重叠并按区统计]
  G --> I
  F --> J[脑掩膜与两次反向掩膜]
  I --> J
  K[brain 和 brainmask] --> J
  J --> L[内嗅区与杏仁核皮层交界编辑]
  M[entowm 和 aseg.presurf] --> L
  L --> N[brain.finalsurfs 及编辑前检查点]
```

复用 [FNIT 先验重采样](../../src/fnit/recon_all/aux_seg.py)、[LimbicUNet 与六邻域清理](../../src/fnit/recon_all/sclimbic.py)、[掩膜](../../src/fnit/recon_all/mri_mask_gpu.py)和[杏仁核皮层交界计算](../../src/fnit/recon_all/wm_edits_gpu.py)。GPU 执行非零定位、裁切、翻转、模型推理、标签回填和分区归约。静脉窦统计只处理裁切区域内保留下来的前景。五次掩膜和编辑在显存内顺序完成，最终强度图只压缩一次。

精度沿用 [MNI 辅助链](MNI_AUX_CHAIN.md)的局部 FP32 策略，仿射期间关闭矩阵乘 TF32，四次网络前向关闭卷积 TF32，退出后恢复。CPU 仍处理文件读写和压缩、权重解析、少量坐标和 4×4 几何矩阵，通用 SynthMorph 加载时会校验输入有限值。该模块不调用原软件，不包含非线性变形。

## 2. Python 调用和文件约定

```python
from pathlib import Path
from fnit.recon_all.mesh_aux_gpu import run_mni_aux_chain, run_finalsurfs

subject_directory = Path("/data/subjects/sub-06")  # 已有上游 MRI 的单例目录
resources_directory = Path("/data/fnit/weights")  # 已校验的权重与模板根目录
auxiliary = run_mni_aux_chain(
    subject_dir=subject_directory,
    weights_dir=resources_directory,  # 三份 H5 权重
    assets_dir=resources_directory,   # 含 average/ 的模板目录
    device="cuda:0",                  # 可见设备中的第 0 张 GPU
    threads=4,                        # 本次调用的 PyTorch CPU 线程上限
)
surface_image = run_finalsurfs(
    subject_dir=subject_directory,    # 从 mri/ 读取六张已对齐的图像
    device="cuda:0",
)
print(auxiliary["runtime"], surface_image)
```

两个函数的 `device` 均默认 `cuda:0`，要求 CUDA，`threads` 默认 4。输入为同一被试 1 mm、三维、同网格的 MGH/MGZ 图像。资源采用 [FNIT 已有清单和 SHA-256 检查](../../src/fnit/recon_all/mesh_extended_gpu.py)。模型、完整和裁切版 MNI152 模板、三个先验的准确文件名见 [资源检查函数](../../src/fnit/recon_all/mni_aux_chain.py)。

| 调用 | 输入与输出 |
|---|---|
| `run_mni_aux_chain` 输入 | `mri/orig.mgz` 提供配准图像，`nu.mgz` 提供推理强度，`synthseg.rca.mgz` 中 3 与 42 用于排除皮层。可选 `mri/transforms/talairach.xfm.lta` 用于统计表中的 eTIV。 |
| 仿射输出 | `mri/transforms/synthmorph.1.0mm.1.0mm/` 下的 `invol.crop.nii.gz` 保留扫描仪坐标，`aff.lta` 记录个体到模板的世界坐标变换，`reg.targ_to_invol.lta` 记录完整模板到个体的体素变换。 |
| 辅助标签与统计 | `mri/mca-dura.mgz` 的左右标签为 6101、6102。`mri/vsinus.mgz` 含 6111、6112、6115、6116、6117。背景为 0。`stats/vsinus.stats` 按出现的标签给出体素数、体积 mm³、强度均值、样本标准差、最小值、最大值和极差。返回字典含三个路径 `lta`、`mca_dura`、`vsinus` 及记录实际前向设备和精度的 `runtime`。 |
| `run_finalsurfs` 输入 | `mri/brain.mgz` 提供原强度，`brainmask.mgz` 阈值为 5。在上述两张辅助标签的前景处将强度设为 1，随后按 `entowm.mgz` 的 3201、4201 和 `aseg.presurf.mgz` 推出的交界区置 255。 |
| 表面准备图 | 返回 `mri/brain.finalsurfs.mgz` 路径，保留原强度图的数据类型和元数据。另写 `brain.finalsurfs.manedit.mgz`，保存人工编辑前同一结果。再次调用会覆盖两个文件。 |

## 3. 命令行

```bash
python -m fnit.recon_all.mesh_aux_gpu /data/subjects/sub-06 \
  --weights /data/fnit/weights --assets /data/fnit/weights \
  --device cuda:0 --threads 4
```

位置参数对应 `subject_dir`，必填的 `--weights` 和 `--assets` 对应上表的两个资源目录，其余参数与 Python 相同。命令依次运行两个函数。

## 4. 原软件对照

独立参考使用 FreeSurfer 8.2.0 的 `recon-all -i /data/sub-06_T1w.nii.gz -sd /data/reference -s sub-06 -all -openmp 4`。在参考副本的 `mri/` 目录内，主要分步调用如下。完整仿射变换的连接与输入路径见 [MNI152 对照命令](MNI_AUX_CHAIN.md)。

```bash
mri_mask -bb 3 orig.mgz orig.mgz invol.crop.nii.gz
mri_synthmorph -m affine -t aff.lta invol.crop.nii.gz mni152.1.0mm.cropped.nii.gz -j 4
mri_mcadura_seg --i nu.mgz --o mca-dura.mgz --threads 4 --synthmorphdir transforms/synthmorph.1.0mm.1.0mm
mri_vsinus_seg --s sub-06 --rca-synthseg --threads 4 --synthmorphdir transforms/synthmorph.1.0mm.1.0mm
mri_mask -T 5 brain.mgz brainmask.mgz brain.finalsurfs.mgz
mri_mask -oval 1 -invert brain.finalsurfs.mgz mca-dura.mgz brain.finalsurfs.mgz
mri_mask -oval 1 -invert brain.finalsurfs.mgz vsinus.mgz brain.finalsurfs.mgz
mri_edit_wm_with_aseg -sa-fix-ento-wm entowm.mgz 2 255 255 brain.finalsurfs.mgz brain.finalsurfs.mgz
mri_edit_wm_with_aseg -sa-fix-acj aseg.presurf.mgz 255 255 brain.finalsurfs.mgz brain.finalsurfs.mgz
cp brain.finalsurfs.mgz brain.finalsurfs.manedit.mgz
```

## 5. 两例真实数据对照

采用 [OpenNeuro ds000114](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 的 sub-06 和 sub-07。固定 FreeSurfer 上游输入，从 `orig`、`nu`、`synthseg.rca` 重新生成仿射和两组标签，再结合其他固定输入生成表面准备图。核对每张图的形状与仿射后按体素计分，Dice 对非背景标签等权平均。

| 被试 | MCA 两区 Dice | 静脉窦五区 Dice | 静脉窦差异体素 | 表面准备图差异体素 | 表面准备图强度 MAE |
|---|---:|---:|---:|---:|---:|
| sub-06 | 1.00000 | 0.93689 | 649 | 614 | 0.001522 |
| sub-07 | 1.00000 | 1.00000 | 0 | 0 | 0 |

每张图共 16,777,216 个体素。sub-06 的右横窦 Dice 最低，为 0.90872，五区体积绝对差平均 23.6 mm³。旧版 FNIT 在同一输入上的静脉窦图与新版逐体素一致。将两张辅助标签也换为该例的参考图后，单独运行表面准备阶段，两例的强度图和检查点均有 0 个差异体素，分别用时 1.829 和 1.397 秒。sub-07 五区体积相同，表中样本标准差最大差为 0.0001。归档参考缺少可选的 Talairach LTA，未比较 eTIV。

![两例官方上游固定输入的辅助标签与编辑位置](figures/mesh_aux_gpu.png)

每列选取两种方法前景并集最大的轴位切片。左、中列为两组标签的前景，右列为强度相对 `brain.mgz` 改变的位置。青色表示共同前景，橙色表示仅 FreeSurfer，粉色表示仅 FNIT。z 是按 RAS 排列后的体素索引。

| 上游与实现 | 仿射及辅助分割，秒 | 表面准备，秒 | 合计，秒 | PyTorch 峰值 GiB |
|---|---:|---:|---:|---:|
| sub-06 FNIT V7，旧版 | 4.269 | 3.818 | 8.087 | 4.34 |
| sub-06 FNIT V7，新版 | 3.658 | 1.556 | 5.214 | 4.37 |
| sub-07 FNIT V7，旧版 | 3.211 | 3.360 | 6.571 | 4.32 |
| sub-07 FNIT V7，新版 | 2.487 | 1.197 | 3.684 | 4.35 |
| sub-06 固定官方上游，新版 | 2.679 | 1.458 | 4.137 | 4.37 |
| sub-07 固定官方上游，新版 | 2.433 | 1.358 | 3.791 | 4.35 |

使用共享 H200，按调用前后 CUDA 同步的墙钟计时，每种配置各一次，包含读写和传输，不含解释器启动、上游计算、离线评分。两例 V7 输入上，新旧版裁切图、两张辅助标签、表面准备图及检查点的体素完全一致，两份 LTA 和静脉窦统计表逐字节一致。原软件整例历史时间分别为 [5735.36、6138.30 秒](../../validation/recon_all/optimizations/20261016_accelerator-a-1_cbaffa_two_case/README.md)，无同机同例的原软件分步计时。这项固定输入实验仅覆盖表内两个阶段。

## 6. 更新记录

2026-12-13，新增表面流程用 CUDA 入口，复用模型与编辑内核，替换逐区全卷扫描，省去四次中间图写回。旧版通用函数保留独立的 CPU 兼容入口。既有验证见 [MNI 辅助链](MNI_AUX_CHAIN.md)和[表面准备流程](FINAL_SURFS_CHAIN.md)。

## 7. 代码和参考文献

[本模块](../../src/fnit/recon_all/mesh_aux_gpu.py) · [FreeSurfer recon-all 源码](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all) · [Fischl，2012，FreeSurfer](https://doi.org/10.1016/j.neuroimage.2012.01.021) · [Hoffmann 等，2022，SynthMorph](https://doi.org/10.1109/TMI.2021.3116879)。
