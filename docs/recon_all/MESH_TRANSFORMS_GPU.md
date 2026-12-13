# GPU 表面流程的空间变换与白质阈值

## 1. 功能

[本模块](../../src/fnit/recon_all/mesh_transforms_gpu.py)输出六份 LTA、一份 MINC XFM 和一份白质分割记录。输入来自同一例受试者的 FNIT 重建。运行过程不读取参考重建、不启动原软件。

```mermaid
flowchart LR
  A[rawavg 与 orig 的图像头] --> B[原始扫描到标准网格的 RAS 变换]
  C[MNI305 与 MNI152 已有配准] --> D[还原完整图像的变换方向和空间]
  E[nu、脑掩膜和白质标签] --> F[GCA 多尺度仿射拟合]
  C --> F
  G[已校验的 GCA 图谱] --> F
  H[胼胝体切面和 norm] --> I[正中矢状面校正]
  J[白质分割边界统计] --> K[segment.dat]
```

`talairach.xfm.lta` 是 MNI305 初始配准。`talairach.lta` 另以受试者强度和 GCA 图谱拟合 12 参数仿射。图谱使用 [FNIT 既有读取器](../../src/fnit/recon_all/mri_em_register.py)解析。CUDA 选择各先验网格中概率最大的标签，同分时保留最后一个，对未知组织仅保留靠近解剖区域的样本。按图谱节点训练数修正方差，以白质强度众数校准输入。分辨率不变，依次用边长 7、3、1 个体素的均值窗口平滑输入。每级最多 12 次带阻尼的 Gauss–Newton 更新，每步只接受加权稳健损失未增加的候选。

这里拟合的是从图谱回采个体的矩阵，落盘前求逆。该方法近似原软件的 GCA 配准，与原版逐层搜索、EM 更新及停止条件不同。图像和采样用 FP32，几何和小型线性系统用 FP64。CUDA 负责图谱样本筛选、强度校准、采样、优化和体素统计。CPU 处理 GCA 文件解码、文件校验、图像读写、文本序列化和少量几何计算。

## 2. Python 调用

```python
from pathlib import Path
from fnit.recon_all.mesh_transforms_gpu import fit_gca, run_transforms

subject_directory = Path("/data/subjects/sub-06")  # 单例目录，已有 mri/ 上游输入
weights_directory = Path("/data/fnit/weights")    # 含 average/ 的已校验资源目录
device = "cuda:0"                                 # 当前进程可见的第一张 GPU

# 如果上游需要 GCA 变换，可先运行这一步，每人只拟合一次。
voxel_matrix, atlas, registration_report = fit_gca(
    subject_directory, device, weights_dir=weights_directory,
)
# voxel_matrix 将个体体素坐标映射到图谱体素，atlas 含节点和先验。
# 用完图谱后可释放。只把可序列化的报告交给后续函数。
del atlas
result = run_transforms(
    subject_directory, device, weights_dir=weights_directory,
    gca_report=registration_report,  # 读取并核对同一例已保存的变换
)
print(result["outputs"], result["seconds"])
```

直接从已有上游文件完成全部八项时，省去 `fit_gca`，不传 `gca_report`。已有输出会触发保护，避免覆盖人工修改。复用报告时，程序读取并核对当前目录的 `talairach.lta`。

| 参数 | 内容 |
|---|---|
| `root` | 必填，单例目录。图像和变换均读取其 `mri/` 子目录。 |
| `device` | 必填，CUDA 设备字符串或 `torch.device`。传入 CPU 会报错。 |
| `weights_dir` | 必填关键字，图谱的根目录。按[项目清单](../../src/fnit/recon_all/assets.py)离线核验 `average/RB_all_2020-01-02.gca`，71,651,552 字节，SHA-256 为 `2fcd276a39800f01f93a4c8828ae6d0a8cea3d8b8b9fe1599d4ee54e806be93e`。 |
| `callosum` | 仅用于 `run_transforms`，可选，同次 [segment_cc](MESH_CC_GPU.md) 返回的报告。省略时从 `aseg.auto_noCCseg.mgz`、`orig.mgz` 重算切面。 |
| `white_matter` | 仅用于 `run_transforms`，可选，同次 [run_wm](MESH_WM_GPU.md) 的报告。省略时从 `antsdn.brain.mgz` 重算边界统计。 |
| `gca_report` | 仅用于 `run_transforms`，可选，同例 `fit_gca` 返回的第三项。省略时重新拟合，要求目标文件尚未生成。 |

`fit_gca` 需要同网格的 `orig.mgz`、`nu.mgz`、`brainmask.mgz`、`aseg.auto_noCCseg.mgz`，以及 `transforms/synthmorph.mni305/aff.lta`。只保留脑掩膜强度至少 5 的位置，白质取标签 2、41。返回 4×4 NumPy 矩阵、GCA 对象和记录采样数、强度比例、损失、行列式和分步时间的报告。

`run_transforms` 还读取 `rawavg.mgz`、`norm.mgz` 和 `transforms/synthmorph.1.0mm.1.0mm/reg.targ_to_invol.lta`。单帧原始 MRI 可以是各向异性，标准图像为 256³ 的 1 mm LIA 网格。输出报告含文件路径、分步与总时间、白质统计、GCA 拟合记录和复用状态。

| 相对 `mri/` 的文件名 | 方向、坐标和含义 |
|---|---|
| `rawavg2orig.lta` | 原始平均图到标准图，type 1。单 T1 变换保持扫描仪 RAS 不变，单位矩阵配合两份不同的网格几何，体素坐标随网格变化。 |
| `transforms/synthmorph.mni305/reg.invol_to_targ.lta` | 个体到 MNI305 的 type 1 世界坐标仿射，按原版约定与该目录的 `aff.lta` 表示同一变换。 |
| `transforms/synthmorph.mni305/reg.targ_to_invol.lta` | MNI305 到个体的 type 1 逆变换，交换源和目标几何。 |
| `transforms/synthmorph.1.0mm.1.0mm/reg.invol_to_targ.lta` | 个体到完整 193×229×193 MNI152 的 type 1 世界坐标仿射。从已有反向 type 0 变换结合两端几何换算并求逆。 |
| `transforms/synthmorph.1.0mm.1.0mm/reg.invol_to_targ.xfm` | 同一正向仿射的 MINC 文本，3×4 矩阵，平移单位 mm。 |
| `transforms/cc_up.lta` | 个体到正中面校正网格，type 0。根据实际切面旋转和平移，将选中的矢状切片移至 x=128。按 `norm` 强度至少 70 的包围盒计算头部中心字段。 |
| `transforms/talairach.lta` | 个体 `nu` 到 RB_all GCA 的 type 0 体素变换，目标尺寸、方向、分辨率和中心来自图谱。 |
| `segment.dat` | 文本四行，记录白质、灰质边界样本的均值和总体标准差，以及实际白质下界和灰质上界，保留一位小数。 |

## 3. 命令行

```bash
python -m fnit.recon_all.mesh_transforms_gpu /data/subjects/sub-06 \
  --weights-dir /data/fnit/weights --device cuda:0
```

位置参数是被试目录，`--weights-dir` 必填，`--device` 默认为 `cuda:0`。独立命令从已生成的上游图像重算所需统计，运行报告以 JSON 打印。

## 4. 原软件命令

参考为 FreeSurfer 8.2.0 的独立单 T1 重建。下面列出完整命令和主要分步对应关系。分步示例在独立参考副本的 `mri/` 目录运行，默认上游和反向 MNI152 LTA 已备好。FNIT 不执行这些命令。

```bash
recon-all -i /data/sub-06_T1w.nii.gz -sd /data/reference -s sub-06 -all -openmp 4
cd /data/reference-copy/sub-06/mri
export SUBJECTS_DIR=/data/reference-copy
lta_convert --inlta identity.nofile --src rawavg.mgz --trg orig.mgz --outlta rawavg2orig.lta --subject sub-06
mni305_directory=transforms/synthmorph.mni305
mni152_directory=transforms/synthmorph.1.0mm.1.0mm
lta_convert --invert --inlta "$mni305_directory/aff.lta" --outlta "$mni305_directory/reg.targ_to_invol.lta"
lta_convert --invert --inlta "$mni152_directory/reg.targ_to_invol.lta" --outlta "$mni152_directory/reg.invol_to_targ.lta"
lta_convert --inlta "$mni152_directory/reg.invol_to_targ.lta" --outmni "$mni152_directory/reg.invol_to_targ.xfm"
mri_em_register -uns 3 -mask brainmask.mgz nu.mgz "$FREESURFER_HOME/average/RB_all_2020-01-02.gca" transforms/talairach.lta
seg2cc --s sub-06
mri_segment -wsizemm 13 -mprage antsdn.brain.mgz wm.seg.mgz
```

## 5. 两例真实 T1 对照

固定 [OpenNeuro ds000114](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 的 sub-06、sub-07 两例 FNIT V11 上游结果，独立生成八项，与同人的 FreeSurfer 8.2.0 对照。先核对两端网格和变换方向。源网格从索引 0 开始每 16 个体素取点，保留距网格中心不超过 80 个体素的点。每个点按两份变换分别映射到目标 RAS，计算两者的欧氏距离。除原始网格每例 494 点外，其余各项每例 515 点。结果反映两套变换的差异，不能解释为解剖标志点的定位精度。

| 变换 | sub-06 均值 / P95，mm | sub-07 均值 / P95，mm |
|---|---:|---:|
| rawavg → orig | 0 / 0 | 0 / 0 |
| 个体 → MNI305 | 0.000074 / 0.000155 | 0.000182 / 0.000386 |
| MNI305 → 个体 | 0.000065 / 0.000138 | 0.000157 / 0.000330 |
| 个体 → MNI152，LTA | 0.19248 / 0.31482 | 0.15671 / 0.28295 |
| 个体 → MNI152，XFM | 0.19248 / 0.31482 | 0.15671 / 0.28295 |
| 胼胝体正中面校正 | 0.000031 / 0.000051 | 0.000017 / 0.000027 |
| GCA 拟合前 | 5.364 / 10.283 | 4.421 / 7.442 |
| GCA 拟合后 | 2.052 / 4.311 | 2.432 / 4.108 |

GCA 实际使用 315,638 个先验样本。两例配准点最大差仍有 5.238、4.858 mm。胼胝体 LTA 的包围盒中心字段在两例分别相差 2、3 个体素，换成同一份官方 `norm.mgz` 后中心字段相同。sub-07 官方 MNI305 反向 LTA 末行末位为 0.9999999403953552，超出 FNIT 读取器原有容差。离线评分时确认其与齐次行的最大差小于 10⁻⁷，仅在对照读取副本中规范化末行。保留原始参考文件。

![同一幅个体图像和标签分别应用参考与 FNIT 的 GCA 仿射](../../validation/recon_all/optimizations/20261213_h200_compat/transforms.png)

上排 sub-06，下排 sub-07。将同一例 FNIT 的脑图和侧脑室、丘脑标签分别按参考仿射和新仿射映射到 GCA 图谱 z=10 mm 轴位。右列叠加同一组标签的轮廓，橙色为参考，青色为 FNIT。

| `segment.dat` 项目，FNIT / 参考 | sub-06 | sub-07 |
|---|---:|---:|
| 白质均值 ± 标准差 | 104.9 ± 5.0 / 104.9 ± 4.9 | 104.0 ± 4.0 / 104.0 ± 4.0 |
| 灰质均值 ± 标准差 | 65.3 ± 12.1 / 65.3 ± 12.0 | 69.1 ± 9.3 / 68.8 ± 9.3 |
| 白质下界 | 77.4 / 77.3 | 78.5 / 78.2 |
| 灰质上界 | 89.5 / 89.3 | 87.8 / 87.5 |

换成两份已有的官方 `antsdn.brain.mgz` 重算边界统计后，两份 `segment.dat` 均与参考逐字节一致。

| 共享 H200 单次实测，秒 | sub-06 | sub-07 |
|---|---:|---:|
| GCA 输入和哈希校验 | 0.265 | 0.254 |
| 图谱文件解码 | 1.429 | 1.406 |
| 取样、掩膜和强度校准 | 0.194 | 0.163 |
| 仿射求解 | 0.084 | 0.027 |
| GCA 阶段含写出 | 1.974 | 1.853 |
| 复用配准、胼胝体和白质报告，生成其余各项 | 0.331 | 0.285 |
| 上述两阶段合计 | 2.306 | 2.138 |
| 独立模式重算胼胝体和白质分割并输出全部八项 | 3.924 | 3.617 |

两阶段模式新增的 PyTorch 峰值分配约 1.01 GiB。两种调用方式在每例的八个文件上逐字节一致。每步按 CUDA 同步后的墙钟计时，包含读写、计算和传输，不计入先前的上游重建和离线核对。参考原始 T1 端到端耗时分别为 [5735.36、6138.30 秒](../../validation/recon_all/optimizations/20261016_accelerator-a-1_cbaffa_two_case/README.md)，没有同时同机的对应分步耗时。两例用于开发和复测，尚无独立验证集。

## 6. 更新记录

2026-12-13，新增七个变换与白质分割记录。V11 已生成的初始配准保留原路径。前移 GCA 拟合可复用解析后的图谱，后续函数核对文件和报告后跳过重复配准。[接口和几何测试](../../tests/recon_all/test_mesh_transforms_gpu.py)在 H200 环境通过 9 项。

## 7. 参考文献与实现

[FreeSurfer 8.2 recon-all](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all) · [MNI 变换组合](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mri_synthmorph/fs-synthmorph-reg) · [mri_em_register](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mri_em_register) · [mri_cc](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mri_cc/mri_cc.cpp) · [mri_segment](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mri_segment/mri_segment.cpp) · [Fischl，2012，FreeSurfer](https://doi.org/10.1016/j.neuroimage.2012.01.021) · [Hoffmann 等，2022，SynthMorph](https://doi.org/10.1109/TMI.2021.3116879)。
