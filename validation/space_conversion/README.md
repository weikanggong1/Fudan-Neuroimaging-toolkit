# 空间转换真实数据验证

## 2026-11-28 原软件对照

[功能文档](../../docs/space_conversion/README.md)列出六个方向及代表性耗时。[19 项主测](space_conversion_20261128.public.json)和[三个补充标签方向](space_conversion_labels_20261128.public.json)记录输入哈希、计算设备、原函数、分步骤耗时和每个输出的差异数。[表面密度矩阵](surface_pairs_final_20261128.public.json)还检查双半球标签名称和颜色。所有结果均来自公开模板、顶点面积或皮层图谱。源影像和 MATLAB 中间文件保存在本机的输出目录。

### 准备原版输入

- `FNIT_SPACE_ASSETS` 指向 `fnit-setup-space-assets --output-dir` 安装的目录；其下含 `rf_ants/` 和 `hcp_2017/`。实测的 4 个 CBIG 和 34 个 HCP 文件均通过固定大小和 SHA-256 检查。
- `MNI_T1`、`MNI_BRAIN` 分别指向 FSL 的 `MNI152_T1_2mm.nii.gz`、`MNI152_T1_2mm_brain.nii.gz`。`HARVARD_OXFORD` 指向整数图谱 `HarvardOxford-cort-maxprob-thr25-2mm.nii.gz`。[FSL 标准模板](https://git.fmrib.ox.ac.uk/fsl/data_standard) · [FSL 图谱说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/other/datasets.html)
- `CBIG_CODE_DIR` 指向包含 `stable_projects/` 和 `utilities/` 的 CBIG 仓库。`FREESURFER_HOME` 指向参考安装，须含 MATLAB 函数及 fsaverage 标准表面。原版反向还需要 CBIG 的 `.prop.mat`（SHA-256 `a1df5fffedbc74a651ba3e2f6d3290d329918c8033918013118c0ccef4ba6992`）。Python 环境使用 FNIT 安装依赖；原软件对照另需 MATLAB 及 `wb_command` 在 PATH 上。[固定 CBIG 版本](https://github.com/ThomasYeoLab/CBIG/tree/v0.18.1-Update_stable_project_unit_test/stable_projects/registration/Wu2017_RegistrationFusion)
- 全部表面组合另需 FreeSurfer 各标准表面的双侧 `aparc.annot` 与 Schaefer 100 区、7 网络、fsLR32k 的 CIFTI 标签图。以下 `SCHAEFER_DLABEL` 指向后者。[Schaefer 公开文件](https://github.com/ThomasYeoLab/CBIG/tree/v0.18.1-Update_stable_project_unit_test/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/HCP/fslr32k/cifti)

### 重跑与判定

从仓库根目录以 Bash 运行。先生成原版参考，随后在同一目录运行 FNIT。每条候选命令比较所有输出值、数据类型和体积仿射，任一项不同即返回非零状态。输出目录填写本地可写路径。

```bash
validation_directory=validation/space_conversion
output_directory="$PWD/space-comparison"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
arguments=(--assets "$FNIT_SPACE_ASSETS" --t1 "$MNI_T1" --brain "$MNI_BRAIN"
           --labels "$HARVARD_OXFORD" --cbig "$CBIG_CODE_DIR"
           --freesurfer "$FREESURFER_HOME" --output "$output_directory")
python "$validation_directory/compare_spaces.py" --mode reference "${arguments[@]}"
python "$validation_directory/compare_spaces.py" --mode candidate --device cpu --require-exact "${arguments[@]}"
python "$validation_directory/compare_spaces.py" --mode candidate --device cuda:0 --require-exact "${arguments[@]}"

# 在单独目录检查附加的三个标签方向。fsLR 输入取自上面真正的原版输出。
official_fslr="$output_directory/mni_labels_fslr32k/reference"
label_arguments=("${arguments[@]}" --label-directions --output "$output_directory-labels"
                 --fslr-labels "$official_fslr/L.label.gii" "$official_fslr/R.label.gii")
python "$validation_directory/compare_spaces.py" --mode reference "${label_arguments[@]}"
python "$validation_directory/compare_spaces.py" --mode candidate --device cpu --require-exact "${label_arguments[@]}"
python "$validation_directory/compare_spaces.py" --mode candidate --device cuda:0 --require-exact "${label_arguments[@]}"

# 连续图和分区标签分别核对 24 种表面密度方向。左右半球均使用同一 Workbench 版本。
OMP_NUM_THREADS=1 python "$validation_directory/benchmark_surface_pairs.py" \
    --assets "$FNIT_SPACE_ASSETS" --freesurfer-subjects "$FREESURFER_HOME/subjects" \
    --schaefer-dlabel "$SCHAEFER_DLABEL" --scratch "$output_directory" \
    --json "$output_directory/surface_pairs.json" --numbered-fsaverage
```

fsaverage5/6 回体积的几何表可独立重建。在上游 CBIG 与 FreeSurfer 的 MATLAB 环境中运行 `export_mesh_indices(output_directory)`，再执行 `python validation/space_conversion/build_mesh_neighbors.py "$FNIT_SPACE_ASSETS" "$output_directory" rebuilt.npz`。脚本逐顶点核对四个原始球面最近邻结果，并要求左右半球的压缩选择表一致。[几何选择实现](../../src/fnit/_space_conversion_mesh.py) · [许可](../../THIRD_PARTY_NOTICES.md)

## 历史记录（2026-10-04）

同一 CPU 预算的完整进程配对、20 个功能变体、当前表面 CLI 优化和公开模板脑图见[功能说明](../../docs/space_conversion/README.md)，源码与输入 SHA-256、完整计时序列及逐图精度见[机器可读报告](cpu_benchmark_20261004.public.json)。默认/2 mm 反向、标签与纯表面输出逐值一致；0.5 mm 自定义网格有明确的半体素取整差异，报告单独记录。

当时的组合源 v28 的 `space_conversion.py` 与 `_space_conversion_cpu.py` 和已测 v17 的逐文件 SHA-256 相同，见[当前源码清单](../multimodal_cpu_20261004/source_v28_20261004.public.json)。沿用这份相同源码的 H100 完整读写 API 检查：两方向各做两组 AB/BA，进程内一次完整 warmup 后测量三次。对照优化前 FNIT，完整输出数组逐位一致；正向双半球 GIFTI intent/dtype/metadata 相同，反向 NIfTI header/affine 相同，峰值 allocation 未增加。

| H100 完整 API，含读写 | 优化前 FNIT，两组中位数 | 当前同源码，两组中位数 | 两版相同的峰值 allocation |
|---|---:|---:|---:|
| MNI152 T1 2 mm → fsaverage164k | 0.250 / 0.232 s | 0.229 / 0.241 s | 6,232,576 B |
| fsaverage164k → 默认 MNI | 2.252 / 2.160 s | 2.023 / 2.017 s | 205,128,704 B |

正向左右各 163,842 个 float32 值、反向 16,777,216 个体素的最大误差为 0，相同值比例均为 100%。共享 H100 默认 TF32、进程 allocation 上限 20 GB；两组时钟和逐次结果见[同源码 GPU 报告](../multimodal_cpu_20261004/gpu_final_20261004.public.json)。H100 验证直接覆盖 MNI↔fsaverage；fsLR 与换密度路径的 CPU/Workbench 结果另列，没有将未测试路径写作 GPU benchmark。

## 历史记录（2026-09-29）

## 数据和环境

- MNI 输入：FSL 发布的 `MNI152_T1_1mm.nii.gz`，SHA-256 `d1f03e160c2548592a01d98d44d7e0ffa8a8ef58bc9b07d26369e214ba170edb`。此文件只用于对照测试；FNIT 不调用 FSL 命令。
- 表面输入：fsaverage6 平均沟深图，左侧 SHA-256 `fa7e34c73a13a714eb1caf9c751b0d0fd4242bf2ba81a70293d700b8bb107ae5`，右侧 `dbdc00ca7c8861ce792d2636f7348fde22fae9a5f34623a7162e305823f8acd7`。
- 空间资产：HCPpipelines `f8cac6892f88bdf889d644711ff038198eb81533` 的 2017 年球面和面积文件；CBIG `v0.18.1-Update_stable_project_unit_test` 的 FS5.3 RF-ANTs 映射。全新目录在线安装 38 个文件，38 个 SHA-256 均通过；随后从该目录完成了 MNI→fsLR32k 运行。
- 本地 CPU：Intel Xeon Gold 6254，PyTorch 2.5.1、Nibabel 5.4.2、SciPy 1.17.1、Workbench 1.5.0、MATLAB R2023b。计时采用 `time.perf_counter()` 或 MATLAB `tic/toc`；官方 MATLAB 函数计时不含 MATLAB 启动。

## 与原实现对照

| 操作 | FNIT CPU | 官方 | 差异 |
|---|---:|---:|---|
| MNI152 T1 1 mm → fsaverage164k，线性 | 0.4125 s | `CBIG_RF_projectMNI2fsaverage` 2.553 s | 左 MAE 0.001314、最大 0.021764；右 MAE 0.001089、最大 0.020666；两侧相关系数均 >0.99999999999。 |
| fsaverage164k → MNI152 1 mm，最近顶点 | 4.1071 s | `CBIG_RF_projectfsaverage2Vol_single` 20.732 s | 体积仿射相同，1,029,656 个非零皮层体素逐体素相同；整图最大绝对差 0。 |
| fsaverage6 平均沟深 → fsLR32k，面积校正 | 0.7721 s | 独立运行 Workbench `-metric-resample ADAP_BARY_AREA` 0.7733 s | 双半球逐顶点相同；最大绝对差 0。FNIT 在这一步调用相同的 Workbench 命令，因此计时主要是命令启动与读写。 |

CPU 正向输出为 float32，CBIG MATLAB 输出为 double；上表的非零差值反映这一步精度及插值运算顺序。反向测试把 CBIG 正向生成的真实 T1 表面值同时交给两套程序，单独测量反向映射差异。CBIG 反向输出与 FNIT 的 1 mm NIfTI 逐体素相同。

本节记录的是 2026-09-29 当时的 CPU 实测，未包含当日尚未完成的 CUDA 验证。后续验证按上述最新记录和专项报告核对。

## 分辨率和帧检查

| 路径 | 结果 |
|---|---|
| MNI152 1 mm → fsaverage41k、fsLR32k | 双侧分别输出 40,962、32,492 个顶点。 |
| 原始 MNI T1 经线性重采样形成的 0.5 mm 图 → fsaverage3k | 双侧各 2,562 个顶点。0.5 mm 图不是独立扫描。 |
| fsLR32k → fsLR59k、fsaverage10k | 双侧分别输出 59,292、10,242 个顶点。 |
| fsLR32k → MNI152 | CBIG 1 mm 掩膜内 1,029,656 个非零体素。 |
| fsaverage164k → MNI152 2 mm、0.5 mm 参考网格 | 分别得到 `(91,109,91)`、`(363,435,363)`，皮层非零体素数分别为 128,715、8,255,692；耗时 0.97、15.62 秒。 |
| MNI T1 两帧图 → fsLR32k → MNI152 两帧图 | GIFTI 每侧两帧、NIfTI `(256,256,256,2)`；第二帧为第一帧的 0.5 倍，两端最大比例误差为 0。 |
| fsaverage6 二值皮层标签 → fsLR32k | 双侧标签 GIFTI 可由 Workbench `-label-resample` 读取。 |

## 复现方式

先运行 `fnit-setup-space-assets --output-dir /tmp/fnit-space-assets`，再按[功能说明](../../docs/space_conversion/README.md)调用 `convert_space`。官方数值对照使用以下两个 CBIG 函数，均指定上述发布的 RF-ANTs 文件：

```matlab
[lh, rh] = CBIG_RF_projectMNI2fsaverage('/path/MNI152_T1_1mm.nii.gz', 'linear', lh_map, rh_map);
[projected, projected_seg] = CBIG_RF_projectfsaverage2Vol_single(lh, rh, 'nearest', reverse_map, cortex_mask);
```

Workbench 对照命令见功能说明。所有计时都在单被试、双半球运行；运行前后的路径、输出顶点数、仿射和数值均已直接读取核对。大型原始模板与生成影像未加入 Git 仓库。
