# FNIT 外部依赖替换与 H200 实测

2026-12-15 · [逐项数值](results.json) · [清理前源码](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/e5d4f7333c135d62750a5352415c428e4b721800) · [标准评估](../../README.md)

本次使用 [OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 ses-test 访视。重建选用 sub-06，球面配准选用 sub-08，中层面输入复用覆盖十人。精度指与各项原版参考的一致性。重建目标为每例少于 300 秒、DK 68 区宏 Dice 至少 0.99。速度已达标，皮层一致性未达标，未扩大重建样本量。

以下依赖情况对应[当时的版本](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/a1e66d96f56bfe487965e641d14c519974f30aba)。后续已将 CUDA 网格流程设为唯一重建入口，详见[默认重建复核](../mesh_default/README.md)。

## 当时已移除的依赖

| 功能 | 测试时的实现 | 当时的条件 |
|---|---|---|
| MSMSulc、MSMAll | FNIT 的 HOCR 归约与二值原始对偶图优化，共享稀疏邻接表 | 构建环境仍需 C++17 编译器。运行不加载原 FastPD，MSMAll 本次仅验证共用求解器和单元测试 |
| 白质编辑 | 有序 Numba 扫描和 PyTorch CUDA，保留原排列顺序，提前检查能否到达特定区域 | 使用原始存储类型和网格 |
| 曲率 | FNIT 离散几何、八张曲率图和有序统计 | 保留双精度几何与原顺序归约 |
| MNI 变换 | 已有 FNIT GPU 实现 | 清理三个未使用的构建目标和相关指纹，没有单独宣称加速 |
| 已有中层面的表面 fMRI | 直接检查并复用同人解剖结果 | 输入需包含左右中层面，缺失时仍用 mris_expand |

旧混合重建的[安装清单](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/a1e66d96f56bfe487965e641d14c519974f30aba/tools/setup_recon_all_native_conda.sh)由 17 个减到 12 个。删除 mri_edit_wm_with_aseg、mris_curvature_stats、mri_warp_convert、mri_ca_register 和 mri_convert 的构建与运行依赖。仍有独立编译的配准、分割、拓扑、表面放置和标签处理程序。不同选项只使用其中一部分。N4 的原生和 Python 路径还分别涉及 ITK 和 SimpleITK。基础科学计算库、权重、图谱、模板和 Workbench 按功能保留。许可附件不参与计算。

## 单个原始 T1w 的重建

同一张 H200，两次从空目录启动公开的 `FNIT_recon_all --backend mesh`。使用四个 CPU 线程、FP32/TF32 及既有 FP64 几何运算。首次使用原进程内存策略。复测时，Linux 主机设置为 `always` 的透明大页在该命令期间临时关闭，随后恢复。没有改变主机设置。节点负载及 JIT 缓存也可能影响计时。

| 环节 | 原配置，秒 | 复测，秒 |
|---|---:|---:|
| 解剖分割 | 130.39 | 10.66 |
| 辅助分割 | 111.11 | 21.55 |
| 白质处理 | 71.25 | 2.86 |
| 表面精修 | 52.15 | 1.55 |
| DK 分区 | 34.24 | 1.78 |
| 完整命令，含启动和校验 | **569.499** | **86.471** |

两次命令耗时比为 6.59 倍。前一日同人网格流程为 [107.91 秒](../../../../docs/recon_all/MESH_PRECISION_1214.md)。FreeSurfer 8.2 同输入存档耗时 5,735.363 秒，跨环境耗时比 66.33 倍。该数字不能代表同机同算法加速。网格流程以自有网格修复替代有序遗传拓扑搜索，不能据此认定与旧混合重建完全等价。

两次均通过标准 138 项和扩展 261 项检查，PyTorch 峰值分配 15.30 GB，峰值保留 18.15 GB。直接子进程检查未发现原版阶段命令调用。260 个文件逐字节一致，唯一不同的 `mri/orig.mgz` 的尾部记录了两个输出目录各自的变换路径及长度。其体素、空间矩阵和主头一致。独立评价器除自身计时外的输出完全相同。

| 体积标签 | 纳入宏平均的区数 | 对 FreeSurfer 的 Dice | 优化前后不同体素 |
|---|---:|---:|---:|
| aseg.presurf | 37 | 0.999958 | 0 |
| aseg | 37 | 0.995436 | 0 |
| ribbon | 4 | 0.951337 | 0 |
| aparc+aseg | 103 | 0.912800 | 0 |
| wmparc | 171 | 0.899471 | 0 |
| aparc+aseg 中的 DK 皮层区 | 68 | **0.868745** | 0 |

宏平均排除背景，单侧出现的非零标签计零。DK 取左右各 34 区。第一行图为 FreeSurfer，第二行为 FNIT，青色是白质面，橙色是软脑膜面，末行红色表示 aparc+aseg 的体素标签差异。

![单人三视图、皮层表面和分区差异](sub06.png)

## 两项原生程序的独立替换

使用 sub-06 已冻结的 FNIT 阶段输入。先由独立的 FreeSurfer 8.2 命令生成参考结果，保存输入、输出和程序摘要。复测只读相同输入并与冻结参考核对，不读取许可。两个阶段均包含文件读写，导入和 GPU 上下文初始化在外层完成。原版采用主机原内存策略，最终 FNIT 复测采用上述进程内存设置。这两项不计入网格路线的提速。

- 白质编辑的原版耗时为 24.799、24.462 秒。此前混合算子为 30.107、38.140 秒。最终目录的三次文件调用为 10.151、3.612、3.620 秒。按两边中位数计算为 **6.80 倍**。第一轮含本目录首次编译开销。每次 16,777,216 个体素和空间矩阵都与原版一致。
- 曲率按左、左、右、右顺序调用。原版分别为 1.705、1.511、1.545、1.413 秒，最终 FNIT 为 2.956、0.321、0.334、0.337 秒。首次调用较慢，四次合计耗时比为 **1.56 倍**。双侧 16 张图和两份统计文件逐字节一致。
- 保留了早期不稳定的计时。相同白质候选在异常节点的默认内存策略下耗时 48.49 至 82.97 秒，另一台 H200 上为 6.10 至 7.57 秒。原节点临时关闭进程透明大页后三次为 4.63、4.18、4.03 秒。共享环境下应同时记录首次和后续调用。

## MSMSulc 的二值图优化与整例配准

从 sub-08 的实际配准中采样 33 组二值图，共 73,920 个三角面、37,026 个顶点决策。旧版和自有求解器各在一个 CPU 核上交替计时 8 轮。H200 主机上的批次中位时间为 489.97 和 318.01 毫秒，逐对耗时比中位数 **1.42 倍**。所有二值决策相同。该计时包括 HOCR 归约和求解。

| 双侧配准，单位为秒 | 旧图优化 | 新图优化 | 旧耗时 / 新耗时 |
|---|---:|---:|---:|
| 配对 A，先旧后新 | 77.782 | 78.330 | 0.993 |
| 配对 B，先新后旧 | 50.813 | 48.331 | 1.051 |

每对在同一张 H200 上运行，每侧一个 CPU 线程。两对来自不同节点，第二对的两端均在同一进程内存策略下测量。双侧配准使用同一份已准备的球面和脑沟数据，不含 Workbench 输入准备。按配对取中位数为 **1.022 倍**，两次测量不足以确认稳定的整例提速。与固定官方 newMSM 输出比较，左右共 279,753 个顶点最大坐标差 0 mm，559,498 个三角面索引零差异。

## 表面 fMRI

[中层面独立检查](../mid_surface.md)覆盖十人 20 个半球。直接复用中层面，单人中位 1.599 秒，外部命令尝试为零。逐点均值与已有中层面的最大距离为 1.650 mm。当前[表面流程](../../../../docs/fmri/surface.md)在缺少中层面时需另给同网格的双侧中层面。该项没有计入完整 fMRI 耗时。

## 复核命令

在当前仓库根目录运行，参考扩展只在隔离的旧版评估环境中构建。`T1` 为原始 T1w，`WEIGHTS` 为模型和图谱根目录，`MESH` 为四项网格资源目录，`SUBJECT` 为同一人的阶段输入目录，`REF` 为对应的原版重建目录，`OUT` 为新的输出根目录。

```bash
mkdir -p "$OUT"
FNIT_recon_all "$T1" "$OUT/mesh" --backend mesh --device cuda:0 --threads 4 \
  --weights-dir "$WEIGHTS" --assets-dir "$MESH"
python tools/evaluate_recon_gpu.py --candidate "$OUT/mesh" --reference "$REF" \
  --output "$OUT/eval.json" --figure "$OUT/eval.png"
python tools/audit_mesh_compat.py "$OUT/mesh" "$REF" "$OUT/compat.json"
```

原版整例命令为 `recon-all -i "$T1" -s "$ID" -all -openmp 4`。详细输入、输出及原版步骤见[重建说明](../../../../docs/recon_all/README.md)。已有[白质编辑参考](../../../../benchmark/recon_wm_aseg_independent.py)和[曲率参考](../../../../tools/benchmark_recon_full_curvature_stats.py)时，以下命令使用包含 `report.json` 及原版阶段输出的两个目录。

```bash
python benchmark/recon_wm_edit_replay.py --mri "$SUBJECT/mri" \
  --reference "$WM_REF" --output "$OUT/wm"
python benchmark/recon_curvature_replay.py --reference "$CURV_REF" --output "$OUT/curvature"
python -m validation.standard.expanded.check_mid_surface --root "$BENCHMARK_ROOT" > "$OUT/mid.json"
```

球面输入见 [MSMSulc](../../../../docs/msm/README.md)。`PREPARED` 是含 `prepared.json` 的单人目录，`CONFIG` 是 HCP 的 `MSMSulcStrainFinalconf`。第一条使用装有旧版 e5d4f733 的解释器和当前基准脚本，记录真实决策，不计入速度。第二条使用新环境，`OLD_SO` 为自行核对来源和 ABI 的旧扩展，`SPHERES` 为本版双侧配准结果，`OFFICIAL` 为官方双侧球面目录。两套环境需使用同一 Python ABI，记录只保存在本地。

```bash
"$OLD_PYTHON" -m validation.standard.expanded.capture_fusion_reference \
  --prepared "$PREPARED" --config "$CONFIG" --output "$OUT/graphs"
python -m validation.standard.expanded.fusion_regression --graphs "$OUT/graphs" \
  --baseline-extension "$OLD_SO" --rounds 8 --spheres "$SPHERES" \
  --reference "$OFFICIAL" --output "$OUT/fusion.json"
```

二值求解器的算法出处为 Komodakis、Tziritas 和 Paragios 的 *Fast, Approximately Optimal Solutions for Single and Dynamic MRFs*（CVPR 2007）。[本版求解器](../../../../src/fnit/msm/_fusion_src/binary_fusion.h)与[上游实现及许可说明](../../../../THIRD_PARTY_NOTICES.md)均可独立查阅。
