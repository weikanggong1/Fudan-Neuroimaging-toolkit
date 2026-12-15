# 最终 white/pial 的厚度、面积与曲率

> 本页保留[旧版调用与实验记录](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/a1e66d96f56bfe487965e641d14c519974f30aba/docs/recon_all/SURFACE_METRICS.md)。其中的重建参数和调度代码仅适用于当时的版本。当前安装、调用和输出请见 [FNIT_recon_all](README.md)。

[返回 recon-all](README.md) · [阶段与命令](CONDA_CPP_STAGES.md)

CUDA 流程复用仓库已有的 `thickness_map`、`area_map` 和 `curvature_map`。CPU 流程保留 Conda 内从固定源码构建的 `mris_place_surface`。两条路径都读取最终放置后的 white/pial，不改变网格、标注或厚度定义。中间面积和顶点体积继续使用原有 PyTorch 实现。

## 输入、输出及参数

`_run_surface_metrics(binary, subject, hemi, assets, *, device) -> dict[str, float]` 是主调度内部步骤，没有独立 CLI。`binary` 是当前 Conda 的 `mris_place_surface` 路径；`subject` 是已生成最终 white/pial 的被试目录；`hemi` 为 `lh` 或 `rh`；`assets` 为 FNIT 资产目录；`device` 为主流程传入的 CPU 或 CUDA 设备。参数均显式传入。GPU 逐图同步计时，返回五张图各自的秒数，包含读取、传输、计算和写出。

输入 `surf/H.white` 和 `surf/H.pial` 为 surface RAS 坐标（mm）的三角网格，必须有相同顶点数和有序面。输出为同一顶点顺序的 float32 FreeSurfer morph 文件：

| 文件 | 定义与单位 |
| --- | --- |
| `H.thickness` | 双向表面顶点搜索的平均厚度，mm；20 跳可达性约束，每方向截断至 5 mm |
| `H.area`、`H.area.pial` | 每个相邻三角形面积的三分之一，mm² |
| `H.curv`、`H.curv.pial` | 二阶邻域曲面拟合后的平均曲率，10 次邻域平均，mm⁻¹ |

输入缺失、white/pial 不对应、原生程序失败或输出缺失时抛异常。CUDA 路径需要可用的 CUDA 设备，不会自动切换到低精度或放宽验收标准。厚度在 CPU 上构建和查询 cKDTree 空间索引，在 GPU 上批量计算候选距离、法向及筛选；图上的可达性检查和裁剪使用 CPU Numba。逐图墙钟包含这些 CPU 步骤、数据传输及读写。这些指标不适用于没有顶点对应关系的两张表面。

```python
from pathlib import Path
from fnit.recon_all.native_free import _run_surface_metrics

seconds = _run_surface_metrics(
    binary=Path("/opt/conda/envs/fnit/bin/mris_place_surface"),  # CPU 路径的 FNIT 自编译程序
    subject=Path("/data/subjects/sub01"),  # 已完成最终 white/pial 放置的目录
    hemi="lh",  # 左半球；右半球为 rh
    assets=Path("/data/fnit-assets"),  # 已校验的模板和图谱
    device="cuda:0",  # CUDA 使用已有 PyTorch 函数；cpu 使用原生程序
)
# seconds 包含 thickness、area、area.pial、curv、curv.pial 的墙钟秒数。
```

对应官方命令，右侧和 pial 指标替换相应输入、输出路径：

```bash
mris_place_surface --thickness surf/lh.white surf/lh.pial 20 5 surf/lh.thickness
mris_place_surface --area-map surf/lh.white surf/lh.area
mris_place_surface --curv-map surf/lh.white 2 10 surf/lh.curv
```

## 2026-09-30 两例真实 T1 同输入验证

2026-09-30 使用两例 FNIT `b8cd17b` 从原始 T1 连续重建出的最终网格，分别调用官方 FreeSurfer 8.2、当前 Conda 源码构建程序和已有 PyTorch CUDA 函数。官方程序只用于隔离诊断。CPU/Conda 与官方相同输入的结果完全一致；PyTorch 按现有 morph 门槛检查：面积绝对阈值 0.001 mm²，其余 0.005，加 0.001 相对项。

两例左侧厚度的 Conda/CUDA 耗时分别为 20.23/5.37 秒、22.70/6.54 秒，最大误差均为 4.77×10⁻⁷ mm，没有越界顶点。左侧 white 面积最大误差为 4.77×10⁻⁷ mm²，曲率分别为 1.01×10⁻⁶、1.37×10⁻⁶ mm⁻¹。该计时包含函数读写，排除脚本导入和 CUDA 上下文初始化；GPU 与其他任务共享，单次阶段差异不能代替整例提速。

两例双侧及 pial 的逐图报告、程序和输入 SHA-256、PyTorch allocated/reserved 见[性能验证目录](../../validation/recon_all/python_gpu_port/performance_20260930/README.md)。完整整例另比较 138 项及最终脑区指标，不用阶段结果宣称整例数值验收通过。

修正调度设备传递的 `279e09f` 另直接调用生产封装，冻结 sub-01 左侧最终 white/pial 并显式启用 TF32：五张图均无超限顶点，厚度 8.39 s、white/pial 面积 0.014/0.010 s、曲率 0.727/0.655 s；PyTorch allocated/reserved 为 482,308,096/517,996,544 字节。该探针启用 CUDA 分配缓存，不代表默认关闭缓存的整例显存。[封装回归报告](../../validation/recon_all/python_gpu_port/performance_20260930/surface_metrics_wiring_tf32_279e09f.json)绑定实际源码和输入 SHA-256。

<a id="curvature-repeatability-20261001"></a>

## 同输入曲率的重复性（2026-10-01）

本次冻结 sub-01 候选 `1b8c36d25a68e253a1e59b6d02114890afa467de` 的右半球最终 pial：104,619 个顶点、209,234 个有序面，surface RAS/mm。用现有三方脚本分别在两个独立进程中运行官方 FreeSurfer 8.2.0-1、FNIT Conda 源码构建程序和 PyTorch。两轮固定同一 accelerator-a-1、物理 GPU UUID `GPU-e25cac06-0ce8-a833-abf9-09ab18c9c9ba`、四线程及 BLAS/Numba 预算、TF32 和 float32；`PYTORCH_NO_CUDA_MEMORY_CACHING=1`，未使用半精度。

曲率验收仍为既有算子门槛：`abs(candidate-reference) <= 0.005 + 0.001 × abs(reference)`，单位 mm⁻¹。未建立或调整整例指标等效阈值。保存的受控 `e036f57b62b99d2af4cd8853ab2f1e6d2a9f8c68` 与候选 `1b8c36d` 整例 white/pial 坐标及有序面逐值相同，因此下面的整例图配对也可按顶点索引比较。

| 同输入对照 | 非零差顶点数 | 最大绝对差（mm⁻¹） | P99（mm⁻¹） | 越原算子门槛顶点数 |
| --- | ---: | ---: | ---: | ---: |
| 官方：第1轮→第2轮 | 0 | 0 | 0 | 0 |
| Conda：第1轮→第2轮 | 0 | 0 | 0 | 0 |
| PyTorch：第1轮→第2轮 | 59,663 | 1.0204315×10⁻⁴ | 2.7120113×10⁻⁶ | 0 |
| 保存整例图：受控 e036→候选 1b | 58,562 | 1.0144711×10⁻⁴ | 2.8014183×10⁻⁶ | 0 |

官方和 Conda 重复输出的文件 SHA-256 也分别相同；两轮中 Conda 对官方均逐值相同。PyTorch 对官方的最大/P99 差异分别为 `1.0776520×10⁻⁴ / 1.7508864×10⁻⁵` 和 `9.8884106×10⁻⁵ / 1.7285347×10⁻⁵` mm⁻¹，两轮越门槛顶点均为 0。已有规则通过不表示逐字节一致，也不表示候选与官方整例网格相同。

实际 e036/1b 的 `surface_curvature_gpu.py` SHA-256 均为 `7af66e0b23dd19cabe8e20e7ea75686531eb87550e599d318f35dc24f7efc8e0`，`surface_area_gpu.py` 均为 `ad60ee9c6b3e45464650ac15f2fce7bc2ea3a6cb519c15f371f4f653f45964a8`。曲率导入的 `surface_thickness_gpu` 模块有更新，但 `_normals` 函数正文相同；按原函数行、LF 换行并保留一个末尾 LF 散列，均为 `36558ee6fd5d3715c1d44ab199f946f54d2829357b9b4f45ca264a0b789dca40`。实际源码、程序、输入和全部保存图的完整哈希见报告。

这次观察到同版 PyTorch 重复尾差与整例配对尾差处于相近量级。源码中的 CUDA `index_add_` 法线累加、局部拟合的矩阵乘法和 SVD 是可能的浮点差异路径，尚未通过逐算子实验定位；重复结果不能单独证明其中哪一步造成差异，也不能解释其他 19 张非零差图。这里保留 GPU/TF32 路径，整体指标等效仍为 `not_assessed`。官方在这个冻结阶段重复一致，不能据此宣布官方完整流程的重复性已经验收。

两轮 PyTorch 同步阶段墙钟为 **5.112 / 6.998 s**，含函数读取、传输、计算和写出，排除脚本导入及 CUDA 上下文初始化。三方比较的完整命令墙钟为 **12.551 / 13.406 s**。共享 GPU 利用率采样范围为 **67–100% / 99–100%**，不能从这两次单阶段时间判断优化的速度因果或整例提速。两轮父子进程合计显存的采样峰值均为 **1,990,197,248 字节**；请求采样间隔 2 s，实际最大间隔为 2.255/2.270 s，非连续峰值。分配缓存关闭时 PyTorch allocated/reserved 为 null。

可复核材料：

- [机器可读汇总及全部图配对](../../validation/recon_all/python_gpu_port/performance_20261001/curvature_repeat_rh_pial_1b/summary.json)，SHA-256 `360ad867b3e1c7bf9aa4a513a719ca9c154205760f0b7a433965774ea96e653e`。
- [第1轮原报告](../../validation/recon_all/python_gpu_port/performance_20261001/curvature_repeat_rh_pial_1b/round1_retry1/result/report.json)与[第2轮原报告](../../validation/recon_all/python_gpu_port/performance_20261001/curvature_repeat_rh_pial_1b/round2/result/report.json)。
- [第1轮完整命令和资源采样](../../validation/recon_all/python_gpu_port/performance_20261001/curvature_repeat_rh_pial_1b/round1_retry1/monitor.json)与[第2轮完整命令和资源采样](../../validation/recon_all/python_gpu_port/performance_20261001/curvature_repeat_rh_pial_1b/round2/monitor.json)。
- [实际 CPU 汇总/复现正文](../../validation/recon_all/python_gpu_port/performance_20261001/curvature_repeat_rh_pial_1b/analysis_source.log)，SHA-256 `3b8d5dfaec0ca11260e9eba60b057dd91c51ea0bcb63eba1716cf6eea2ff5853`；只读取已经保存的图，不重算 GPU。固定输入路径和新摘要输出路径在正文中列出，已有摘要存在时拒绝覆盖。
- [收回文件清单](../../validation/recon_all/python_gpu_port/performance_20261001/curvature_repeat_rh_pial_1b/local_manifest.json)：仅 JSON/log，未收回影像、表面、标量图、权重或许可证。

首次启动因遗漏 `FS_LICENSE`，官方程序在候选计算前退出；[失败日志](../../validation/recon_all/python_gpu_port/performance_20261001/curvature_repeat_rh_pial_1b/round1_failed/command.log)保留。随后仅传入既有授权许可证路径，在新 `round1_retry1` 目录重试成功，未读取或复制许可证内容。

## 三方比较脚本

`benchmark_surface_metrics.py` 的 `--subject` 是 FNIT 被试目录，`--hemi` 选择半球，`--metric` 为 area/curv/thickness，`--surface` 默认为 white，选择 area/curv 的输入表面；厚度固定读取 white 和 pial。`--native-binary`、`--reference-binary` 是候选和官方程序路径；`--assets` 为候选资产；`--output` 必须不存在，写出三张同序标量图、程序日志和 JSON。`--device` 默认 cuda:0，`--threads` 默认 4，`--code-commit` 记录实际候选源码提交。任一计算或文件检查失败时脚本报错。

```bash
# FNIT 自产表面；参考结果仅在这个隔离目录生成。
python validation/recon_all/python_gpu_port/benchmark_surface_metrics.py \
  --subject /data/subjects/sub01 \
  --hemi lh --metric thickness --surface white \
  --native-binary /opt/conda/envs/fnit/bin/mris_place_surface \
  --reference-binary /benchmark/freesurfer/bin/mris_place_surface \
  --assets /data/fnit-assets \
  --output /data/diagnostics/sub01-lh-thickness \
  --device cuda:0 --threads 4 \
  --code-commit "$(git rev-parse HEAD)"
```

报告的差异数和最大/P99/平均误差按同索引计算，因为这项测试冻结了同一网格。与官方整例网格顶点数不同时，这种配对不成立。

## 原实现与文献

- [固定版本的 mris_place_surface](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mris_place_surface/mris_place_surface.cpp)。
- Fischl B, Dale AM. Measuring the thickness of the human cerebral cortex from magnetic resonance images. *PNAS*. 2000;97:11050–11055. [doi:10.1073/pnas.200033797](https://doi.org/10.1073/pnas.200033797)。
- Fischl B. FreeSurfer. *NeuroImage*. 2012;62:774–781. [doi:10.1016/j.neuroimage.2012.01.021](https://doi.org/10.1016/j.neuroimage.2012.01.021)。
