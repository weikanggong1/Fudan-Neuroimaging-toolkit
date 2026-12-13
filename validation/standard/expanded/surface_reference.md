# ds000114 的双侧表面阶段独立对照

## 评估范围

比较已经完成体积预处理和皮层重建的同一次访视。每人从两条 184 帧 BOLD 和左右原生表面开始，计算四级脑沟配准、皮层投影和 91k CIFTI。原始 BOLD 预处理、最初的重建和 graymid 制备都在计时前完成。输入是 [ds000114 标准组](../README.md) 的 `ses-test`、`task-fingerfootlips`，TR 2.5 秒。这个单项覆盖正式表面接口的完整信号路径，不能替代从原始影像运行 fMRIPrep 25.2.4 的验证。

```mermaid
flowchart LR
    A[同人重建表面] --> B[FreeSurfer 表面与形态转换]
    B --> C[Workbench 皮层范围和球面初始化]
    C --> D[newMSM 双侧脑沟配准]
    D --> E[Workbench 面积校正与 32k 投影]
    V[T1w 空间 BOLD] --> E
    E --> F[Workbench 91k CIFTI]
    M[MNI 空间 BOLD 与 HCP 分区] --> F
    F --> G[核验时轴、脑模型及信号]
```

原版验证用 [FreeSurfer 8.2.0](https://github.com/freesurfer/freesurfer) 的 `mris_convert` 转换 14 个几何和形态文件，[FSL newMSM 1.0](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/msm/index.html) 在两侧独立估计球面映射，[Connectome Workbench 2.1.0](https://www.humanconnectome.org/software/connectome-workbench) 准备 ROI、投影和组装 CIFTI。每个原版进程都由独立脚本直接调用，左右半球并行，每侧固定 1 个线程。原版不读取 FNIT 生成的球面、投影或 CIFTI 结果。

候选在 H200 上运行，采用 TF32、双侧并行、总计 2 个主机线程，每侧 1 个。使用既有重建和 `preproc` 时序。候选入口在几何准备和投影中也需要同版 `wb_command`，两端共享这部分实现。原版单独估计脑沟配准并用 Workbench 组装 CIFTI，候选用 FNIT 的 MSMSulc 和 CIFTI 组装。上游的 MNI 时序相同，因此须分别报告皮层和皮层下结构。现有计时刻画这套混合流程，不能解读为纯 CUDA 对纯 CPU。

## 输入与输出

| 参数 | 说明 |
| --- | --- |
| `--subject` | `sub-01` 至 `sub-10` 中一个编号。 |
| `--surfaces` | 每人提供 `mri/orig.mgz`，双侧 `surf/{lh,rh}.{white,pial,graymid,sphere,sphere.reg,sulc,thickness}`。本组已核验 fsnative 到 T1w 的世界矩阵为单位阵。 |
| `--volume` | [体积阶段](volume.py)的输出根目录。逐例核验 `candidate.json` 和 T1w、MNI152NLin6Asym 的两份 4D preproc BOLD 摘要。 |
| `--assets` | `fnit-setup-fmri-surface-assets --fmriprep` 安装的 HCP/TemplateFlow 文件，包括 32k/164k 球、脑沟、皮层 ROI、19 个皮层下标签和 MSMSulc 配置。 |
| `--fs-home`、`--fs-libs` | 独立 FreeSurfer 安装根目录及动态库搜索路径，后者用冒号分隔。使用本机已有的许可配置。 |
| `--msm`、`--msm-libs` | 官方 newMSM 1.0 h442c261_5 可执行文件与所需运行库的搜索路径。 |
| `--wb` | Workbench CLI 2.1.0 的 `wb_command` 路径。 |
| `--out` | 新建原版结果根目录。每人单独保留命令、日志、球面、左右 184×32,492 GIFTI 序列、184×91,282 CIFTI 及 `reference.json`。 |
| `--reference`、`--candidate` | 评分时分别指向原版结果和冻结的 [FNIT 表面阶段](surface.py)输出。评分检查两端输入、结果和回执。 |
| `--source` | 评分时使用的候选 `src/fnit` 目录，默认用当前仓库源码。若来自单独冻结的环境，传入该次运行的源码，按文件名和内容重算摘要。 |

## 复测

在仓库根目录、FNIT Python 环境下运行。先按[扩展评估](README.md)准备已有体积结果、重建、模型和独立原软件。脚本只接受在此协议下核验的原软件二进制和配置，校验值见 [surface_native.py](surface_native.py)。设置下列变量为本机实际路径。完整命令与日志可能含本机输入输出路径，留在本机。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
reference_root=$(mktemp -d)
export SURFACE_CANDIDATES=$(mktemp -d)

# 单例。完整队列可按顺序循环 sub-{01..10}，逐例计时和复核。
subject=sub-01
# 在获分配的单张 H200 上运行候选，使用与原版相同的 BOLD、重建、模板与 Workbench。
python -m validation.standard.expanded.surface \
  --subject "$subject" --data "$BIDS_ROOT" --surfaces "$SURFACES" --volume "$VOLUME" \
  --assets "$HCP_ASSETS" --wb "$WB_COMMAND" --out "$SURFACE_CANDIDATES"

# 原版各子进程使用单线程，禁用 CUDA。
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
python -m validation.standard.expanded.surface_native \
  --subject "$subject" --surfaces "$SURFACES" --volume "$VOLUME" --assets "$HCP_ASSETS" \
  --fs-home "$FREESURFER_HOME" --fs-libs "$FS_LIBS" --msm "$NEWMSM" \
  --msm-libs "$MSM_LIBS" --wb "$WB_COMMAND" --out "$reference_root"

python -m validation.standard.expanded.surface_pair \
  --subject "$subject" --reference "$reference_root" \
  --volume "$VOLUME" --candidate "$SURFACE_CANDIDATES"

# 仅读取已评分的逐人结果，重新汇总。
python -m validation.standard.expanded.surface_pair --reference "$reference_root"
```

也可在 Python 调用原版验证入口，使用与命令行相同的路径和参数。

```python
from argparse import Namespace
from pathlib import Path
import os
from validation.standard.expanded import surface_native, surface_pair

def folder(name):
    return Path(os.environ[name]).resolve(strict=True)

subject = "sub-01"
reference = Path("independent_surface").resolve()  # 新的原版结果根目录
volume = folder("VOLUME")                         # 既有双空间预处理输入
surface_native.run(Namespace(
    subject=subject, surfaces=folder("SURFACES"), volume=volume, assets=folder("HCP_ASSETS"),
    fs_home=folder("FREESURFER_HOME"), fs_libs=os.environ["FS_LIBS"],
    msm=folder("NEWMSM"), msm_libs=os.environ["MSM_LIBS"], wb=folder("WB_COMMAND"),
    out=reference,
))
surface_pair.pair(Namespace(
    subject=subject, reference=reference, candidate=folder("SURFACE_CANDIDATES"), volume=volume,
))
surface_pair.report(reference)
```

## 原版步骤及评分规则

转换使用 `mris_convert --to-scanner`，形态数据用 `mris_convert -c`。双侧先根据 thickness 生成 ROI，再用 `-surface-sphere-project-unproject` 初始化球面、回归旋转、归一到 100 mm 半径并反转 sulc 符号。newMSM 命令指定 `--inmesh`、`--refmesh`、`--indata`、`--refdata` 和 `--conf`，四级配置为 `MSMSulcStrainFinalconf`。投影执行[原版五步 Workbench 命令](../../../docs/fmri/surface.md#4-原软件调用)。最后用 `-volume-reorient` 逐轴重排体素，以 `-volume-label-import` 编码 HCP 结构，再用 `-cifti-create-dense-timeseries` 组装。未做信号插值来匹配 CIFTI 轴。

[评分脚本](surface_pair.py)先核对 TR、时间起点、总帧数、脑区名称、顶点编号、体素坐标和仿射。仅允许按唯一解剖坐标重排灰坐标，拒绝重复位置、错误的半球或网格。验证 59,412 个皮层位置及 31,870 个皮层下位置。两侧 GIFTI 在皮层 ROI 内还需与各自 CIFTI 一致。绝对误差和 RMSE 纳入所有帧，时间相关只排除任一侧恒定的序列，另记排除数量。配准球按同一顶点顺序统计三维弦距，单位毫米。

原版墙钟涵盖转换至 CIFTI 写盘，另存每条命令用时。候选墙钟涵盖表面 API、其内部输入核验和结果写盘。排队、首次数据准备、离线哈希和比较单列或排除。分步计时包含并行子步骤，不能直接相加。每人按原版秒数除以候选秒数，最后跨人取中位数。用 `verified.json` 的 `verified` 和 `expected` 核对分母，`complete=true` 才表示十人均已验收。

## 单线程复核方案

四级 HCP 配置在两端相同。原版脚本先核对发行版 `MSMSulcStrainFinalconf` 的 SHA-256，在独立副本中只追加 `--numthreads=1`，再核对副本与两份配准动态库的摘要。对每个半球使用 `OMP_NUM_THREADS=1`、`OMP_THREAD_LIMIT=1` 和 `OMP_DYNAMIC=FALSE`。FNIT 显式传入同一原始配置，使用 `parallel=True, cpu_threads=2, msmsulc_qc_policy="report"`。记录方向告警，保留原始配准坐标。

评分检查原版日志中实际报告的 1 线程、HOCR、四级 50/10/15/15 次迭代上限以及 Pearson 度量。原始配置首级写为 3，newMSM 1.0 已移除 NMI，两端均实际按 Pearson 计算。FNIT 评分还核对每侧线程、控制网格和正则项。逐数组核对旋转球、原生脑沟、参考球和参考脑沟的 SHA-256，球面包含顶点和三角面，排除 GIFTI 路径等元数据的影响。

[原版 HOCR 实现](https://github.com/rbesenczi/newMSM/blob/260718953547743c028a45f8c885d163441df87a/libraries/msm-newmeshreg/include/Fusion/Fusion.h#L148-L189)用 OpenMP 并行计算候选标签代价。该发行版中的随机设备调用属于 [MCMC 优化器](https://github.com/rbesenczi/newMSM/blob/260718953547743c028a45f8c885d163441df87a/libraries/msm-newmeshreg/src/mcmc_opt.h#L46)，当前 HOCR 流程未使用这个优化器。两线程运行间的差异已出现在离散优化阶段。尚不能把差异归因于某一条并行指令。

### 2026-12-13 的两例重复试验

本次以旧表面流程保留的旋转球、脑沟和模板为共同输入。先指定每侧单线程首测为主结果，第二次测量只检验重复性，并在相同输入上补跑一次双线程作诊断。FSL newMSM 1.0 的四级 HOCR 配置仅在线程数上有差别。[逐侧审计记录](surface_repeat.json)保留了三次实测时间、输入数组及输出文件摘要。表内各时间均为独立单侧原版配准，不含几何准备和时序投影。

| 受试者及半球 | 单线程首测秒 | 单线程复测秒 | 双线程复测秒 | 两次单线程不同顶点数 | 单线程首测与本次 FNIT 不同顶点数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| sub-08 右 | 697.770 | 693.650 | 402.702 | 0 / 139,821 | 0 / 139,821 |
| sub-10 左 | 686.336 | 686.243 | 398.048 | 0 / 104,110 | 0 / 104,110 |

两侧单线程重复的三角面和坐标均逐值相同，日志中的层级、迭代、梯度和标签代价共 1,001 行及 929 行也分别相同。本次双线程复测与上一次表面双线程原版的平均弦距分别为 0.508337 mm 和 0.278680 mm。单线程增加了原版耗时。这两侧的重复试验仅说明在所测条件下未再观察到漂移。

[179ec3ed 的 FNIT 配准](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/179ec3ed/src/fnit/msm/msmsulc.py)在同一输入上使用 H200，双侧并行且每侧一个主机线程。08 和 10 的双侧配准分别为 47.215 秒及 43.656 秒。此处原版只计单侧，故不计算加速比。对照旧版 9b02ad2e，08 右侧旧候选与本次单线程原版仍相差 0.709015 mm，10 左侧为 0 mm。08 的变化同时涉及候选版本和原版重复性，无法只归于线程设置。

记录中，`t1-r1`、`t1-r2` 表示两次单线程测量，`t2-r1` 表示本次双线程诊断。`original1` 和 `original2` 分别对应此前双线程单项和双线程表面测量，`fnit1` 对应此次 FNIT 配准，`fnit9b02` 对应历史表面候选。

### 单独复查配准重复性

先按上述步骤生成原版 `sub-08` 与 `sub-10` 结果。下例对 08 右和 10 左各使用同一输入再跑两次，始终以第一次为基准，第二次只检验重现性。重复用时不计入表面阶段，所有输出均单独保存。为避免选取偏向某一实现的结果，重跑后仍保留表面阶段第一次计时和原始误差。

```bash
export REFERENCE_ROOT="$reference_root" HCP_ASSETS NEWMSM MSM_LIBS
python - <<'PY'
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from validation.standard.expanded import surface_native as native
from validation.standard.expanded.surface_pair import coordinates

root = Path(os.environ["REFERENCE_ROOT"]).resolve()
assets = Path(os.environ["HCP_ASSETS"]).resolve()
mesh = assets / "global/templates/standard_mesh_atlases"
binary = Path(os.environ["NEWMSM"]).resolve()
env = native.msm_environment(os.environ["MSM_LIBS"])
native.verify_msm_build(binary, env)
for subject, side in [("sub-08", "R"), ("sub-10", "L")]:
    case = root / subject
    inputs = native.msm_files(case, mesh, side)
    record = native.read(case / "reference.json")
    native.require(native.array_hashes(inputs) == record["msm"]["arrays"][side], "Inputs changed")
    spheres = []
    for attempt in (1, 2):
        folder = root / "repeat" / subject / side / str(attempt)
        folder.mkdir(exist_ok=False, parents=True)
        config = folder / "sulc.cnf"
        native.write_msm_config(assets / "MSMConfig/MSMSulcStrainFinalconf", config)
        argv = [binary, *native.msm_args(inputs, config, folder / "msm.")]
        log = folder / "native.log"
        with log.open("x") as stream:
            started = time.perf_counter()
            subprocess.run(argv, cwd=folder, env=env, check=True, timeout=3600,
                           stdout=stream, stderr=subprocess.STDOUT)
            seconds = time.perf_counter() - started
        native.verify_msm_log(log)
        sphere = folder / "msm.sphere.reg.surf.gii"
        native.write(folder / "receipt.json", dict(seconds=seconds, sphere=native.digest(sphere)))
        spheres.append(coordinates(sphere))
    (a, t), (b, u) = spheres
    native.require(a.shape == b.shape and np.array_equal(t, u), "Incompatible meshes")
    delta = np.linalg.norm(a - b, axis=1)
    print(subject, side, len(delta), np.count_nonzero(delta), delta.mean(), delta.max())
PY
```

## 2026-12-14 单线程表面阶段（10/10）

[十人逐例数据](surface184_t1_progress.json)均来自 [f2983a63](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/f2983a6307b87b8e67c743e82f461248f22393f4/validation/standard/expanded)。双方沿用同一份预处理 BOLD 和重建表面，在同一台 H200 主机分时测量。左右半球并行，每侧一个线程。原版用 CPU 运行 FreeSurfer、newMSM 和 Workbench。候选用 H200 执行 FNIT 计算，并与原版共用 Workbench 投影。计时从表面准备到写出 CIFTI，不包括上游重建和体积预处理。

原版用时中位数 **923.352 秒**，FNIT 用时中位数 **213.279 秒**。将每人的原版秒数除以 FNIT 秒数，中位数为 **4.524 倍**，范围为 3.633 至 5.648 倍。FNIT 峰值分配最多 2.386 GB。

| 步骤 | 原版秒数中位数 | FNIT 秒数中位数 |
|---|---:|---:|
| 准备 | 11.665 | 11.140 |
| 双侧脑沟配准 | 771.434 | 53.361 |
| 投影 | 126.025 | 125.960 |
| CIFTI 组装 | 7.188 | 7.120 |

逐一读取两端的球面文件，20 个半球共 2,498,029 个顶点的坐标和三角面索引均相同。sub-01、02、07、09 和 10 的方向告警仍保留。坐标一致只说明两端复现了相同的结果，方向质量仍需单独检查。

每人的 184 帧和 91,282 个灰坐标顺序一致。共同输入的 31,870 条皮层下序列逐值一致。在 59,412 个皮层位置上评估投影信号，部分采样值仍有差异。每人按非恒定序列计算的平均时间 r 在十人中的中位数为 **0.999999970778**。皮层 MAE 中位数为 **0.000266151**，最高为 0.002412729（sub-06）。完整 91k 的 MAE 中位数为 0.000173228。

### 2026-12-13 首批两例复核

按[提交 f2983a63](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/f2983a6307b87b8e67c743e82f461248f22393f4/validation/standard/expanded)在同一台 H200 主机重跑了此前误差最大的两例。两端从同一次访视的预处理 BOLD 和重建表面开始，均包括双侧配准、投影和 CIFTI 写出。已核对该提交的 686 个 FNIT Python 文件及三份执行和评分脚本的 SHA-256。以下两例已计入上方十人汇总。

| 被试 | 原版总秒 | FNIT 总秒 | 逐人加速比 | FNIT 峰值分配 GB | 球面不同顶点数 | 方向质控 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| sub-08 | 917.641 | 221.035 | 4.152 倍 | 2.347 | 0 / 279,753 | 通过 |
| sub-10 | 814.305 | 177.753 | 4.581 倍 | 2.251 | 0 / 206,731 | 保留告警 |

各步耗时以秒计。原版统计双侧并行阶段墙钟。FNIT 的准备包括体积状态核验、重建适配和原生表面准备，配准包括初始球面准备，投影包括面积表面准备。各步骤的边界略有不同，加速比只使用完整表面墙钟。

| 被试 | 实现 | 准备 | 脑沟配准 | 皮层投影 | CIFTI |
| --- | --- | ---: | ---: | ---: | ---: |
| sub-08 | 原版 | 12.647 | 750.242 | 147.343 | 7.409 |
| sub-08 | FNIT | 11.615 | 50.940 | 146.926 | 7.395 |
| sub-10 | 原版 | 9.314 | 687.106 | 110.477 | 7.407 |
| sub-10 | FNIT | 11.515 | 46.928 | 109.526 | 6.938 |

两人的 184 帧和 91,282 个灰坐标均按原始顺序一一对应。皮层 MAE、RMSE 和最大绝对差均按 59,412 个皮层位置计算。时间相关均值仅使用非恒定序列。

| 被试 | 皮层 MAE | 左侧 MAE | 右侧 MAE | 皮层 RMSE | 皮层最大绝对差 | 时间相关条数 | 平均时间 r | 完整 91k MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sub-08 | 0.000027284 | 0.000026198 | 0.000028370 | 0.000060 | 0.002686 | 58,818 | 0.999999999998 | 0.000017758 |
| sub-10 | 0.000324514 | 0.000027466 | 0.000621362 | 0.051680 | 13.007996 | 58,824 | 0.999999993957 | 0.000211214 |

两人的 31,870 条皮层下时序均逐值一致。四侧球面的三角面和顶点完全相同，皮层时序仍分别存在 2,661,523 和 2,541,229 个不同采样值。08 的皮层 MAE 从旧协议的 11.530270 降至 0.000027284，10 从 4.057698 降至 0.000324514。两次测量使用不同版本和线程预算，不能据此单独估计改动某一个参数的效果。

## 2026-12-13 历史十人对照（每侧 2 线程）

下列十人结果对应 [9b02ad2e](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/9b02ad2e7d57610184c848161c4829ff5498cce3) 冻结候选和[修改前的评分协议](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/179ec3ed/validation/standard/expanded)。两侧合计 4 个主机线程。历史数据单独保留，不能与单线程结果合并。

[十人逐项数据](surface_progress.json)已完成 10/10 人。所有人均保留 184 帧，两端的时间轴和 91,282 个灰坐标顺序全部一致。原版用时中位数为 581.461 秒，冻结的 FNIT 候选为 169.294 秒。逐人用时比中位数为 **3.32 倍**，十人均有加速。两次测量在同一共享 H200 主机的不同时段进行，原版只用 CPU。

每人先在 59,412 个皮层位置计算信号误差，再跨人汇总。皮层 MAE 中位数为 0.000880，算术平均为 1.559484。两例较大的偏差拉高了平均值。逐人平均时间相关系数的中位数为 0.999999947，算术平均为 0.999134439。皮层下 31,870 条时序来自共同的 MNI 输入，十人均逐值一致。

### 首例分步结果

`sub-01` 原版合计 545.611 秒，FNIT 合计 169.995 秒，时间比 3.21 倍。

| 步骤 | 独立原版秒 | FNIT 秒 |
| --- | ---: | ---: |
| 原版几何、ROI 与球面初始化，候选原生表面准备 | 10.757 | 4.752 |
| 原版双侧 newMSM，候选 MSMSulc 准备和注册 | 443.870 | 76.465 |
| 面积表面准备与双侧投影 | 81.003 | 71.952 |
| CIFTI 组装 | 9.979 | 7.509 |

球面初始化的计时分组有差别。候选还单独记录了 5.514 秒的体积状态核验和 0.668 秒的重建适配。使用完整墙钟计算总体时间比。

| 信号范围 | 序列数 | 参与时间相关的序列数 | 平均时间 r | MAE | RMSE | 最大绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 双侧皮层 | 59,412 | 58,847 | 0.999999880 | 0.002280 | 0.192674 | 85.2722 |
| 皮层下 | 31,870 | 31,870 | 1.000000000 | 0 | 0 | 0 |
| 完整 91k | 91,282 | 90,717 | 0.999999922 | 0.001484 | 0.155442 | 85.2722 |

两侧估计球面的 211,367 个顶点坐标逐值相同。皮层共有 3,057,207 个采样值不同，最大绝对差出现在右侧。保留球面的方向告警。原版 newMSM 提示 NMI 已移除，实际四层使用 Pearson。Workbench 对半径调整前的球面和部分 Caret 体积扩展字段发出警告。已检查最终灰坐标、轴顺序、左右 GIFTI 和皮层下信号，均通过规定检查。

![首例双侧皮层平均绝对误差及差异最大顶点的 BOLD 时序](surface.png)

上图以对数色阶显示首例 184 帧的皮层平均绝对误差。每个三角面绘制三个顶点的平均值，颜色在 10⁻⁵ 和 10⁻² 处截断。下图显示单帧差值最大的右侧第 25,063 号顶点（从 0 计数）。即使时序相关接近 1，局部信号幅度仍可能不同。

以下命令用[原始画图程序](plot_surface_reference.py)从首例两份已核验的 CIFTI 和独立原版两侧中层表面复现此图。绘图需要 Matplotlib。输出文件须是新路径。

```bash
python -m validation.standard.expanded.plot_surface_reference \
  --candidate "$SURFACE_CANDIDATES" --reference "$reference_root" \
  --subject sub-01 --out "$reference_root/surface.png"
```

## 两例较大偏差和球面告警

其余八人的皮层 MAE 均低于 0.002413。表中球面距离为两端在同一原生顶点的平均三维弦距。

| 受试者 | 全皮层 MAE | 左侧 MAE | 右侧 MAE | 平均时间 r | 左侧球面距离 mm | 右侧球面距离 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sub-08 | 11.530270 | 0.000026 | 23.052753 | 0.993480 | 0 | 0.726216 |
| sub-10 | 4.057698 | 8.117508 | 0.000621 | 0.997865 | 0.278680 | 0 |

将本次原版与此前的独立 newMSM 单项对照交叉检查，`sub-10` 左侧和 `sub-08` 右侧的原版程序、四级配置及每侧两线程设置一致，输入旋转球坐标、三角面和脑沟值也逐值相同。`sub-10` 左侧的 FNIT 球面坐标与此前原版逐值相同，本次原版与此前原版有 66,040/104,110 个顶点坐标不同，平均弦距 0.278680 mm。`sub-08` 右侧两次原版的平均弦距为 0.508337 mm，末级分别在第 8 和第 10 轮收敛。差异已出现在球面注册阶段。后续单线程复核见上文。

候选保留了五人八侧的球面方向告警，涉及 `sub-01` 左侧、`sub-02` 右侧及 `sub-07`、`sub-09`、`sub-10` 双侧。`sub-08` 两侧均无方向告警。`sub-10` 两侧都有告警，但较大信号偏差集中在左侧。所有样本均纳入统计。

## 方法来源

- [Robinson 等，2018，MSM 表面配准](https://doi.org/10.1016/j.neuroimage.2017.10.037)
- [Glasser 等，2013，HCP 最小预处理流程](https://doi.org/10.1016/j.neuroimage.2013.04.127)
- [FreeSurfer mris_convert](https://surfer.nmr.mgh.harvard.edu/fswiki/mris_convert) 与 [Workbench 命令说明](https://www.humanconnectome.org/software/workbench-command)
