# dMRIPipeline 三壳 117 帧配对复测

[OpenNeuro ds003138 v1.0.1](https://openneuro.org/datasets/ds003138/versions/1.0.1) 固定清单的 10 人，每人取 ses-1 的 3 套 AP 方向多壳扩散、第一壳反向 PA b0 和同次 T1w。保留全部 120 × 120 × 68 × 117 个 AP 体素和采样点，包括 3 帧 b0、20 帧 b1000、30 帧 b2000、64 帧 b3000。三壳回波时间有差异，结果用于软件数值对照。

```mermaid
flowchart TD
  A[固定 AP、PA 和 T1w] --> B[FNIT H200 两次独立从 raw 开始]
  A --> C[独立原版 CPU]
  B --> D[TBSS 共 27 张图]
  B --> E[MMORF 共 18 张图]
  C --> F[b0 选择、TOPUP、SynthStrip、EDDY、DTIFIT、AMICO]
  F --> G[FLIRT、FNIRT、九图配准和骨架掩膜]
  F --> H[同一 CPU native、T1 SynthStrip、FLIRT、MMORF、九图配准]
  D --> I[TBSS 端到端速度和精度]
  G --> I
  E --> J[MMORF 全图精度和配准时间]
  H --> J
```

## 117 帧原版 MMORF 配置修复

2026-12-13 用首例真实 T1 和张量输入复现了原版 CPU 1.0.1 的退出码 105。旧的派生脚本把停用掩膜和偏置场输出的 `NULL` 改成 `NONE`，程序将后者当成文件名。直接删除四个掩膜参数也会使输入个数不匹配。现保留[原版多模态配置](https://git.fmrib.ox.ac.uk/fsl/MMORF/-/blob/362d89429cce520c919c84d65fb3391e865cb28d/README.md#L633-679)的五个 `NULL`，保持五级掩膜开关为零，低分辨率 LM 和高分辨率 MM 的设置不变。该协议与独立的五级 SCG 对照分开统计。

`cpu-mmorf` 计时前在本次输出目录下重新生成派生驱动，避免读取旧的配置。已完成的同例 CPU 原生空间结果可以复用。若该阶段曾经失败，保留原目录和日志，给重试单独分配输出目录。通过参数解析只说明能开始配准，完整结果仍须完成输出核验。

## 准备

从项目根目录运行。测试代码基于主仓库 `9b02ad2e7d57610184c848161c4829ff5498cce3`。保留 20261002 的原始验证脚本，仅在运行目录派生独立 CPU 版本。`build_cpu.py` 固定了两份原始驱动的 SHA-256，核对原版二进制后才启动。CPU 端使用 FSL topup 2203.5、eddy_cpu 2602.0、fdt 2603.0、fnirt 2203.2、flirt 2111.4、mmorf_cpu 1.0.1、FreeSurfer 8.2.0 的 mri_synthstrip 和 AMICO 2.0.3。AMICO 使用独立 Python，原软件进程不可见 GPU。

准备好本地已获许可的 FSL、FreeSurfer 及独立 AMICO 环境。仅在 CPU 参考子 shell 激活 FreeSurfer，保持有效的本地授权，勿把授权内容写入脚本、日志或结果包。检查项目 `src/fnit/_release_asset_catalog.json` 中 `assets-v1` 固定条目。缺失的 FSL 模板可在符合使用条款时从条目的 `upstream_url` 获取。SynthStrip 使用 `synthstrip.1.pt`。准备阶段对 4 个模板和权重核对大小及 SHA-256，不下载或复制原软件。

| 输入 | 用法 |
| --- | --- |
| `FNIT_STANDARD_DIR` | 四个模板的目录，含 FMRIB58_FA_1mm、FMRIB58_FA-skeleton_1mm、MNI152_T1_1mm_brain、FSL_HCP1065_tensor_1mm，均为 .nii.gz |
| `FNIT_SYNTHSTRIP_WEIGHTS` | 标准 SynthStrip 权重绝对路径 |
| `FNIT_GPU_INDEX` | H200 物理编号，脚本使用协作锁并等待两次空闲采样 |
| `FNIT_AMICO_PYTHON` | 安装 dmri-amico 2.0.3 的独立解释器绝对路径 |
| `FSLDIR` | 原版组件的本地安装根目录，含 bin 与 etc/flirtsch/b02b0.cnf |
| `FREESURFER_HOME` 和 `FS_LICENSE` | 仅 CPU 子 shell 使用本地已授权环境 |
| `ROOT`、`CASE` | 绝对运行根目录及 1 至 10 的清单序号。每个待执行步骤均要求新输出目录。运行目录及模板路径避免空格。 |

## 按步调用

```bash
# 从 FNIT 仓库根目录执行。下列路径换成本地资源。
driver=/path/to/pipeline117/run117.sh
benchmark_root=$(mktemp -d)
export FNIT_STANDARD_DIR=/path/to/standard
export FNIT_SYNTHSTRIP_WEIGHTS=/path/to/synthstrip.1.pt
export FNIT_GPU_INDEX=0
case_index=1

# 取固定清单该例的 20 个 BIDS 文件并核验，保存真实采集强度和原梯度。
bash "$driver" prepare "$benchmark_root" "$case_index"

# 在 FNIT 环境下分别从原始输入运行两次。
bash "$driver" gpu-tbss "$benchmark_root" "$case_index"
bash "$driver" gpu-mmorf "$benchmark_root" "$case_index"

# 独立 CPU 子 shell，预先配置 FSLDIR、FNIT_AMICO_PYTHON 和本地 FreeSurfer 环境。
(
  source /path/to/local-reference.env
  bash "$driver" cpu-tbss "$benchmark_root" "$case_index"
  bash "$driver" cpu-mmorf "$benchmark_root" "$case_index"
)

# 两个分支均完成，再核验影像网格、数值、计时与输入绑定。
bash "$driver" verify "$benchmark_root" "$case_index"
```

Python 可通过 `subprocess.run(["bash", driver, stage, benchmark_root, str(case_index)], check=True)` 启动同一阶段。阶段可独立调度，CPU MMORF 需要该例原版 CPU 生成的 `native_ready.json`，可与原版 TBSS 配准并行。首次应先复核 case01 两个分支的配对，再按同一协议处理 2 至 10。文件有部分结果时使用新目录重试，以保留失败记录。

## 审计与口径

- `input/caseXX/raw` 保留 AP 和 PA 影像、梯度、b 值和侧车元数据。`input_manifest.json` 保存来源、原始采集哈希和空间参数。原版与 FNIT 独立从 raw 选择 b0、运行默认 TOPUP、SynthStrip、EDDY 八轮（10、8、4、2、0、0、0、0 mm，种子 12345），使用各自旋转梯度完成张量和 NODDI 估计。52 帧双壳单函数结果不参与。
- 每次进程的 `start_end_s.txt` 记录从解释器启动前至输出门检验和报告保存后的时间。FNIT 的 `report.json` 同时给出 CUDA 同步的 API 时间、分步事件、峰值内存及 20 GB 上限。父子级阶段不可重复求和。CPU 用 8 核，FNIT 用 4 个宿主线程，运行时间受共享节点负载影响。
- `check-tbss-XX.json` 比较 9 张 native、9 张标准空间、9 张骨架图。TBSS 加速比采用同机独立 CPU 与 H200 两次完整命令墙钟之比。MMORF 分支复用**同一原版 CPU** 的 9 张 native 图和张量，`check-mmorf-XX.json` 比较 9 张 native 和 9 张标准空间图。单独给出 CPU 配准命令时长，不将共享前段拼接为独立 MMORF 全程加速比。
- 逐图验证 shape、affine 和有限值，以原版脑掩膜和固定模板为主要 ROI，对照影像、掩膜、旋转梯度和变换。共同支持域只作补充。通过门检验仅表示输入配对且可计算数值指标。真实误差见各指标，不能据此宣称全部数值等价。
- 原始参数与引用见仓库 `validation/dmri_pipeline/public10_20261002/{README,PROTOCOL,DATASET}.md`。CPU 适配在独立验证路径完成，原版命令随每次运行保留于本地，原 FSL、FreeSurfer、AMICO 只在 CPU 对照使用。
