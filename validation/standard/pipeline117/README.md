# dMRIPipeline 三壳 117 帧配对复测

[OpenNeuro ds003138 v1.0.1](https://openneuro.org/datasets/ds003138/versions/1.0.1) 固定清单的 10 人，每人取 ses-1 的 3 套 AP 方向多壳扩散、第一壳反向 PA b0 和同次 T1w。保留全部 120 × 120 × 68 × 117 个 AP 体素和采样点，包括 3 帧 b0、20 帧 b1000、30 帧 b2000、64 帧 b3000。三壳回波时间有差异，结果用于软件数值对照。

```mermaid
flowchart TD
  A[固定 AP、PA 和 T1w] --> B[FNIT H200 两次独立从 raw 开始]
  A --> C[独立原软件]
  B --> D[TBSS 共 27 张图]
  B --> E[MMORF 共 18 张图]
  C --> F[b0 选择、TOPUP、GPU SynthStrip、GPU EDDY、DTIFIT、AMICO]
  F --> G[FLIRT、FNIRT、九图配准和骨架掩膜]
  F --> H[共享原版 native、T1 SynthStrip、FLIRT、GPU MMORF、九图配准]
  D --> I[TBSS 端到端速度和精度]
  G --> I
  E --> J[MMORF 全图精度和配准时间]
  H --> J
```

## 官方 GPU 参考

2026-12-13 起，用原版 CUDA 组件重新处理每个人的原始数据。原版两支共享 EDDY 之后的原生空间输入。仅用 `mmorf_cuda`，避免通用包装器在缺少 CUDA 时改用 CPU。显卡、动态库、二进制、输入摘要或 GPU 进程证据有误时，停止该例并单独记为未通过。脚本在各次运行目录从固定 SHA-256 的 20261002 验证脚本生成两个独立驱动。FNIT 自身不依赖这些原软件。

- 原版 EDDY 使用 FSL 2602.0 的 `eddy_cuda diffusion` 和默认 1 个主机线程。两次 SynthStrip 均通过有 CUDA 支持的 Python 执行原版 FreeSurfer 8.2.0 脚本 `mri_synthstrip -g`，分别处理 b0 和 T1。TOPUP、DTIFIT、AMICO、FLIRT、FNIRT 及 applywarp 等步骤仍独立在 CPU 上运行。
- 原版 MMORF 1.0.1 运行 `mmorf_cuda --config single_T1_tensor.ini`。保留[多模态原配置](https://git.fmrib.ox.ac.uk/fsl/MMORF/-/blob/362d89429cce520c919c84d65fb3391e865cb28d/README.md#L633-679)停用掩膜及偏置输出的五个 `NULL`。使用五级 LM/MM，与[独立五级 SCG 对照](../../mmorf/README.md)分开。现场实测的结果以对应输入和同一版代码的完整接收记录为准。

## 2026-12-14 EDDY 单步复核

[固定各人 TOPUP 和脑掩膜的分步对照](../../eddy/topup117/README.md)包括第 7 人异常的复现和修复，未替换以下冻结整链的任何一项结果。

## 2026-12-13 冻结版本的十人配对

[逐人脱敏结果](h200_117_frozen.json)对应 [9b02ad2e](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/9b02ad2e7d57610184c848161c4829ff5498cce3) 的 FNIT 源码。逐份比对 20 个候选报告，684 个 Python 文件的摘要与该提交一致。每人各跑一个 TBSS 和一个 MMORF 分支。原版的 b0、T1 SynthStrip、EDDY 和 MMORF 均有对应 H200 进程采样。TBSS 每人 27 对图、MMORF 每人 18 对图均通过网格和有限值核查。原生空间图在两支中重复出现。保留全部样本，包含下述低相关案例。

| 范围 | 人数 | 原版秒 | FNIT 秒 | 逐人耗时比 | 标准空间九图平均 r | FA MAE |
|---|---:|---:|---:|---:|---:|---:|
| TBSS 原始输入至骨架图 | 10 | 4093.649 | 275.480 | 15.60× | 0.979755 | 0.014272 |
| MMORF 配准与九图传播 | 10 | 675.205 | 56.873 | 12.11× | 0.907586 | 0.033820 |

表中每列各自取十人中位数。时间比分别按人计算。原版计时扣除 GPU 排队，保留 CPU 步骤。MMORF 复用原版的原生空间结果，表中该行按配准报告中的处理时间及 FNIT 对应阶段计时，涵盖准备、配准和传播。官方 CUDA 求解器本身中位用时为 582.163 秒。此行的图像精度同时受到上游差异影响，不能从中分离配准算法本身的误差。十人的平均位移差中位数为 0.8066 mm，位移差第 95 百分位的中位数为 1.9672 mm，Jacobian 相关系数中位数为 0.923941。两端非正 Jacobian 比例均为零。

先在每人的固定参考区域内逐图计算 Pearson 相关，再取九图算术平均。TBSS 骨架九图平均 r 的中位数为 0.970145。原生空间 EDDY 相关系数的中位数为 0.998558，最低为第 7 人的 0.655149。第 2、8 人原版 AP 参考帧为 21，冻结候选为 0。后续[选帧修复与两例下游复验](../../topup/b0_h200.md)单独记录。此表不含修复后的全流程重跑。

## 准备

参考端需要独立安装 [FSL CUDA 组件](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/mmorf.html)、FreeSurfer 和 Python AMICO 2.0.3。安装包和参数见[设备选择](../GPU_REFERENCE.md)。`build_reference.py` 固定 CUDA 二进制和 topup 2203.5、fdt 2603.0、fnirt 2203.2、flirt 2111.4 的散列。

准备好本地已获许可的 FSL、FreeSurfer 及独立 AMICO 环境。仅在 参考子 shell 激活 FreeSurfer，保持有效的本地授权，勿把授权内容写入脚本、日志或结果包。检查项目 `src/fnit/_release_asset_catalog.json` 中 `assets-v1` 固定条目。缺失的 FSL 模板可在符合使用条款时从条目的 `upstream_url` 获取。SynthStrip 使用 `synthstrip.1.pt`。准备阶段对 4 个模板和权重核对大小及 SHA-256，不下载或复制原软件。

| 输入 | 用法 |
| --- | --- |
| `FNIT_STANDARD_DIR` | 四个模板的目录，含 FMRIB58_FA_1mm、FMRIB58_FA-skeleton_1mm、MNI152_T1_1mm_brain、FSL_HCP1065_tensor_1mm，均为 .nii.gz |
| `FNIT_SYNTHSTRIP_WEIGHTS` | 标准 SynthStrip 权重绝对路径 |
| `FNIT_GPU_INDEX` | H200 物理编号，脚本使用协作锁并等待两次空闲采样 |
| `FNIT_AMICO_PYTHON` | 安装 dmri-amico 2.0.3 的独立解释器绝对路径 |
| `FSLDIR` | 原版组件的本地安装根目录，含 bin 与 etc/flirtsch/b02b0.cnf |
| `FREESURFER_HOME` 和 `FS_LICENSE` | 仅独立参考子 shell 使用本地已授权环境 |
| `FNIT_EDDY_CUDA`、`FNIT_MMORF_CUDA` | 两个官方 CUDA 程序的绝对路径 |
| `FNIT_FSL_GPU_LIBS` | FSL CUDA 动态库目录，多个目录用冒号分隔 |
| `FNIT_FS_GPU_PYTHON` | 可加载 CUDA PyTorch 和 surfa 的 Python 绝对路径 |
| `FNIT_FS_GPU_PATH` | 仅为原版 SynthStrip 追加的包目录。解释器已有所需依赖时可以留空 |
| `ROOT`、`CASE` | 绝对运行根目录及 1 至 10 的清单序号。每个待执行步骤均要求新输出目录。运行目录及模板路径避免空格。 |

## 按步调用

```bash
# 从 FNIT 仓库根目录执行。下列路径换成本地资源。
driver="$PWD/validation/standard/pipeline117/run117.sh"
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

# 独立参考子 shell，预先配置 FSLDIR、FNIT_AMICO_PYTHON 和本地 FreeSurfer 环境。
(
  source /path/to/local-reference.env
  export FNIT_EDDY_CUDA="$FSLDIR/bin/eddy_cuda"
  export FNIT_MMORF_CUDA="$FSLDIR/bin/mmorf_cuda"
  export FNIT_FSL_GPU_LIBS="$FSLDIR/lib"
  export FNIT_FS_GPU_PYTHON=/path/to/cuda/python
  bash "$driver" ref-tbss "$benchmark_root" "$case_index"
  bash "$driver" ref-mmorf "$benchmark_root" "$case_index"
)

# 两个分支均完成，再核验影像网格、数值、计时与输入绑定。
bash "$driver" verify "$benchmark_root" "$case_index"
```

Python 可通过 `subprocess.run(["bash", driver, stage, benchmark_root, str(case_index)], check=True)` 启动同一阶段。阶段可独立调度，`ref-mmorf` 需要该例 `ref-tbss` 生成的 `native_ready.json`，可与原版 TBSS 配准并行。首次应先复核 case01 两个分支的配对，再按同一协议处理 2 至 10。文件有部分结果时使用新目录重试，以保留失败记录。

## 审计与口径

- `input/caseXX/raw` 保留 AP 和 PA 影像、梯度、b 值和侧车元数据。`input_manifest.json` 保存来源、原始采集哈希和空间参数。原版与 FNIT 独立从 raw 选择 b0、运行默认 TOPUP、SynthStrip、EDDY 八轮（10、8、4、2、0、0、0、0 mm，种子 12345），使用各自旋转梯度完成张量和 NODDI 估计。52 帧双壳单函数结果不参与。
- 每次进程的 `start_end_s.txt` 记录从解释器启动前至输出门检验和报告保存后的时间。FNIT 的 `report.json` 同时给出 CUDA 同步的 API 时间、分步事件、峰值内存及 20 GB 上限。父子级阶段不可重复求和。多数 CPU 步骤用 8 核，FNIT 用 4 个宿主线程，运行时间受共享节点负载影响。
- `check-tbss-XX.json` 比较 9 张 native、9 张标准空间、9 张骨架图。TBSS 耗时比取原版混合流程实耗（完整墙钟扣除 GPU 排队）除以 FNIT 耗时。MMORF 分支复用同一原版流程的 9 张 native 图和张量，`check-mmorf-XX.json` 比较 9 张 native 和 9 张标准空间图。单独给出 `official_mmorf_gpu_s` 和包含准备、配准与重采样的 `mixed_registration_command_s`，等卡时间单列，不将共享前段拼接为独立 MMORF 全程加速比。
- 逐图验证 shape、affine 和有限值，以原版脑掩膜和固定模板为主要 ROI，对照影像、掩膜、旋转梯度和变换。共同支持域只作补充。通过门检验仅表示输入配对且可计算数值指标。真实误差见各指标，不能据此宣称全部数值等价。
- 原始参数与引用见仓库 `validation/dmri_pipeline/public10_20261002/{README,PROTOCOL,DATASET}.md`。原版适配在独立验证路径完成，原版命令随每次运行保留于本地，原 FSL、FreeSurfer、AMICO 只在独立原版对照使用。
