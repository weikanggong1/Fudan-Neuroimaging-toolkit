# ds000114 的连续体积与表面对照

[十人验收、阶段时钟、逐人质控及 21 个结构的数值对照](README.md)

每人从同一次 `ses-test` 的原始 T1w、184 帧任务 BOLD、JSON 和既有 FreeSurfer 表面出发。FNIT 与官方 fMRIPrep 各自生成体积和 CIFTI。两端均排除既往解剖重建时间。既有的[分步骤表面对照](../surface_reference.md)共享预处理体积，只解释投影阶段。

```mermaid
flowchart LR
    A["原始 BIDS 与同人既有解剖"] --> B["FNIT 连续入口"]
    A --> C["fMRIPrep 25.2.4 单人命令"]
    B --> D["嵌套体积处理"]
    D --> E["MSMSulc 与 Workbench 投影"]
    D --> F["固定 2 mm 模板掩膜比对"]
    C --> F
    C --> G["91k 脑模型逐点比对"]
    E --> G
```

## 数据、版本和入口

- 公开数据集 [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114) 的 `sub-01` 至 `sub-10`，任务 `fingerfootlips`，TR 为 2.5 秒。原始图像保留全部 184 帧。比较 `preproc`，不比较去噪后的 `clean`。两端均关闭切片时间校正。
- 候选冻结在 `aea578c4ca101acc8b760c424dc2e8d07432b7c3`。入口 [current_fmri.py](current_fmri.py) 校验对应的 Python 源码树、模型、模板、Workbench 和 FastPD 扩展哈希。一次调用 `FNIT_fMRISurface_pipeline`，其中 `auto_volume=True`、`recon_all_backend="provided"`、`signal="preproc"`。结果须确认体积初始状态为缺失、恰好一次体积调用、解剖命令列表为空。输出目录必须全新。显存上限为 20,000,000,000 字节，记录 PyTorch 的最大已分配值。
- 体积注册走 `fnirt` 后端，ICA 成分数为 10，关闭跨次解剖复用。表面使用已有的四级脑沟配置和 `msmsulc_qc_policy="report"`。出现翻面时保留样本和左右半球计数，不自动修复或挑选样本。
- 这是单 H200 TF32 与 CPU Workbench 混合运行。每人新建一个 Python 进程，两个主机线程，左右半球并行。源码中 [几何准备](../../../../src/fnit/fmri/surface_prepare.py)进行球面投射、填孔与去岛，[面积表面](../../../../src/fnit/fmri/surface_pipeline.py)使用表面重采样，[投影](../../../../src/fnit/fmri/surface_fmriprep.py)调用 `-volume-to-surface-mapping`、`-metric-dilate`、`-metric-mask`、`-metric-resample`。每侧的 ribbon、扩张、原生掩膜、重采样和图谱掩膜都有阶段时间。审计钩子记录程序名，具体选项见冻结源码。两侧并行时间有重叠。

## 运行候选

`ROOT` 指向已准备好的基准目录。公开脚本使用本次复测的目录布局。请将 Python 解释器及项目依赖放在当前环境，将 `FNIT_CHECKOUT` 设为冻结仓库根目录。运行机应使用 Linux、Python 3.11 以上及带 CUDA 的项目环境。

| 相对路径 | 内容 |
| --- | --- |
| `data/standard_v1/sub-XX/ses-test` | `anat` 下 T1w、`func` 下同一个 BOLD 与 JSON |
| `runs/expanded_1213/surfaces/sub-XX` | `mri/orig.mgz`、`mri/orig/001.mgz` 和左右半球各 7 份表面文件 |
| `runs/expanded_1213/hcp`、`runs/expanded_1213/tpl` | HCP 表面资源、MNI152NLin6Asym 2 mm 模板与固定脑掩膜 |
| `assets/standard_v1/synthstrip.1.pt`、`workspaces/expanded_1213/wb/bin/wb_command` | 经校验的权重和 Workbench 程序 |
| `runs/expanded_1213/volume/sub-XX/candidate.json`、`runs/msmref2301/v2/surface/sub-XX/reference.json` | 已完成分项评估的输入哈希，供连续复测核对数据来源。未读取其体积作为候选输入 |
| `runs/finish2226/fmri/sequenceN/sub-XX` | 环境、体积和联合计时、候选回执、衍生图像 |
| `logs/finish2226/fmri` | 单人退出码、标准输出、进程墙钟日志 |

在本目录执行。下例的 GPU 号及 CPU 亲和性由运行者按实际分配填写。`--preflight-only` 只核对源码、资源与输入。脚本依次接收基准根目录、批次标识、受试者、物理 GPU 号、两个 CPU 核号。单人复测用空白基准输出区，已有结果会阻止重复启动。

```bash
export PYTHONPATH="$FNIT_CHECKOUT/src:$FNIT_CHECKOUT${PYTHONPATH:+:$PYTHONPATH}"
python -B -P current_fmri.py --root "$ROOT" --subject sub-01 \
  --out "$ROOT/runs/finish2226/fmri/sequence2" --preflight-only
bash run_candidate.sh "$ROOT" sequence2 sub-01 "$GPU_INDEX" "$CPU_PAIR"
```

新版 FNIT 使用自有二值求解器。复测新版时，向 `current_fmri.py` 同时传入 `--revision`、`--source-sha256` 和 `--extension-sha256`，分别指定被测提交、按文件名排序的运行时 Python 源码树摘要和当前环境编译的 FNIT 融合扩展摘要。未指定三项时仅接受本页记录的历史版本。

本次记录的首例在 `sequence2`，其余九例在 `sequence3`。两批的 Python 驱动和参数完全一致。调度在等待空闲卡时切换，未重跑已完成的正式样本。更早的 `sequence1` 因计时脚本读取了错误的 QC 字段而退出，保留失败记录，排除在配对之外。公开单人脚本复现同一计时边界。

## 官方对照

官方参考镜像为 `nipreps/fmriprep:25.2.4`，在隔离环境内使用同人已有完整重建，必须传入 `--fs-no-resume`。官方关键参数为 `--fs-subjects-dir`、`--ignore slicetiming fieldmaps`、`--output-spaces T1w MNI152NLin6Asym:res-2`、`--cifti-output 91k`。原始输入、几何、运行参数和许可均留在运行环境。参考端只进行单次联合命令计时。

首次参考 `ref01` 的 PRoot 进程返回 0，但日志报告 Atropos 和两个 MSMSulc 节点失败，留下 3 份崩溃文件。回执的两份 BOLD 相关文件都是参考帧，缺少三份正式时序。保留该次记录，排除其时间和输出。第 1 人改为全新工作目录的完整重试 `ref01b`，继续使用原有的同人重建和相同参数。第 2 至 10 人仍使用 `ref02` 到 `ref10`。

参考验收同时检查以下条件。单例评分与批量队列都从原始文件重新判定。

1. 原始退出码为 0，受试者、镜像、固定参数与本次指定批次相符。
2. 日志中存在 `fMRIPrep finished successfully!`，且没有 `ERROR`、节点出错、`Saving crash info` 或工作流失败标记。[官方 25.2.4 入口](https://github.com/nipreps/fmriprep/blob/25.2.4/fmriprep/cli/run.py#L137-L160)在工作流无异常返回后写入成功标记。运行目录中不能有崩溃文件。
3. 同一次任务的 MNI、T1w、fsLR 91k 时序文件各有且仅有一个，位于指定输出目录。每份大小超过 100,000 字节，与原回执逐项一致。NIfTI 头必须显示 184 帧和 TR 2.5 秒，MNI 网格为 91 × 109 × 91。CIFTI 头必须为 184 × 91,282，文件至少容纳头部和全部样本。随后评分器还会读取实际信号、核对时间轴及物理坐标。

公开复测脚本在 `receipt.json` 中分别记录原始 `returncode` 和 `acceptance`。日志旁的 `.exit` 保留原始返回码，`.accepted` 为 1 表示验收通过。进程返回 0 但验收失败时，复测脚本退出 12。现有现场回执无需改写。汇总中 `reference_raw_zero` 仅计原始 0 退出，`counts.reference_ok` 仅计通过验收者，`reference_rejected` 列出当前清单中未通过的参考编号。重试前的失败批次不在正式清单中。

参考目录为 `runs/finish2226/fprep/refXX`。其中 `checked.json` 的 `t1_sha256`、`bold_sha256`、`json_sha256`、`surface_hashes` 必须与 `running.json` 及 `receipt.json` 的 `inputs` 一致。启动回执含 `subject`、`image`、`command`、`node`，完成回执含 `subject`、`returncode`、`elapsed_s`。参考衍生图像位于 `out/sub-XX/ses-test/func`。两端的三份 BIDS 文件和 16 份解剖输入逐项校验 SHA-256。评分开始和结束时复核回执及图像哈希。

### 单人复测

[official_reference.py](official_reference.py) 只用于独立参考。该脚本整理自本次运行的准备、启动与容器脚本，已离线核对十人的 32 项命令参数与 18 个容器环境变量。现有测量由现场脚本产生。请在受信任、已具备使用许可的 Linux 环境中运行。需要 PRoot、`nice`、`taskset`、Python 3.11 以上和预备好的离线资源。PRoot 用于路径映射，不提供安全隔离。

| 环境变量 | 使用的绝对路径 |
| --- | --- |
| `FMRIPREP_ROOTFS` | 来自固定镜像并已独立核验的解包目录，直接包含 `app`、`opt` 等子目录。必须预先禁用镜像中的 `opt/freesurfer/bin/recon-all` 执行权限。脚本发现其可执行时立即退出 |
| `FMRIPREP_OCI` | 同版本的原始 `manifest.json` 和 `config.json` 所在目录。清单 SHA-256 为 `37ca2547caba3aa0b7c01434bc7924a7497e097deb9da6de041cd990abc6b475`，配置的大小和 SHA-256 按清单核验。此检查没有对解包后所有文件重新验签 |
| `FMRIPREP_PROOT`、`FMRIPREP_PROOT_LIB` | PRoot 可执行文件与可选的动态库目录 |
| `TEMPLATEFLOW_HOME` | 已核验的离线 TemplateFlow 缓存。关闭自动更新与 DataLad |
| `FMRIPREP_SUBJECTS_DIR` | 已有同人完整重建的上一级目录，含 `sub-XX/{mri,surf,label,stats}`。原有 `sub-XX/verified.json` 的 `input_sha256` 须与 BIDS T1w 相同。各人可分属不同目录 |
| `FS_LICENSE` | 当前用户有权使用的现有 FreeSurfer 许可文件。只映射这一文件到参考环境，脚本不复制许可内容 |

先设置上述变量，按实际资源分配填入 `REFERENCE_CORES`，例如 `0-5`。独立参考的 `--root`、`--subject` 与候选对应，`--reference` 为全新目录标签，`--cores` 是 CPU 亲和性列表。每人固定 6 个进程、4 个 OpenMP 线程、内存参数 24,000 MB，随机种子为 1234。运行前从已验证的原始文件准备单人 BIDS 和重建副本，将灰质中面补入副本，并核对 16 个哈希。正式命令在副本上读取数据。准备和检查时间单列于主命令之外。

```bash
python -B official_reference.py --root "$ROOT" --subject sub-01 \
  --reference ref01b --cores "$REFERENCE_CORES"
```

容器中实际的 fMRIPrep 参数如下。仅供核对，所有路径均为容器内路径。

```bash
fmriprep /data /out participant --participant-label 01 \
  --fs-no-resume --fs-subjects-dir /fs --fs-license-file /private/license.txt \
  --skip_bids_validation --notrack --ignore slicetiming fieldmaps \
  --output-spaces T1w MNI152NLin6Asym:res-2 --cifti-output 91k \
  --nprocs 6 --omp-nthreads 4 --mem 24000 --random-seed 1234 --skull-strip-fixed-seed -w /work
```

## 配对评分

[pairs.json](pairs.json) 明确列出每个人对应的候选批次和参考目录。重试采用新标签，人工核对后只更新对应映射。评分不搜索最新目录。单例用 `--subject`、`--sequence`、`--reference` 选择，`--out` 写全新 JSON。队列的 `--manifest` 指定映射，`--output` 指定汇总目录。默认只读取一次，`--wait-hours` 可指定 0 到 96 小时，每分钟检查新回执。全部完成时返回 0，超时、手动停止或单次读取仍缺结果时返回 2。评分只读衍生图像，不调度预处理。

```bash
python pair_fmri.py --root "$ROOT" --subject sub-01 --sequence sequence2 \
  --reference ref01b --out "$ROOT/runs/finish2226/fmri/single/sub-01.json"
python score_queue.py --root "$ROOT" --manifest pairs.json \
  --output "$ROOT/runs/finish2226/fmri/score1" --wait-hours 48
```

## 如何解释结果

- `status.json` 的 `counts` 分开列出候选成功、参考验收通过和已配对人数。`candidate_medians` 仅统计成功候选，`paired_medians` 仅统计成功配对。`subjects.csv` 保留全部十个名额、原始参考退出码、验收状态、单人时钟、半球质控和分数。`structures.csv` 为每个已配对样本的 21 组脑结构。`sequenceN/refXX/paired.json` 含逐项哈希、计时和误差。
- `fnit_volume_api_s` 为嵌套体积 API，`fnit_joint_api_s` 包含这一次体积处理和后续表面处理。二者由 CUDA 同步围住。`fnit_process_s` 另计整个 Python 进程，含导入、输入核对与输出审计。`reference_joint_s` 为官方单次联合命令墙钟。两端主机和计时范围有差异，分别列秒数。没有官方独立体积时钟。
- MNI 主指标在 228,483 个固定模板脑体素上计算。另列官方 BOLD 脑掩膜结果。T1w 只在原生网格一致且不超过 50 万个体素时附加全网格得分。不同网格不做额外插值。CIFTI 要求 184 × 91,282，时间轴起点、步长、表面顶点及体积位置一致。将 59,412 个皮层顶点、31,870 个体积位置和各脑结构分开汇总。
- 每个位置跨帧求 Pearson 相关，再在每人内部求均值。恒定序列令相关未定义，单列数量。NRMSE 为全部逐帧误差的均方根除以参考信号均方根，保留全零位置。最终取逐人中位数。软件一致性结果不代表医学有效性。

## 导出复核结果

[export_scores.py](export_scores.py) 从指定评分目录加载状态、逐人汇总、配对回执和结构表，交叉核对时间、输入与程序版本、参考验收、21 组结构的点数和相关、误差、全零信号及左右翻面计数。导出只保留公开编号和核准字段，不写主机名、路径、日志或许可。跨主机只列绝对耗时。

```bash
# 校验当前快照，不写文件。
python export_scores.py --scores "$ROOT/runs/finish2226/fmri/score1" --manifest pairs.json
# 只有 10/10 完整配对且没有任何错误才能生成终版。指定一个全新输出目录。
python export_scores.py --scores "$ROOT/runs/finish2226/fmri/score1" --manifest pairs.json --output "$EXPORT_DIR"
```

终版包含 `summary.json`、`subjects.csv`、`structures.csv` 和 `structure_summary.csv`。如需阶段结果，另加 `--preview`，文件名均带 `preview_` 且 `final` 为假。尚无配对时只有预览汇总和逐人进度表。

参考实现见 [fMRIPrep](https://github.com/nipreps/fmriprep/tree/25.2.4) 和 [Connectome Workbench](https://github.com/Washington-University/workbench)。方法详见 [Esteban 等，Nature Methods，2019](https://doi.org/10.1038/s41592-018-0235-4)。
