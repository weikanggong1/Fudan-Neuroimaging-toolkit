# 主队列之外的 16 项评估

[标准队列](README.md)的 10 人均有原始 T1w、单壳 DWI 和任务态 BOLD。下列接口还需要其他采集、派生数据、模板或独立原软件流程。初版另有 1 人用于 3 项扩散测试，单独报告。其余 10 项个体分析或流程、3 项群体分析的初版记录保留在[覆盖清单](coverage.csv)。后续复测按[标准基准首页](README.md)列出的版本和人数分别报告。

| 入口 | 数据单位 | 如何使用 |
| --- | --- | --- |
| [补充扩散](advanced_dwi.md) | 1 人的独立多壳采集 | `run --extras` 选择 TOPUP、EDDY、NODDI |
| [个体分析与流程](#个体分析与流程) | 标准队列中的一人及其另备资源 | `run --data ... --recipes ...` 加载本地配方 |
| [群体分析](extra_group.md) | 完整队列及固定被试顺序 | `extra_group --config` 每个配置运行一次 |

## 补充扩散

从仓库根目录执行，沿用[标准环境](README.md#1-准备数据)。`EXTRA` 指向单次采集目录，目录名用作结果中的受试者标识。省略 `--function` 会执行以下三项。此模式不同时传入 `--data`、`--subject` 或 `--recipes`。

```bash
python -m validation.standard.run --extras "$EXTRA" --out "$OUT/extra-dwi" \
  --function FNIT_topup FNIT_eddy FNIT_noddi --device cuda:0
```

| 接口与原软件调用 | 两端共享的输入及参数 | 评分范围 |
| --- | --- | --- |
| [FNIT_topup · FSL topup](../../docs/topup/README.md#4-原软件调用) | `b0_pair.nii` 的两帧相位编码方向相反。`acqparams.txt` 两行依次给出三轴方向和总读出时间（秒）。9 个分辨率层级各最多优化 2 次 | 场图（Hz）和校正 b0 图的连续误差。运动表前三列平移用 mm，后三列旋转用弧度 |
| [FNIT_eddy · eddy_cpu diffusion](../../docs/eddy/README.md#4-原软件调用) | `dwi.nii`、同网格 `mask.nii`、`bval`、3×N 的 `bvec`、采集参数表及每帧从 1 开始的行号 `index.txt`。两轮迭代，平滑 4、0 mm，种子 12345 | 掩膜内校正 DWI 与旋转后梯度矩阵。该配置没有串接前一项的场图 |
| [FNIT_noddi · AMICO 2.0.3](../../docs/amico_noddi/README.md#4-原软件调用) | 已校正的 `corrected.nii`、`corrected.bvec`、`bval` 和 `mask.nii`。至少两个非零壳，原版核用 500 方向、球谐阶数 12 | 掩膜内 NDI、ODI、FWF 和拟合 RMSE 图逐项比较。拟合 RMSE 图与两软件间的 RMSE 是不同量 |

三项使用[各自固定的配对参数](advanced_dwi.py)。单例结果不并入主队列，也不能代替扩散全流程计时。

## 个体分析与流程

下表链接指向各功能页的原软件调用。原软件仅在独立验证环境运行。对同一被试，先固定访视、网格、输入和命令选项。复用已有重建或校正数据时，应注明从哪一步开始计时。

| 接口 | 需补充的输入与关键参数 | 原软件及待测指标 |
| --- | --- | --- |
| [FNIT_convert_space](../../docs/space_conversion/README.md#4-原软件调用) | 已配准的 MNI 标量图或左右半球顶点文件。指定源空间、目标空间、标量或标签模式，备齐 CBIG 映射、球面及顶点面积 | CBIG Registration Fusion 或 Workbench `-metric-resample`。按方向和半球分别比较标量误差或标签 Dice |
| [FNIT_fs_segment_subregions](../../docs/subregions/README.md#4-原软件调用) | 同一 T1w、亚区图谱和独立 FreeSurfer 重建。固定输入阶段可用 `norm.mgz`、`aseg.mgz`、`wmparc.mgz` | `segment_subregions` 的 brainstem、thalamus、hippo-amygdala 三次调用。统一分辨率和标签编码后逐区算 Dice，单列左右侧 |
| [FNIT_recon_all](../../docs/recon_all/README.md#4-原软件调用) | 原始 T1w、模型与图谱根目录（`--weights-dir`）、四项网格资源目录（`--assets-dir`）和空输出目录。默认使用 CUDA 网格流程，记录 `--device` 和 `--threads`。详见[单例审计](expanded/mesh_default/README.md) | `recon-all -all`。核对分割 Dice、皮层厚度误差、表面完整性和区域统计。只比较分割图无法验证整个重建 |
| [FNIT_fslvbm](../../docs/fast_vbm/README.md#4-原软件调用) | T1w、灰质模板及对应掩膜，固定脑提取方式和配准后端。FSL 对照选 `fnirt`，FAST 组织分割采用原序扫描 | `fast`、`fsl_reg -fnirt`、`fslmaths -mul`。分开比较组织概率、Jacobian 和调制灰质图 |
| [FNIT_fMRIVolume_pipeline](../../docs/fmri/README.md#4-原软件调用) | 同次 BIDS T1w 和 BOLD、目标 MNI 模板，锁定 session、run、切片时序、场图处理和去噪步骤 | fMRIPrep 的 `MNI152NLin6Asym:res-2` 预处理输出与同阶段时序比较。FEAT 或 ICA-AROMA 去噪另做匹配 |
| [FNIT_fMRISurface_pipeline](../../docs/fmri/surface.md#4-原软件调用) | 补充白质面、软脑膜面、配准球及 fsLR32k 资源。已有重建缺少中层面时，传入同一网格的 `--middle-surfaces LH RH`。注明重建与体积预处理是现场生成还是预先提供 | fMRIPrep `--cifti-output 91k`，固定输入可对照 Workbench 的皮层采样与重采样。按半球比较时序，核对 CIFTI 脑区轴和时间轴 |
| [FNIT_newmsm](../../docs/msm/README.md#4-原软件调用) | `--inputs-json` 按 L、R 给出被试球面、目标球面和特征。分别固定 `msmsulc` 或 [MSMAll](../../docs/msm/msmall.md) 配置 | `newmsm --inmesh ... --refmesh ...`。逐顶点比较配准坐标和特征，另核对折叠。固定 newMSM 与旧版 MSM 的初始化代价函数不同 |
| [FNIT_mshbm](../../docs/mshbm/README.md#4-原软件调用) | 同一人的 fsLR32k 时序、逐节保留帧掩膜和 HCP_40 先验。单段拆半需两端一致。空间与邻域权重示例为 `w=200`、`c=50` | CBIG `CBIG_MSHBM_parcellation_single_subject`。核对有效顶点标签、逐网络 Dice 和连接矩阵 |
| [FNIT_dMRIPipeline](../../docs/dmri_pipeline/README.md#4-原软件调用) | 原始正反相位编码多壳数据、梯度和采集元数据。TBSS 需 FA 模板和骨架，MMORF 另需 T1w 和张量模板 | 独立运行 TOPUP、脑提取、EDDY、DTIFIT、AMICO 和相应配准。比较原生与标准空间参数图，TBSS 另核对骨架。两端各自生成校正结果 |
| [FNIT_UKBconnectomePipeline](../../docs/connectome/README.md#4-原软件调用) | 同人多壳 DWI 和 T1w、分割、图谱及节点顺序。固定 ACT、种子数、随机种子和追踪线程 | MRtrix3 `dwi2response` 至 `tckgen`、`tcksift2` 和 `tck2connectome`。比较有效轨迹数、权重和节点矩阵。单图谱对称矩阵与跨图谱矩阵分开报告 |

标准套件只在提供 `FNIT_recon_all` 配方时调度重建。参数中把空目录放在 `{out}` 下，例如 `{out}/case`。省略 `--backend` 即使用当前版本，不再传旧的阶段后端或程序目录选项。原版命令只在独立对照端运行，按实际需要设置 `--timeout`，单位为秒。目录型输出和皮层几何检查按[重建协议](../../docs/recon_all/README.md)另行核对。

### 用本地配方指定两端命令

[示例 JSON](recipe.example.json) 用已有的 `FNIT_fslmaths` 演示格式，可先用一人验证环境。它计算 BOLD 时间均值并做标准差 2 mm 的高斯平滑。以下示例只执行该函数。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export DATA=/data/fnit/ds000114
export OUT=/data/fnit/results
mkdir -p "$OUT"
cp validation/standard/recipe.example.json "$OUT/local-recipe.json"
python -m validation.standard.run --data "$DATA" --out "$OUT/recipe-test" \
  --recipes "$OUT/local-recipe.json" --subject sub-06 \
  --function FNIT_fslmaths --device cuda:0
```

将 JSON 的顶层键改成所需的[统一命令名](../../src/fnit/api_cli.py)，同步修改 `--function`。一个文件可含多个函数。配方优先于内置任务，省略 `--function` 仍会遍历全部接口。只使用可信的本地配置，命令和路径会保存在运行目录。

| 字段 | 写法和用途 |
| --- | --- |
| `scope` | 写明起点、终点和复用的中间结果。未填时记为 `custom` |
| `files` | 可选的额外输入文件映射。例如 `{"template": "/data/templates/GM.nii.gz"}` 可在两端通过 `{template}` 使用。运行前记录每个文件的 SHA-256。目录需在参数中单独指定 |
| `args` | FNIT 的参数字符串列表，省略程序名和已由统一入口补齐的子命令。先用相应命令的 `--help` 核对 |
| `reference` | 第一个字符串是原软件可执行文件，其后每个参数占一项。按参数列表直接执行，不展开管道或环境变量。多步流程可使用本地验证脚本。参考进程默认隐藏 CUDA 设备，需 GPU 原版的流程应另设独立参考环境 |
| `format` | 可选，控制参考端 `FSLOUTPUTTYPE`。例如压缩 NIfTI 使用 `NIFTI_GZ`，输出映射中的扩展名须一致 |
| `outputs` | 每个指标指定 `[FNIT相对路径, 原软件相对路径, 评分类型]`。例如 `{"aseg": ["case/mri/aseg.mgz", "case/mri/aseg.mgz", "labels"]}` 要求两端均写出该文件 |

`{out}` 在两端分别展开为当轮的 `candidate/` 和 `reference/` 绝对目录。输出映射只写相对路径。可用 `{subject}` 表示 `sub-06`，`{id}` 表示 `06`，`{data}` 和 `{device}` 表示队列根目录和计算设备。共享文件包括原图 `{raw_t1}`、`{raw_bold}`、`{raw_dwi}`，展开后的 `{t1}`、`{bold}`、`{dwi}`，以及 `{bvec}`、`{bval}`、`{b0}`、`{b0_mask}`、`{bold_mean}`、`{bold_short}`、`{bold_mask}`。运行前仍会校验该受试者的标准队列文件，附加数据应与其身份和访视匹配。

[评分器](metrics.py)支持 `image` 连续图像、`labels` 整数标签、`mask` 二值掩膜、`matrix` 纯数值空白分隔表、`field` 毫米位移场、`gifti` 同顶点顺序的数值数组、`components` 末轴成分图和 `atoms` 行向量字典。配方没有额外的掩膜参数。连续量默认比较全部元素，需限定区域时先在两端独立导出相同顺序的有效值。顶点对应、拓扑、轨迹和带表头的区域统计需另做专门检查，不能直接把混合几何数据交给 `gifti` 评分。

在每轮的 `recipe.json` 和 `record.json` 中复核配方、展开命令、额外输入哈希、`reference_s`、`fnit_s` 及逐输出指标。参考端日志见 `reference.log`。某个输出缺失或不可评分会令该轮失败。完整耗时应覆盖两端相同的计算范围。

## 群体分析

用[独立群体入口](extra_group.md)的 `--config` 提交整个队列。先用 `--binding-only` 生成输入和参数指纹，再在原软件环境中以相同被试顺序独立执行。提供含软件版本、实测秒数、输入指纹和输出哈希的 `reference` 回执后才进行配对评分。该入口不通过 `--recipes` 为每人重复拟合。

| 接口与原软件调用 | 需补充的数据和分组 | 比较终点与限制 |
| --- | --- | --- |
| [FNIT_bwas · BWAS_main.py](../../docs/bwas/README.md#4-原软件调用) | 同任务的 MNI152NLin6Asym 2 mm clean BOLD、同网格掩膜、目标和协变量表。对齐原版影像排序，固定连接阈值 `cdt` | 比较 MA 连接计数图。主队列已单独验证[个体内相关与 Fisher 变换](bwas_kernel.json)，未验证群体回归或簇推断 |
| [FNIT_bigflica · BigFLICA](../../docs/bigflica/README.md#4-原软件调用) | 多模态标准空间三维图、每模态掩膜及固定被试列表，统一成分数和 mMIGP、字典维数 | 逐行核对 ID，再匹配被试成分矩阵各列并报告绝对相关。原版 SPAMS 与 FNIT 字典实现有差异 |
| [FNIT_superbigflica · SupervisedFLICA](../../docs/superbigflica/README.md#4-原软件调用) | 另需连续目标和固定训练、验证、测试划分。仅用训练集估计标准化参数，验证集选模 | 核对 ID 和划分后比较成分，不据此评价预测性能。原始数据集的惯用手分类不能替代连续目标 |
