# HEAD 原软件对照的独立配置

此目录用于单独安装原软件后的对照验证。FNIT 生产流程不导入此目录。原始数据、权重、许可证、模板、字段字典、日志与结果均放在代码仓库以外。所有路径使用没有空格的绝对路径。

## 输入和运行

在 Linux 中设置 `REF` 为本目录的绝对路径，`HEAD_REFERENCE_ROOT` 为研究工作区，未指定时使用当前目录。设置 `SUBJECT` 和 `SESSION` 为相应的 BIDS 编号。支持有或没有 `sub-` 和 `ses-` 前缀的字母数字编号。

```bash
(cd "$REF" && sha256sum --check --quiet CODE.sha256)
python -B "$REF/pipeline.py" --subject "$SUBJECT" --session "$SESSION" --steps anat
```

默认先预检。使用 `--execute` 启动，`--steps` 接受逗号分隔的阶段名，省略时处理所有可用模态。已绑定输入、配置和源码的访视不能直接交叉续跑。更换版本、资源字典或输入后请指定新的输出目录。

| 参数 | 工作区内的默认值和含义 |
|---|---|
| `--bids` | `bids`，含数据集说明和 `sub-<participant>/ses-<visit>` 目录 |
| `--supplemental` | `supplemental`，同名访视内的补充扫描图 |
| `--tools` | `tools`，已获授权的本地软件和模板 |
| `--out` | `derivatives/head-reference`，独立对照结果 |
| `--cpus` | 32，多个阶段合用的 CPU 预算 |

全脑 T1 以 `_acq-wholebrain_T1w.nii.gz` 结尾。可选 3D TOF 以 `_acq-TOF_angio.nii.gz` 结尾，附同名 JSON。仅使用原始体数据，跳过投影和定位图。其余匹配规则及依赖检查见 `pipeline.py` 和 `worker.py`。

## QSM 单位

原软件环境需能导入同一版本的 `fnit.head_qsm.units`。把已核验的 QSM 和同名 JSON 放入 `supplemental/sub-<participant>/ses-<visit>/scanner/`，文件名以 `_QSM.nii.gz` 结尾。联影原始数据请先用 `python -m fnit.head_qsm --help` 查看 DICOM 转换参数。预检会核对图像、单位和可用的校验记录。缺图可跳过，有图却无可信单位时会提示重新转换。

JSON 的 `Units` 描述 NIfTI 头部缩放生效后的数值。ppb 输入按字节复制，明确标为 ppm 的输入乘 1,000 后以 float32 保存。转换只做一次，不改变正负方向。来源哈希和保存后的哈希分别记录在 `gre/QSM_vendor.json` 的 `SourceSHA256` 和 `OutputSHA256`。侧脑室参考值、归零图、T1 与 MNI 空间的磁化率图和区域中位数统一使用 ppb，覆盖掩膜保持二值。物理极性仍需独立核实。未标定的旧归档不会自动补写 ppb。

## 外部资源

- 主环境使用 Python、NumPy、SciPy、nibabel 和 Matplotlib。TOF 另需支持受限权重加载的 PyTorch 及 scikit-image。各分支在 worker 中预检相应命令和本地资源。
- `FSLDIR` 指向已授权的 FSL 安装目录。皮层重建依赖 `FREESURFER_HOME` 和本地许可。将 Workbench 命令加入 PATH，或设置 `WORKBENCH_BIN`。如特定 CPU 需要指定 OpenBLAS 内核，可通过 `OPENBLAS_CORETYPE` 配置。
- `AMICO_PYTHON` 和 `AROMA_PYTHON` 默认为当前解释器，需预先安装对应依赖。通过 `AROMA_DIR` 指定 ICA-AROMA 的安装位置，默认 `tools/ICA-AROMA`。
- 用 `ukb_resources.py --out "$HEAD_REFERENCE_ROOT/tools/ukb_oxford_1_9_2"` 检查非线性配准文件。其他资源校验入口见 `msm_hocr.py`、`prepare_idp_templates.py`、`asl_templates.py` 与 `qsm_templates.py`。只从原作者处按许可证获取资源。BIANCA 模型位于 `tools/bianca`，HCP 模板位于 `tools/hcp`，概率追踪协议位于 `tools/ukb_diff/bb_autoPtx`。功能组模板可指定备用目录 `HEAD_GROUP_DIR`。
- 已核实的个体 ASL 校准参数放在 `tools/head_protocols/sub-<participant>_ses-<visit>_aslmodel.json`。图像哈希绑定和参数要求见 `asl.py`。
- 3D TOF 使用 [VesselBoost 作者发布的权重](https://huggingface.co/BrainVascuLab/VesselBoost)，安装到 `tools/mra/VesselBoost/manual_0429`。固定下载地址、大小和 SHA-256 见 `tof_model.py`，网络参考 [VesselBoost v2.0.5](https://github.com/KMarshallX/VesselBoost/tree/v2.0.5)。仅供科研，未提供权重或第三方程序。

## 可选表型输出

未设置 `HEAD_IDP_DIR` 时，可独立完成影像处理、标准空间重采样与归档核查，省略表型 CSV 和依赖表型的绘图。启用完整导出时，将该变量设为已授权私有资源目录的绝对路径。请使用与分析版本一致的五个文件。下表中列名以逗号展示，实际 TSV 含表头，使用 UTF-8 和制表符。

| 文件 | 配置结构 |
|---|---|
| `fields.tsv` | 列为 `field, title, group, category, kind, units, type, fmrib_name`，按数字键递增。类型为 `scalar`、`bulk` 或 `cohort_flag`。 |
| `fields.json` | `fields_sha256` 保存字典文件哈希，`counts` 为上述三类的数量。格式见 `build_dictionary.py`。 |
| `struct_fields.tsv` | 列为 `field_id, fmrib_name, roi_label`。 |
| `dwi_field_map.tsv` | 列为 `field_id, ukb_category, parameter, jhu_label_or_tract, oxford_header`。 |
| `bindings.json` | `version` 为 1。`roles` 把 `reference_config.ROLES` 中每个算法位置映射到不重复的正整数。`sha256` 的键为前四个文件名，值为对应文件的十六进制小写 SHA-256。 |

运行 `python -B "$REF/reference_config.py" --example` 输出全部配置项和虚构编号。下列片段仅说明文件格式，不能用于分析。

```json
{"version":1,"roles":{"flow_begin":900000001},"sha256":{"fields.tsv":"replace-with-sha256"}}
```

连续区间以指定位置开始，带 `stop` 的结束位置不包含在区间内。不可任意重排或重新编号。请使用授权方核实的对应关系。单独运行字典校验后再进行全流程预检。

```bash
export HEAD_IDP_DIR="$PRIVATE_DICTIONARY"
python -B "$REF/reference_config.py"
python -B "$REF/pipeline.py" --subject "$SUBJECT" --session "$SESSION" --cpus 16
python -B "$REF/pipeline.py" --subject "$SUBJECT" --session "$SESSION" --cpus 16 --execute
```

`idp/` 保存已配置的三列表和审计信息，`mni/` 集中保存标准空间图和变换。通过 `fnit_layout.py` 转换已终检的对照访视时，需安装当前仓库的 fnit 包。影像模式可省略表型。独立补做 TOF 时，可用 `extend_mra.py` 指定已经完成的结构像访视和全新的补充输出目录。各入口的参数见 `--help`。
