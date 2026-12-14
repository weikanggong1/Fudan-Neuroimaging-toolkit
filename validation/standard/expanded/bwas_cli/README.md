# BWAS 原版命令与 FNIT 群体统计对照

2026 年 12 月 14 日，在同一台主机上分别运行 [BWAS 公开程序](https://github.com/weikanggong/BWAS/tree/2d357e595a05d16529c93540d7e659ecb3a9fcd2) 和 [FNIT_bwas](../../../../docs/bwas/README.md)。本次测量覆盖 [ABIDE II KKI](https://fcon_1000.projects.nitrc.org/indi/abide/) 的 32 人、一个真实的 512 体素裁切区。计时单位是一次群体分析。全脑规模的时间和边数见函数说明。

## 计时与精度

| 阶段 | 实测耗时 |
|---|---:|
| 原版 CPU 启动、导入及参数处理 | 2.5252 秒 |
| 原版 CPU 统计函数入口至 MAT 落盘 | 2.2034 秒 |
| 原版 CPU 后续输出，含绘图和 PDF | 5.4635 秒 |
| 原版 CPU 整个命令 | 10.1921 秒 |
| FNIT H200 函数入口至结果写出并同步 | 2.4892 秒 |

原版统计阶段与 FNIT 函数耗时比为 **0.8852×**。本例中 FNIT 较慢。两端均读取数据、计算连接与统计量、聚类并写出结果，文件格式不同。原版额外生成报告，整条命令时间单独列出。输入排序、校验、复算和评分在两端计时外，FNIT 已导入并初始化 CUDA。原版限 4 核，FNIT 单卡、1 个数据读取进程，沿用该函数的 float32 计算和关闭 TF32 的矩阵乘法配置。FNIT 峰值分配 96,078,336 字节，聚类耗时 0.900 秒。计时只做一次。

| 核验项目 | 结果 |
|---|---:|
| 130,816 个不重复体素对的 Z 值 MAE / 最大绝对误差 | 2.4843 × 10⁻⁶ / 6.4613 × 10⁻⁵ |
| 绝对 Z 值大于 3 的边 | 各 777 条，分歧 0 条 |
| 40 个簇的边数及两端体素数 | 0 处分歧 |
| 校正后 P 值的最大绝对误差 | 3.7880 × 10⁻⁸ |
| FWER 小于 0.05 | 两端各 1 个簇，共 302 条边，分歧 0 条 |
| MA 图不同体素 | 0 / 512 |

[实测结果](result1.json)包含计时、文件摘要、设备和数值核验。原版保留分块全矩阵、NPZ、MAT 和 MA 图。FNIT 仅写出超过阈值的边。为了覆盖其余连接，在另一次不计时调用中读取分块 t 统计量，用同一自由度转换为 Z 值。两次调用自动选择的块配置可以不同。评分前核对解压后的边表、簇表、MA 图和复算后全部过阈值边。等大簇按两端体素数及峰值 Z 配对，显著边按体素坐标逐项核对。

## 复测

使用项目环境执行 FNIT 和评分。独立参考环境需要 NumPy 1.26、SciPy、Pillow、Matplotlib 和上游依赖，本次使用 nibabel 4.0.2、nilearn 0.10.4、PyPDF2 1.28.6。仅在原版子进程内用 Pillow 兼容旧版 scipy.misc 读写图片的接口，记录统计入口和 MAT 写出时间。原版源码保持原样，脚本校验两个入口文件的 SHA-256。

- `data` 指向同一批已经预处理的 BIDS derivatives 裁切数据。根目录下有唯一的 `*analysis_mask.nii.gz` 和 `participants.tsv`，后者有 participant_id、case、age、sex 四列。每人目录中仅有一份匹配 `*_space-MNI152NLin6Asym_res-2_desc-clean_bold.nii.gz` 的四维文件。所有图像与掩膜的空间网格应一致。
- `toolbox` 指向固定提交的 BWAS 源码和本机获准使用的 `MNI152_T1_1mm_brain.nii.gz`。模板只供原版报告使用。将 `ref_python` 设为独立参考环境的 Python 路径，`gpu` 设为一张可用 H200 的编号。
- `output` 是全新结果目录。原版和 FNIT 分别写入 original 和 fnit 子目录。逐例输入、表型、边表和图像仅保留在本地，汇总为 result.json。

从 FNIT 仓库根目录执行以下命令。脚本按原版、FNIT 和配对评分的顺序运行，任一步失败即停止。

```bash
bash validation/standard/expanded/bwas_cli/run.sh "$data" "$toolbox" "$output" "$ref_python" "$gpu"
```

原版程序将参与者按表格行号映射至有序的影像目录。参考入口自动生成 target.npy 和 cov.npy，分别为组别向量和年龄、性别两列协变量。实际调用的主要参数如下。

```bash
"$ref_python" "$toolbox/BWAS_main.py" -toolbox_dir "$toolbox" \
  -image_dir "$output/original/ordered" -output_dir "$output/original/original" \
  -mask_file "$mask_file" -target_file "$output/original/target.npy" \
  -cov_file "$output/original/cov.npy" -CDT 3 -memory_limits 1 -ncore 4
```

[原版计时](reference_cli.py) · [参考进程兼容及计时钩子](ref_only/sitecustomize.py) · [FNIT 调用](candidate.py) · [配对评分](score.py)
