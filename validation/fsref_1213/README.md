# FreeSurfer 8.2.0 与 H200 上的五项 T1 对照

在 [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114) 的前 10 名标准受试者上，5 项各有 10 组独立输出，50 组中 FNIT 均更快。表内时间是每人一次的中位秒数。加速比先按人计算原版 CPU 秒数除以 FNIT 秒数，再取 10 人的中位数。精度衡量两个实现的输出一致性，不代表相对人工标注的临床准确率。

| 函数 | FNIT H200 秒 | 原版 CPU 秒 | 加速比 | 全体积指标中位数 | 最小值至最大值 | 峰值分配 GB |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| FNIT_SynthStrip | 1.567 | 10.996 | 7.28× | 脑掩膜 Dice 0.999988 | 0.999984 至 0.999993 | 8.67 |
| FNIT_SynthSeg | 3.923 | 62.352 | 15.74× | 分割 Dice 0.999931 | 0.999895 至 0.999952 | 18.04 |
| FNIT_SynthSegPlus | 3.515 | 91.136 | 25.13× | 联合标签 Dice 0.999683 | 0.999598 至 0.999745 | 18.10 |
| FNIT_SynthMorph | 1.863 | 17.631 | 10.08× | 变换后 T1 的 Pearson r 0.999557 | 0.996845 至 0.999874 | 4.72 |
| FNIT_SynthSR | 6.398 | 36.149 | 5.80× | 强度 MAE 0.018856 | 0.012675 至 0.032665 | 16.85 |

[逐人结果及 SHA-256](results.json) 给出每人时间、加速比、分割的逐标签分数和连续影像的误差。分割 Dice 在双方出现过的全部非零标签上等权平均，单侧缺失算 0。SynthSeg 和 SynthSegPlus 比较模型工作网格，SynthMorph 只评估仿射配准后的图像。SynthSR 的 MAE 使用输出本身的强度单位。峰值取 PyTorch 记录的最大已分配字节数除以十亿。

![第 2 人原版输出、FNIT 输出与差异](brain.png)

上图每行是第 2 人对应输出的中轴位切片。前 3 行以亮色标出标签不同的体素，末 2 行显示绝对强度差，右下角的数值按完整三维输出计算。

## 2026 年 12 月 13 日更新

本次在同一台 H200 主机重新运行原版 CPU，并复用标准测试已保存的 FNIT GPU 时间和输出。[源码基线](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/9b02ad2e7d57610184c848161c4829ff5498cce3) 的五个功能模块与原始运行源码按 Python 文件逐一核对。候选由 GPU UUID 核实，CPU 由主机名核实。两次测量发生在不同时间。审计也核对输入、原软件命令和入口文件、计时回执及两侧输出的 SHA-256，并重新计算精度。

CPU 使用 [FreeSurfer 8.2.0 Ubuntu 24 发行包](https://surfer.nmr.mgh.harvard.edu/fswiki/rel7downloads)，每项最多分配 4 个逻辑核，起初有 2 组并行，随后增加到 4 组。共享主机上第 1 人 SynthStrip 和 SynthMorph 的部分时间与另一项任务共用逻辑核。保留全部结果，去掉该人后两个加速比中位数分别为 7.285× 和 9.866×。原版计时覆盖命令启动至文件写完，FNIT 计时从调用模型构造与推理开始，包含输出写盘及 CUDA 同步，不含启动 Python、排队、下载资源或计算指标。没有单独测量模型内各层耗时。

## 复现

从项目根目录执行。在同一台 H200 主机上准备[标准数据与权重](../standard/README.md)和可运行的 FreeSurfer 8.2.0 环境。原版仅由独立评估进程调用。每人输入为 3D T1 NIfTI，路径为 `sub-XX/ses-test/anat/sub-XX_ses-test_T1w.nii.gz`。仿射配准中第 1 人对齐第 2 人，其余对齐第 1 人。示例中的基准根目录和输出目录均使用绝对路径，输出选择未使用的新目录。

```bash
data_root=/data/standard_v1
output_root=/data/benchmark/synth_comparison
mkdir -p "$output_root"
functions=(FNIT_SynthStrip FNIT_SynthSeg FNIT_SynthSegPlus FNIT_SynthMorph FNIT_SynthSR)

# 在原软件已配置好的环境中运行独立 CPU 参考
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  python -m validation.standard.anatomy --data "$data_root" --out "$output_root/native" \
  --jobs 2 --function "${functions[@]}"

# 在项目环境中保存 FNIT 候选输出和逐人时间
python -m validation.standard.run --data "$data_root" --out "$output_root/candidate" \
  --device cuda:0 --fs-reference "$output_root/native" --function "${functions[@]}" --require-all

# 核对 5 项 × 10 人后生成报告和第 2 人脑图
python -m validation.fsref_1213.audit --data "$data_root" --native "$output_root/native" \
  --candidate "$output_root/candidate" --output "$output_root/results.json"
python -m validation.fsref_1213.plot --report "$output_root/results.json" \
  --native "$output_root/native" --candidate "$output_root/candidate" \
  --case 2 --out "$output_root/brain.png"
```

只跑一项时，前两个命令都用 `--function FNIT_SynthSeg` 并直接查看 `candidate/sub-XX/FNIT_SynthSeg/1/record.json`。审计脚本专门检查完整 50 组记录。若复用本次历史候选，最后两个命令用 `--standard` 指向保留了 `verified7/timings.csv`、`fs` 及原始五组候选目录的标准测试根目录，取代 `--candidate`。指定 `--case` 可以选择 1 至 10 的任意一人。

### 原软件命令

```bash
mri_synthstrip -i "$t1" -m brain_mask.nii.gz
mri_synthseg --i "$t1" --o segmentation.nii.gz --cpu --threads 4
mri_synthseg --i "$t1" --o combined.nii.gz --cpu --threads 4 --parc
mri_synthmorph register -m affine -o moved.nii.gz "$t1" "$fixed_t1"
mri_synthsr --i "$t1" --o image.nii.gz --cpu --threads 4
```

命令与模型说明见 [FreeSurfer 源码](https://github.com/freesurfer/freesurfer)、[SynthStrip](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/)、[SynthSeg](https://surfer.nmr.mgh.harvard.edu/fswiki/SynthSeg)、[SynthMorph](https://surfer.nmr.mgh.harvard.edu/docs/synthmorph/) 和 [SynthSR](https://surfer.nmr.mgh.harvard.edu/fswiki/SynthSR)。
