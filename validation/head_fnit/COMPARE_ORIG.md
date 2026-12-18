# 独立比较两条 TOF 流程

`compare_orig.py` 在图像生成后运行。它检查两个流程是否使用同一套原始 TOF，并分别计算原始采集空间、T1 空间和 MNI 空间的一致性。使用相同的原版变换复查两套候选掩膜，可分辨哪些差异在配准之前已经出现。脚本无需 CUDA 或外部成像软件，也不向正式流程传递任何参考结果。

## 输入与输出

| 参数 | 说明 |
|---|---|
| `--tof` | 原始 BIDS 三维 TOF NIfTI，要求压缩文件的 SHA-256 与两套处理记录一致。不能用重新保存过的 NIfTI 替代。 |
| `--orig` | 对应的 FNIT_Head_orig 成品访视目录，含 `anat/T1_mask.nii.gz`、`mra/`、`mni/mra/` 和 `mni/transforms/anat/T1_to_MNI_warp.nii.gz`。原版的 `mra/tof_to_T1.mat` 为 FLIRT 毫米坐标矩阵。 |
| `--fnit` | 当前 FNIT 成品或独立处理的访视目录，含 `mra/` 和 `mni/mra/`。两端都要有 `mra/tof_to_T1_ras.txt`、`mra/qc.json`、`mra/metrics.csv` 和四张已登记的 1 mm MNI 图。 |
| `--previous` | 可选，旧版 FNIT 访视目录。两次比较均以 `--orig` 为参照。 |
| `--out` | 独立评估目录。拒绝覆盖已有同名结果，避免改写两端的成品。 |

`comparison.json` 包含输入校验、各空间统计、变换回放和分步计时。`comparison.csv` 按空间、指标、旧版值、当前值分列。旧版未生成骨架时保留空列。`comparison.png` 给出全层及薄层轴向投影，图像左侧为受试者左侧，橙色为仅原版，青色为仅 FNIT，白色为两者同一体素均检出。每列先逐体素求交再投影。不同深度的重叠色会遮挡部分差异，数值应以三维结果为准。

## 运行示例

```bash
python compare_orig.py --tof "$bids_tof" --orig "$reference_visit" \
    --fnit "$fnit_visit" --previous "$previous_visit" --out "$comparison_directory"
```

```python
from pathlib import Path
from compare_orig import compare

report = compare(
    tof=Path("input/angio.nii.gz"),     # 保留原始字节
    orig=Path("visits/reference"),       # 独立归档
    fnit=Path("visits/current"),         # 自行完成的 FNIT 结果
    out=Path("review/tof"),              # 独立评估区
    previous=Path("visits/baseline"),    # 省略时只检查当前版
)
print(report["current"]["native"]["candidates"]["dice"])
```

## 统计口径

- `candidates` 和 `skeleton` 报告全网格 Dice、Jaccard、双方独有及交集体素数。距离在 RAS 毫米坐标中以两套前景体素中心的最近距离计算，分别给出两个方向的 P95 与 1 mm 以内比例。这些量不代表人工标注精度。
- `support` 在采集网格指各自反映射的脑区，在 T1 与 MNI 指几何覆盖。`candidates_common_support` 只看双方有效区的交集。两端落在另一方有效区外的候选数单独列出。
- `score_common_support`、`score_vessel_union`、`score_nonzero_intersection` 分别在共同有效区、双方候选并集和双方分数非零交集比较模型输出。旧版滤波器响应与神经网络分数尺度不同，MAE 只能描述数值差异。强度图另比较共同非零区。r 为 Pearson 相关，bias 为 FNIT 减原版，常数或无样本时相应统计量为空。
- `T1w.rigid_pull` 在原版 T1 脑掩膜与两套覆盖的交集中，比较相同 T1 点经各自逆刚体变换返回 TOF 的位置。`MNI` 使用两端独立变换。`shared_MNI` 从原版的相对位移场和 FLIRT 前置矩阵构建同一组最近邻采样索引，在原版覆盖区映射两套原空间掩膜。`replayed_orig.mismatch` 记录重放原版时不一致的体素数。先核对该量，再解释共用变换结果。
- `timings_and_provenance` 读取实际处理记录。`sum_s` 仅在原空间与 T1、MNI 两部分都有计时时给出总和，排除前置解剖处理和独立评估。分项可能嵌套，不应重复相加。

原软件运行及模型许可见 [FNIT_Head_orig](../../docs/head_orig/README.md)，当前流程见 [FNIT_Head_fnit](../../docs/head_fnit/README.md)。评估脚本自身没有对应独立的原软件命令。

## 连通性复核

```bash
python connectivity.py --orig "$reference_visit" --fnit "$fnit_visit" --out "$comparison_directory"
```

参数与上方一致。`connectivity.json` 比较 26 邻域连通域及脑掩膜边界的影响。`connectivity.png` 的中心图用青色与橙色分别标记 FNIT 的最大和第二大连通域，右图标出落在另一流程支持区外的候选。仅在独立验证中比较支持区，不修改两个输入目录。
