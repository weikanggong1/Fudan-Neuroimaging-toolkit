# FAST 初始化舍入与偏置场复测

[函数与分步计时](../../docs/fast/README.md) · [本轮 10 人](results.json) · [交替计时](alternate.json) · [旧版及相同 FSL 回执](../fast_invwarp_20261213/fast-new.json) · [初始化诊断](initialization.json)

## 结果

沿用 OpenNeuro ds000114 v1.0.2 的 10 份脱颅 T1w、独立 FSL FAST4 2111.3 回执及正值掩膜。基线为 `d1b40d2f`。校验每人输入、参考程序和 8 张原版结果的 SHA-256。新旧 FNIT 使用独立目录，评估在写盘后读回进行。每张图均检查尺寸、空间几何、有限值和全网格数值。

10 人共有 102,236,160 个网格点，正值体素 11,789,610 个。八项逐体素比较均为零差，包括三类 PVE、硬分类、最大 PVE 分类、混合组织类型、偏置场和校正图。旧版三张标签图的不一致计数按硬分类、最大 PVE 分类、混合标签顺序为 293、195、493。另一台 H200 的 80 份 FNIT 文件哈希与本轮结果逐一核对相同，仅用于输出复核。CPU 显式 `execution="fsl"` 另复核第 1、6 人，16 张图均为零差，未将其并入 GPU 的时间或样本量。

| 实验 | 读入至返回 | 保存 | 合计 | 原版 / FNIT |
|---|---:|---:|---:|---:|
| 同机独立 FSL 命令 | 未拆分 | 未拆分 | 130.7468 s | 1 |
| 新版单独运行 | 0.1634 s | 0.1985 s | 0.3719 s | 338.36× |
| 交替运行旧版 | 0.2792 s | 0.2074 s | 0.4847 s | 265.87× |
| 交替运行新版 | 0.2171 s | 0.2124 s | 0.4310 s | 294.53× |

FNIT 允许 TF32，PyTorch 分配上限 20 GB。四线程，计时含 CUDA 同步、数据回传和未压缩 NIfTI 写盘，不含准备、Python 导入、哈希和评分。总时间和分步时间各自汇总。原版为独立 CPU 进程，包含启动，每人一次。新版单独运行时，第一个人的首轮为 3.287 s，首轮之后每人 3 次中位数为 0.317–0.401 s。交替测试先各做一次，再按 ABBA 或 BAAB 顺序各做 2 次，每次检查全部 8 张图的哈希。旧版 / 新版逐人中位数为 1.036×，3、5、7 号变慢。分批运行的时钟受共享负载影响，交替测试更适合判断本次改动的影响。

## 诊断

对第 6 人独立运行 FAST，关闭 PVE，令 `-I 0 -O 0`，改变 `-W`。此配置的 `-p` 文件记录进入第 W 次更新的归一化成员概率。检查每次的 3,845,832 个值，表中列出不相等的数目。早期的极小数值差只表示分歧已经出现，不能单独解释最终的误差。

| W | 1 | 2 | 3 | 5 | 19 | 20 |
|---|---:|---:|---:|---:|---:|---:|
| 旧算法重算 | 0 | 13 | 6,653 | 4,872 | 3,690,536 | 3,722,232 |
| 新版 | 0 | 0 | 0 | 0 | 0 | 0 |

旧版以双精度求初始概率的指数后再转为 float32。新版按原运算位置使用系统 `expf` 和 `logf`，Numba 通过函数名解析符号并缓存内核。初始化只用精确相等的对数强度计数，按次数累加 float32 乘积。CPU 暂存不超过 16,384 个强度级的小直方图，较大时保留 GPU 归约，只将需要标量数学的值送至 CPU。空间更新、偏置卷积和混合组织积分保留 CUDA 实现。CPU 默认 tensor 路径不变。比较的是软件一致性，其他图像、数学库和编译版本仍应独立核查。

![同一轴位的偏置场和校正图误差](fast.png)

## 复测

先按[两版本复测步骤](../fast_invwarp_20261213/REPRODUCE.md)设置环境和目录，将 `OLD` 指向 d1b40d2f，`NEW` 指向新版检出。在第 3 步只选择 `--task fast` 完成两版的 `--defer-score` 和 `--score-only`。随后运行下面的命令。原版命令仅用于独立参考环境，生产函数无需调用 FSL。

```bash
export PYTHONPATH="$NEW/src:$NEW"
export V="$NEW/validation/fast_precision_1213"
export BRAIN="$DATA/batch1/sub-06/FNIT_fslfast/1/brain.nii"
export DIAG="$OUT/init-diagnostic"
mkdir "$DIAG"
for W in 1 2 3 5 19 20; do
  folder="$DIAG/sub-06_${W}_0"
  mkdir "$folder"
  FSLOUTPUTTYPE=NIFTI fast -t 1 -n 3 -p --nopve -b -B -I 0 -O 0 -W "$W" \
    -o "$folder/fsl" "$BRAIN"
done
python "$V/initialization.py" --brain "$BRAIN" --references "$DIAG" \
  --subject sub-06 --steps 1 2 3 5 19 20 --device cuda:0 --out "$DIAG/initialization.json"
python "$NEW/validation/fast_invwarp_20261213/alternate_fast.py" --previous "$OLD" \
  --data "$DATA" --old "$OUT/old/fast" --new "$OUT/new/fast" --out "$OUT/alternating-fast"
python "$V/plot.py" --old "$OUT/old/fast" --new "$OUT/new/fast" \
  --reference "$REFERENCE" --case 6 --out "$OUT/fast.png"
```

`--brain` 需为非负、有限的三维 T1w。`--references` 下按 `受试者_W_0` 存放三张成员概率图。`--subject` 匹配目录名，`--steps` 是不重复的正整数，`--device` 指定运算设备，`--out` 是新 JSON 文件。绘图时 `--old` 和 `--new` 指向两版输出，`--reference` 为独立原版目录，`--case` 默认 6，`--out` 指定 PNG。参考数据不参与 FNIT 推理。
