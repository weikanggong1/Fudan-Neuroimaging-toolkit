# 结构连接组的三个解剖步骤

2026-12-13 基于 `9b02ad2e` 使用[标准组 ds000114](../standard/README.md)十人的同次访视 T1w 和已有 FreeSurfer 8.2.0 原版 `aparc+aseg.mgz`。两端固定同一输入，从读取分区到写出各步骤的 NIfTI 结果。此处只评估 T1 空间的三个解剖步骤。`FNIT_UKBconnectomePipeline` 整体仍未形成独立配对。

## 结果

| FNIT 步骤 | MRtrix3 3.0.4 原命令 | H200 中位秒 | CPU 中位秒 | 逐人耗时比中位数 | 不同数值 / 总数 |
|---|---|---:|---:|---:|---:|
| 五组织转换 | `5ttgen freesurfer` | 2.473 | 9.038 | 3.63× | 0 / 838,860,800 |
| 灰白质界面 | `5tt2gmwmi` | 0.468 | 1.414 | 3.00× | 0 / 167,772,160 |
| 84 区重编码 | `labelconvert` | 0.370 | 0.856 | 2.30× | 0 / 167,772,160 |

原软件 CPU 每条命令 2 线程，含进程启动。FNIT 允许 TF32、使用 float32 和整数标签，CPU 线程上限 2，包含 nibabel 读写和 CUDA 往返，计时前后均同步。CUDA 分配器按每进程 20 GB 限制，峰值实际分配 1.01 GB、预留 1.06 GB。两端均写 `.nii.gz`。界面步骤各自读回本侧五组织结果，未向 FNIT 提供 MRtrix 的计算输出。每人每步测一次，原版 CPU 时间除以 H200 时间后取中位数。共享机器上的实测包括文件解压与压缩开销。

[逐例测量](anatomy.json)记录两端输入、软件哈希、逐人时钟、网格比较、误差及非零支持 Dice。比较时先核对形状和仿射，最大容许元素差 0.0001，逐项检查有限值。三项都是 10/10 人 FNIT 更快，逐值不一致为 0，非零支持 Dice 均为 1。最大仿射元素差为 1.19 × 10⁻⁷。不同的存储类型或文件头仍可能造成哈希不同。

![第 6 例同一切片的两端输出及绝对误差](panel.png)

左列为 CPU 原软件，中列为 FNIT，右列标注中心轴位切片的最大绝对差。五组织图以颜色显示组织类别，按通道取最大绝对差。84 区图颜色循环使用。显示方向调整不参与数值评分。

## 输入与输出

| 输入 | 含义 |
|---|---|
| `--data` | 含原始 `ses-test` T1w、DWI 和 BOLD 的标准队列目录。按[固定来源](../standard/ds000114.sha256)逐例检查。本次算子只读取 T1 对应的分区 |
| `--subjects` | 已完成的原版 FreeSurfer 目录，逐人包含 `sub-XX/mri/aparc+aseg.mgz`，本次三维标签图为 256³ |
| `--manifest` | 默认使用[本批绑定](bindings.json)。字段 `subject` 为代号，`t1` 为原始 T1w SHA-256，`files` 给出分区文件大小和 SHA-256，`origin_sha256` 为原版任务回执摘要。复测其他独立重建时应提供其对应清单，保留来源 |
| `--mrtrix` | 原版安装根目录，含 `bin`、`lib` 和 `share/mrtrix3`。5TT 需要 `_5ttgen/FreeSurfer2ACT_sgm_amyg_hipp.txt`，84 区表用 `labelconvert/fs_default.txt` |
| `--python`、`--lut` | 原版 5ttgen 使用的兼容解释器，以及对应 FreeSurfer 颜色表路径。本次 MRtrix 脚本依赖 `imp`，使用已有 Python 3.8。项目端按主页 Conda 环境运行 |
| `--subject`、`--check-only` | 省略时依次跑 10 人，也可点名一人或多人。`--check-only` 只检查文件、原版命令和绑定 |
| `--out` | 新目录。`cpu`、`gpu` 各含逐人结果和计时回执，顶层 `anatomy.json` 为汇总 |

每端逐人生成以下同网格结果。

- `five.nii.gz` 为 X × Y × Z × 5 的浮点数，依次表示皮层灰质、皮层下灰质、白质、脑脊液和病灶。各通道为 0 或 1，背景全零。
- `interface.nii.gz` 为 X × Y × Z 浮点灰白质界面权重。
- `atlas.nii.gz` 为 X × Y × Z 整数节点图，0 为背景或未纳入的分区，1 至 84 按 [fs-aparc 节点表](../../src/fnit/connectome/data/fs_aparc84.tsv)排列。

## 复现

从项目根目录执行，按原版路径设置这些环境变量。实际测量分两批完成，先测第 4 至 8 例，再测剩余 5 人。重放可一次运行全组。可见 GPU 由执行环境指定，在第一张可见卡计算。

```bash
export PYTHONPATH="$PWD/src:$PWD"
options=(--data "$DATA" --subjects "$SUBJECTS_DIR" --mrtrix "$MRTRIX_ROOT"
         --python "$MRTRIX_PYTHON" --lut "$FREESURFER_HOME/FreeSurferColorLUT.txt" --out "$OUT")
python -m validation.connectome_1213.run "${options[@]}" --check-only
python -m validation.connectome_1213.run "${options[@]}"
python -m validation.connectome_1213.panel --cpu "$OUT/cpu" --gpu "$OUT/gpu" --out "$OUT/panel.png"
```

[评估代码](anatomy.py)只在独立参考进程调用原软件。原版关闭自动坐标轴重排，启用 sform，关闭 JSON 自动读取。正式测量使用的 MRtrix 安装缺少两份标签表，按固定[原版源码](https://github.com/MRtrix3/mrtrix3/tree/eeab681d3e0cb004cf1d1d31579d3892197ef5b6/share/mrtrix3)补入独立参考目录并逐文件核对哈希。FNIT 不读取这两份表。对应原命令如下。

```bash
5ttgen freesurfer "$SEG" five.nii.gz -lut "$FREESURFER_HOME/FreeSurferColorLUT.txt" -nocrop -sgm_amyg_hipp -nthreads 2
5tt2gmwmi five.nii.gz interface.nii.gz -nthreads 2
labelconvert "$SEG" "$FREESURFER_HOME/FreeSurferColorLUT.txt" "$MRTRIX_ROOT/share/mrtrix3/labelconvert/fs_default.txt" atlas.nii.gz -nthreads 2
```

## 与完整连接组的关系

[结构连接组入口](../../docs/connectome/README.md)还需同人的校正 DWI、旋转梯度、三组织扩散建模、DWI 与 T1 配准、ACT 追踪、SIFT2 和四类连接矩阵。ds000114 每人只有 7 个 b0 和 64 个 b=1000 方向，原始梯度表只有一个非零壳，标准目录也未提供 EDDY 所需相位编码与读出时间。BOLD 衍生结果不能补足这些信息。本轮未引入模拟梯度、跨人解剖或其他队列信号。

当前[追踪模块](../../src/fnit/connectome/tracking.py)通过子进程启动由固定 MRtrix 源码构建的 CPU tckgen。本测量仅执行项目的三个 PyTorch 解剖算子，未启动该追踪程序。三项都不记入完整连接组速度或覆盖率。既有 Python 用例与文献见[解剖算子说明](../../docs/connectome/ANATOMY_OPERATORS.md)。
