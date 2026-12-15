# 表面 fMRI 的中层面复用与坐标检查

[表面流程](../../../docs/fmri/surface.md)在两侧均已提供中层面时，可直接复用同一受试者的解剖重建。这个短测回答两个问题。

1. FNIT 能否在找不到外部程序、未设置 FreeSurfer 许可的情况下校验和复用这些文件，耗时多少？
2. 仅按顶点编号将白面与软脑膜面的坐标逐点平均，得到的位置与已保存中层面相差多少？

## 2026-12-15 真实数据检查

在 H200 主机上隐藏 GPU 运行解剖输入校验。OpenNeuro ds000114 的十人二十个半球全部通过。复用和检查双侧文件的单人中位时间为 1.599 秒。未读取许可或调用外部命令。

二十个半球共 2,498,029 个顶点。白面与软脑膜面的逐点平均值相对原版中层面的坐标 RMS 距离为 0.005365 mm，95 分位距离为 0.0000193 mm，最大距离为 1.649745 mm。局部最大差异仍会改变采样位置。已有中层面可以复用。缺失时，当前表面流程要求通过 `--middle-surfaces LH RH` 传入同网格的双侧中层面。下方原版命令仅用于独立对照。

## 运行

从 FNIT 仓库根目录执行。环境已安装 FNIT，输入来自[十人功能像对照](fmriprep/README.md)的同批数据。命令只向标准输出写 JSON。

```bash
# 工作根目录下已有 data/standard_v1 和两次表面评估的 runs 目录
BENCHMARK_ROOT=/data/fnit
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m validation.standard.expanded.check_mid_surface \
  --root "$BENCHMARK_ROOT" > middle_surface.json
```

`--root` 为必填的基准根目录。可选 `--subject sub-01` 仅检查一人。默认检查 `sub-01` 至 `sub-10`，不下载数据，不重跑重建和功能像投影。程序在独立进程中执行。部分输入缺失或校验失败时，程序报错并退出，不发布不完整结果。

| 输入 | 结构与校验 |
|---|---|
| `data/standard_v1/<subject>/ses-test/anat/` | OpenNeuro ds000114 v1.0.2 原始三维 T1w，逐例检查[固定 SHA-256](../ds000114.sha256) |
| `runs/expanded_1213/surfaces/<subject>/` | `mri/orig.mgz`、`mri/orig/001.mgz`，以及左右两侧各自的 `white`、`pial`、`graymid`、`sphere`、`sphere.reg`、`sulc` 和 `thickness` |
| `runs/msmref2301/v2/surface/<subject>/reference.json` | 原对照记录的 `inputs` 摘要。除用源 T1w 核对的 `001.mgz` 外，另 15 个文件逐一比对 SHA-256 |

脚本要求两侧均有本次对照使用的 `graymid`。若目录另有优先读取的 `midthickness`，其摘要也必须和原对照的 `graymid` 一致。表面网格应为同一原生空间的 N×3 坐标和完全相同的三角形连接顺序。

## 计时与精度

计时仅覆盖 `prepare_surface_reconstruction(..., backend="provided", device="cpu")`。此时清空 `PATH`，移除 `FS_LICENSE`、`FREESURFER_HOME` 和独立程序目录等环境变量，拦截 Python 层的 `shutil.which`、进程启动、常用许可文件读取和写文件操作。接口须返回原输入目录和空的外部命令清单。检查前后文件摘要，核实输入未变。导入、脚本额外复核摘要和坐标误差计算不计入复用时间。

- `count`、`hemispheres`、`records` 给出人数、半球数及逐人记录。每行的 `checked_files` 为核对过的解剖文件数，`reuse_seconds` 为单次耗时，`median_reuse_seconds` 为全组单人中位秒数。
- `command_attempts` 记录被拦截的操作总数，`licence_environment` 指计时期间是否设置 `FS_LICENSE`。发生拦截会使本次运行失败。
- `midpoint_error` 比较 `(white + pial)/2` 和已有 `graymid` 的三维欧氏距离，单位 mm。每个半球和全组分别报告顶点总数 `vertices`、距离非零的顶点数 `unequal`、均方根 `rms_mm`、第 95 百分位 `p95_mm` 及最大值 `maximum_mm`。全组先汇合全部顶点，再计算统计量。
- `adapter_sha256`、`driver_sha256`、`reference_sha256`、`graymid_sha256` 分别标识 FNIT 复用模块、检查脚本、逐人原对照记录及每侧已存中层面。

顶点平均仅用于检查是否可简化输入，不写入中层面，也不传给下游处理。这里没有测量从白面生成中层面的耗时，不能据此计算重建加速比。若中层面是不同程序生成的，坐标距离只描述与本次固定输入的一致性。

## 原软件与算法

原有缺面步骤在独立的重建目录中逐侧调用以下命令。此处只用于说明计算范围，短测不会执行它。

```bash
mris_expand -thickness lh.white 0.5 lh.graymid
mris_expand -thickness rh.white 0.5 rh.graymid
```

[FreeSurfer 8.2 的入口](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mris_expand/mris_expand.cpp#L149-L229)读取厚度、白面、软脑膜面和球面。[厚度泛函优化](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/utils/mrisurf_integrate.cpp#L2139-L2260)重新确定表面对应位置。[扩面过程](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/utils/mrisurf_timeStep.cpp#L2055-L2375)根据这些位置计算目标，再迭代更新顶点。[Workbench 的表面平均](https://www.humanconnectome.org/software/workbench-command/-surface-average)按已有坐标对应求均值，缺少上述优化。对两层面作均值的数值检查不包含 Workbench 文件读写和浮点舍入误差。
