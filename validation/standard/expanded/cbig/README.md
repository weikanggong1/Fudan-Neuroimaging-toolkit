# 十人 MNI152 灰质图与 CBIG 官方投影对照

## 范围与结果

2026 年 12 月 14 日，按标准队列对 [OpenNeuro ds000114 1.0.2](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 的 10 名受试者逐人比较。输入为 ses-test T1w 经 VBM 处理的 2 mm 灰质图，形状为 91 × 109 × 91。使用 RF-ANTs 双侧映射和线性插值，从 MNI152 投影至 fsaverage7。每人每侧 163,842 个顶点，全组共 3,276,840 个值。只评估这一个标准方向。

[CBIG 原函数](https://github.com/ThomasYeoLab/CBIG/blob/v0.18.1-Update_stable_project_unit_test/stable_projects/registration/Wu2017_RegistrationFusion/bin/standalone_scripts_for_MNI_fsaverage_projection/CBIG_RF_projectMNI2fsaverage.m) 在 MATLAB R2023b Update 5 中运行，使用 FreeSurfer 7.4.1 的 MRIread。函数文件 SHA-256 已与链接中的稳定标签核对。FNIT 取自 [aea578c4](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/aea578c4)，本次投影模块与归档 H200 实测使用的源码文件哈希相同。

**精度**　将 CBIG 的双精度输出转换为 GIFTI 数据使用的 float32 后，FNIT 在 CPU、RTX 3060 和归档 H200 上的差异均为 0/3,276,840。直接对照 CBIG 原生双精度数值时，三组平均绝对误差均为 1.083724 × 10⁻⁸，最大绝对误差为 5.913416 × 10⁻⁸。每个人的左右半球按顶点原序合并计算相关系数，最低值为 0.9999999999999963。逐人指标和原始输入、映射及校验信息见 [result.json](result.json)。

| 测量范围 | 人数 | 单人耗时中位数 | 同机逐人耗时比中位数 |
|---|---:|---:|---:|
| CBIG 官方 CPU，从加载到返回双侧数组 | 10 | 0.817537 秒 | — |
| CBIG 官方 CPU，另含双侧 MAT 写出 | 10 | 0.980944 秒 | 对照基线 |
| FNIT CPU，含双侧 GIFTI 写出 | 10 | 0.572283 秒 | 1.7151× |
| FNIT RTX 3060，含双侧 GIFTI 写出与 CUDA 同步 | 10 | 0.576223 秒 | 1.6765× |
| FNIT H200，复用归档时间，仅作跨机精度对照 | 10 | 0.183805 秒 | — |

WSL2 的同机实测使用 Xeon Gold 6254 和 RTX 3060，CPU 线程预算为 4。一个 MATLAB 会话依次处理 10 人，原版完整会话含启动共 17.49 秒。每人从函数入口读入 NIfTI 与左右映射文件，原版再计一次保存左右双精度矩阵为单个 MAT v7 文件的时间。FNIT 在同一 Python 进程内逐人交替 CPU 与 GPU 顺序，耗时包含写出两份 float32 GIFTI。所有逐人计时均不含解释器启动和后续评分。表中耗时比取每人 CBIG 含 MAT 写出时间除以 FNIT 含 GIFTI 写出时间后再求中位数，受输出格式和磁盘性能影响。用 CBIG 仅返回数组的时间除以含 GIFTI 写出的 FNIT 时间，CPU 和 RTX 3060 的逐人比值中位数分别为 1.4038× 和 1.3950×。H200 与 MATLAB 分属两台设备，未计算两者速度比。既有 Workbench 三线性采样对照另行保留。

## 复验方法

从项目根目录执行。验证脚本使用项目现有 Python 依赖，需要可用的本机 CUDA 设备、MATLAB 和原版函数。CBIG 和 FreeSurfer 仅用于独立评分。原始影像、MAT、GIFTI 和外部资源保留在授权环境。

- `--vbm` 指向标准 VBM 的候选结果目录，每人包含 `candidate.json` 和 `T1_GM_to_template_GM.nii.gz`。
- `--h200` 指向 H200 上 [space.py](../space.py) 的输出，须有 `environment.json` 以及每人的 `record.json` 和 `gpu/{L,R}.fsaverage.164k.func.gii`。脚本核验 H200 设备类型、输入及双侧归档输出的 SHA-256。
- `--manifest` 是标准原始影像 SHA-256 清单。脚本从清单的 T1w 记录核对 VBM 回执，再核对每人灰质文件及 H200 回执中的输入摘要。
- `--assets` 是已安装的 FNIT 空间资源根目录。脚本核对 `rf_ants/` 下两张映射与归档实测的文件哈希。
- `--cbig` 为 CBIG 根目录，`--fs` 为原版 FreeSurfer 根目录，`--matlab` 可指定 MATLAB 启动命令或路径，默认 `matlab`。
- `--out` 为新输出目录。每人产出 CPU 和本机 GPU 的双侧 GIFTI。子目录 `oracle/` 存放原版矩阵、参数、时钟和日志，`result.json` 记录脱敏指标。MATLAB 子进程使用 50 秒超时上限，避免长时间等待。

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4
export PYTHONPATH="$PWD/src"
python validation/standard/expanded/cbig/benchmark.py \
  --vbm /data/standard/vbm-gpu --h200 /data/standard/space164 \
  --assets /data/space --cbig /opt/CBIG --fs /opt/freesurfer \
  --manifest validation/standard/ds000114.sha256 --out /data/standard/cbig-evaluation
```

下列 MATLAB 调用按左右半球的原始顶点定序返回值，具体路径和参数见 [oracle.m](oracle.m)。

```matlab
[left, right] = CBIG_RF_projectMNI2fsaverage(grayMatterVolume, 'linear', leftMapping, rightMapping);
```

FNIT 对应调用及其他空间方向详见[空间转换说明](../../../../docs/space_conversion/README.md)。投影方法参见 [Wu 等，2018，Human Brain Mapping](https://doi.org/10.1002/hbm.24213)。
