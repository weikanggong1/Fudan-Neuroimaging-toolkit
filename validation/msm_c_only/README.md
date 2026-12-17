# MSMAll 单层连接特征配准的十例复评

`evaluate.py` 直接读取已经完成的 FNIT 与 newMSM 配对结果，核对输入特征、球面拓扑、坐标差、折叠和计时记录。脚本全程只读，只向标准输出返回汇总 JSON。它不启动配准，不执行日志中的命令，也不输出文件路径、个体标识或个体摘要。

本次测量开始于准备好的双侧球面、特征和权重，结束于求解器写出未经修复的原始球面。每半球使用 20 列连接特征和 1 列内侧壁指标。使用 HCP 单层配置，控制网格为 2，采样与数据网格为 4，最多 10 次迭代，应变正则权重为 0.00001。没有上轮变换。此次未测量个体特征生成、两轮多模态配准、球面修复和功能像投影。

```mermaid
flowchart LR
  A[预先生成的 21 列特征和权重] --> B[按内容摘要配对]
  C[独立运行记录] --> B
  B --> D[核验配置和输入球面]
  E[FNIT 保存的球面] --> F[逐顶点和逐三角面比较]
  G[newMSM 保存的球面] --> F
  D --> F
  F --> H[匿名汇总与已记录耗时]
```

## 输入目录

使用 FNIT 项目的 Conda 环境。脚本只依赖 Python 标准库、nibabel、NumPy 和 PyTorch。以下目录名为示意，左右半球分别以 `L` 和 `R` 表示。

```text
features/
  <任意本地编号>/feature_prep/{L,R}/
    features.json
    source.sphere.gii
    reference.sphere.gii
    source_features.func.gii
    reference_features.func.gii
    source_weights.func.gii
    reference_weights.func.gii
runs/
  case01/                         # 共十个名称以 case 开头的目录
    native/
      registration_report.json
      {L,R}.sphere.MSMAll.native.surf.gii
    oracle/
      {L,R}.json
      matched.cnf                 # 或左右各自的 L.matched.cnf 和 R.matched.cnf
      {L,R}.sphere.reg.surf.gii
```

- `--features` 是十套原始输入的父目录。每侧的 `features.json` 标明 `modalities="C"` 和 `feature_columns=21`。source 与 reference 的特征和权重分别对应其球面顶点次序。输入球面和输出球面均保存为 GIFTI，每侧 32492 个 float32 顶点、64980 个有序三角面。
- `--runs` 是十套运行结果的父目录。FNIT 的标准报告包含各侧的 `config`、`feature_count`、`weighted_cost`、`seconds`、`cpu_threads`、`folded_output_faces`，以及 `execution` 下的并行方式、CUDA 流和分配峰值。原软件的每侧 JSON 由独立的测量程序保存，含 `seconds`、`oracle_sha256`、`config_sha256`、`sphere_sha256` 和 `inputs`。后者按 `inmesh`、`refmesh`、`indata`、`refdata`、`inweight`、`refweight` 记录六项原始文件的 SHA-256。仅有球面文件时无法复核计时和配对关系。
- `--device` 仅控制复评的几何运算。默认 `cuda:0`，在无 GPU 的机器上可显式指定 `cpu`。复评设备不改变原始计时和显存记录。

脚本使用左侧个体特征摘要匹配两组目录，再核验左右两侧各六项输入、原软件配置和输出摘要。重复输入、缺少半球、拓扑不一致或求解设置不匹配时退出。原 FNIT 报告未保存全部输入的独立摘要，关联依据为配对目录及原软件记录，复评无法仅凭球面恢复生成过程。

## 复评命令

在仓库根目录指定本机输入目录。

```bash
# 两个目录均只读，结果在终端显示
runs_directory=/data/validation/runs
features_directory=/data/validation/features
python -B validation/msm_c_only/evaluate.py \
  --runs "$runs_directory" --features "$features_directory" --device cuda:0
```

在 Python 中调用同一函数。

```python
from pathlib import Path
from validation.msm_c_only.evaluate import evaluate

# 读取配对球面及记录，返回包含整体统计的字典
summary = evaluate(runs=Path("/data/validation/runs"),
                   features=Path("/data/validation/features"),
                   device="cuda:0")
print(summary["exact_float32_hemispheres"], summary["hemispheres"])
print(summary["recorded_seconds_per_bilateral_case"])
```

## 原运行方法

以下示例说明已有结果的来源。复评无需安装或调用原软件。重新生成结果时，须自行记录原软件运行时间、输入和输出摘要。仅运行命令不会自动生成复评所需的原软件 JSON。

```python
from pathlib import Path
from fnit.msm import MSMAllInputs, MSMAllConfig, run_msmall

# 每个半球的输入文件均已准备好
feature_directory = Path("/data/validation/features/example/feature_prep")
hemisphere_inputs = {}
for hemisphere in ("L", "R"):
    directory = feature_directory / hemisphere
    hemisphere_inputs[hemisphere] = MSMAllInputs(
        source_sphere=directory / "source.sphere.gii",
        reference_sphere=directory / "reference.sphere.gii",
        source_features=directory / "source_features.func.gii",
        reference_features=directory / "reference_features.func.gii",
        source_weights=directory / "source_weights.func.gii",
        reference_weights=directory / "reference_weights.func.gii",
    )

# 使用单层配置，双侧串行，主机线程预算为 3
spheres = run_msmall(hemisphere_inputs, Path("/data/reproduction/native"),
                     config=MSMAllConfig.coarse(), device="cuda:0",
                     parallel=False, cpu_threads=3)
```

原软件每次处理一个半球。复评使用与 FNIT 相同的单层配置，原软件配置额外指定 `--numthreads=1`。配置文件的参数及取值须与脚本中的 `REFERENCE_OPTIONS` 一致。

```bash
# output_directory 为另行准备的空目录
for hemisphere in L R
do
  directory="$feature_directory/$hemisphere"
  newmsm --inmesh="$directory/source.sphere.gii" \
    --refmesh="$directory/reference.sphere.gii" \
    --indata="$directory/source_features.func.gii" \
    --refdata="$directory/reference_features.func.gii" \
    --inweight="$directory/source_weights.func.gii" \
    --refweight="$directory/reference_weights.func.gii" \
    --conf="$configuration_file" --out="$output_directory/$hemisphere."
done
```

## 输出和实测结果

| 十例双侧合计 | FNIT | 原软件 |
|---|---:|---:|
| 配准计时，秒 | 111.953 | 811.146 |
| 已完成半球 | 20 | 20 |
| 原始输出折叠面 | 201 | 201 |
| CUDA 最大分配量，GB | 0.985 | 无 CUDA 记录 |

- `cases`、`hemispheres`、`vertices`、`faces` 给出比较分母。这次共有 10 例、20 个半球、649840 个顶点和 1299600 个三角面。
- `exact_float32_hemispheres` 统计读回坐标后逐值相同的半球数，`same_ordered_faces` 核验有序三角面。20/20 个半球的坐标与三角面均相同。坐标以 float64 运算，按输入文件的 float32 写盘精度判断相等，不比较 GIFTI 文件字节。
- `chord_sphere_units` 为同一顶点两输出之间的欧氏距离，单位沿用球面坐标，不能解释为皮层解剖距离。`angular_degrees` 由两个单位方向向量的弦长换算为夹角，单位为度。二者都对全部顶点合并计算平均值、第 95 百分位和最大值，此次均为零。
- `folded_faces` 统计相对输入三角面方向翻转或退化的数量及两种方法判定不同的面数。本次折叠判定差异为零。两边都有 201 个折叠面，未经修复的球面须另作质量检查。
- `recorded_seconds_per_bilateral_case` 先将同一例左右半球用时相加，再统计总和、均值、中位数和极值。FNIT 取每侧求解器内部计时，原软件取每侧独立进程耗时。二者计时边界有差异。`reference_over_fnit_recorded_seconds` 为两组累计秒数之比，约 7.25。这个比值只描述当前配置、设备和计时范围。复评脚本自身的运行时间不计入。
- `peak_fnit_cuda_allocated_GB` 为所有原运行报告中 CUDA 分配器的最高记录，按十进制 GB 计算。设备为 H100 PCIe，PyTorch 2.5.1，TF32 开启。FNIT 的 GPU 张量计算配合主机原生图优化，双侧串行，主机预算为 3 个线程。对照采用单线程原软件。未测量 fMRI 预处理或完整表面配准流程的端到端速度。

## 记录和参考

本次增加的是对已有单层求解器的独立配对验证。历史稳定性测试使用正则权重 0.05，另有从真实时间序列生成特征的集成测试，范围及设备详见 [MSMAll 功能文档](../../docs/msm/msmall.md)。当前复评沿用 [FNIT 求解器](../../src/fnit/msm/msmall.py) 的几何定义。

- [newMSM 原实现](https://github.com/rbesenczi/newMSM/tree/260718953547743c028a45f8c885d163441df87a) 和 [HCP 单层配置](https://github.com/Washington-University/HCPpipelines/blob/f8cac6892f88bdf889d644711ff038198eb81533/MSMConfig/MSMAllStrainFinalconf1to1_1to3_1)。
- Robinson 等，[MSM: A new flexible framework for Multimodal Surface Matching](https://doi.org/10.1016/j.neuroimage.2014.05.069)，NeuroImage 2014。
- Robinson 等，[Multimodal surface matching with higher-order smoothness constraints](https://doi.org/10.1016/j.neuroimage.2017.10.037)，NeuroImage 2018。
