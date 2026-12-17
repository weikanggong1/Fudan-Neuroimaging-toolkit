# 六图配准的独立复测

本目录仅作验证。运行时入口、参数和结果说明见 [六图 DTI 配准](../../src/fnit/dmri_pipeline/TBSS_DTI.md)。验证分为两条独立路径。FSL 使用原软件命令估计变换，FNIT 从同六张原生图重新估计。评分在两侧输出完成后开始。

## 所需输入

1. `source` 下是 `batch*/<个体目录>/FNIT_dtifit/1/`，每例包含 `fnit_FA.nii.gz`、`fnit_MD.nii.gz`、`fnit_MO.nii.gz`、`fnit_L1.nii.gz`、`fnit_L2.nii.gz`、`fnit_L3.nii.gz` 和真实拟合回执 `record.json`。回执中的 subject 须与个体目录相同，function 为 FNIT_dtifit，stage 为 complete。根目录的 `input.sha256` 以此目录为基准，包含上述文件的 SHA-256。
2. `assets` 下需三张经许可获取的原版模板，文件名为 `FMRIB58_FA_1mm.nii.gz`、`FMRIB58_FA-skeleton_1mm.nii.gz`、`MNI152_T1_2mm.nii.gz`。与独立 FSL 安装中的同名文件逐字节一致。模板原点和轴方向不变，2 mm 网格沿三轴每隔一个体素采样。
3. `config` 指向原始 `oxford_s1.cnf`、`oxford_s2.cnf`、`oxford_s3.cnf` 所在目录。脚本验证这三份配置的 SHA-256。请遵循 [Oxford BIP](https://git.fmrib.ox.ac.uk/fsl/bip/-/tree/1.9.2) 与 [FSL](https://fsl.fmrib.ox.ac.uk/fsl/) 的许可。
4. `root` 是独立验证目录，首次使用空目录。编程环境按项目首页的 Conda 配置安装。仅独立原软件流程需要预设 FSLDIR。

## 验证命令

```bash
# 绝对路径可以避免子进程改变工作目录后找不到文件。
source_directory="$(realpath standard_inputs)"
asset_directory="$(realpath templates)"
configuration_directory="$(realpath oxford_configs)"
output_directory="$PWD/paired_results"
mkdir -p "$output_directory"

# 提供一张真实 FA 后，测试会额外比较 CPU 与 CUDA 预处理。
export FNIT_TEST_DTI_FA="$(find "$source_directory" -name fnit_FA.nii.gz -print -quit)"
python -m unittest discover -s tests -p test_tbss_dti.py -v

# 原软件验证独占此命令，十例各一个 CPU 线程。
bash validation/tbss_dti/reference.sh "$output_directory/reference" \
    "$source_directory" "$configuration_directory"

# FNIT 不读取上一步估计的变换、掩膜或模型结果。
python validation/tbss_dti/benchmark.py --source "$source_directory" \
    --assets "$asset_directory" --root "$output_directory" --expected 10
python validation/tbss_dti/score.py --root "$output_directory" --assets "$asset_directory"
python validation/tbss_dti/figure.py --root "$output_directory" \
    --out "$output_directory/accuracy/mean_absolute_error.png"
```

`--expected` 检查不同个体目录的数量。上面的复现实验按十例设计，参考脚本与计分脚本均要求十例。`--wait` 为可选的评分参数，允许在 GPU 结束、CPU 仍在运行时等待参考回执。单独运行时不建议传入 `--wait`。`--out` 为组平均误差图路径。切换软件版本应选新的 `--root`。验证程序不删除已有输出。

## 结果解释

- `reference/` 存放 FSL 的仿射、各级系数、1 mm、骨架、2 mm、命令日志、时间戳和校验文件。`native/` 存放 FNIT 独立估计的系数和各分辨率标量图。
- `accuracy/times.csv` 给出每例两端耗时、骨架 Dice 和实际配对数。参考时间从第一条预处理命令到第六张 2 mm 输出，包含进程启动。FNIT 时间从公开函数调用前到 GPU 同步完成。两者计时均含读取和保存，不含哈希核验与评分。此比较不包括张量拟合、逆变换或纤维追踪。
- `accuracy/values.csv` 包含每例、每图、每种掩膜下的配对数、双方均值、Pearson r、MAE、RMSE 及平均偏差。偏差为 FNIT 减 FSL。`medians.csv` 为个体指标中位数及相关系数范围。主分析固定在 FA 模板非零域，骨架固定在 FSL 的骨架域，保留另一端未覆盖的零值。补充统计另用模板 FA ≥0.2 和双方骨架交集。
- `accuracy/mean_absolute_error.png` 是十例绝对误差的平均切片图，显示 FA、MD 与 MO，不包含单例图像。

基准检查每例六图及三张模板的 SHA-256，验证三阶段顺序、优化器顺序、2 mm 末级节点间距、预处理 FA 和配准权重一致性。若存在不一致，评分终止。
