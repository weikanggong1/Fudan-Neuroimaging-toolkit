# BOLD 参考图、强度标定和刚体配准复测

使用 [OpenNeuro ds000114](https://github.com/OpenNeuroDatasets/ds000114) 的前 10 例 ses-test。输入为手足唇运动任务的原始 BOLD、同次 T1w，文件校验见[标准集 SHA-256](../standard/ds000114.sha256)。这组测试针对图像处理步骤，不评估静息态网络或特定疾病。使用 NVIDIA H100 PCIe、PyTorch CUDA、TF32 矩阵运算。独立对照用 FSL 6.0.7.4 的 bet2、fslmaths、fslstats、mcflirt 和 flirt。

| 独立步骤 | 核验结果，10 例均值 | FNIT 秒/例 | FSL 秒/例 |
|---|---|---:|---:|
| 20 卷参考 | 锚点 10/10 一致，脑内 r = 0.9999986，RMSE = 0.861 | 1.075 | 6.750 |
| BET 掩膜与单一缩放乘数 | 脑掩膜 Dice = 0.998433，严格掩膜 Dice = 0.999738，乘数 10/10 相同 | 1.834 | 9.995 |
| 平均 EPI 到同次 T1w，6 自由度相关比 | 正值区域 r = 0.999356，半径 80 mm 球内 RMS 位移差均值 0.317 mm，最大 1.664 mm | 2.444 | 9.902 |

各步独立运行。参考图耗时从选取窗口到输出图像，原软件包含三个程序的启动及磁盘中间文件。标定计时从读取到得到乘数和掩膜，双方均省略最终逐体素乘法。为固定输入，标定直接作用于相同原始 4D 数据。刚体配准使用同一张预先缓存的时间均值，双方均写出重采样结果和矩阵。FNIT 在同一进程逐例计时，包含首例初始化和每例 CUDA 同步。各步具有独立的输入与写盘边界，三个时间不能相加作为整条功能像流程的墙钟时间。

用序列中间一卷作参照时，脑内平均 r 为 0.98756，RMSE 为 76.71。改用运动校正均值后，10 例 r 范围为 0.9999964 至 0.9999995。在同一严格掩膜中用均值代替经验中位数，乘数相对误差平均为 3.969%。这一对照只分离统计量的影响。旧版已有的给定掩膜中位数函数继续保留。

## 在本地复测并生成脑图

先安装项目环境。仅在 reference.py 和 rigid.py 的 reference 阶段使用单独安装的 FSL。结果目录由用户提供，原始 NIfTI 不随代码分发。

```bash
# 标准 BIDS 目录及结果目录均使用绝对路径
standard="$(realpath standard_v1)"
results="$(pwd)/validation_results"
export FSLOUTPUTTYPE=NIFTI_GZ
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# 在仓库根目录核对输入文件
manifest="$(pwd)/validation/standard/ds000114.sha256"
(cd "$standard" && grep -E '(fingerfootlips_bold|T1w)\.nii\.gz$' "$manifest" | sha256sum -c -)
python validation/feat/reference.py "$results" "$standard"
python validation/feat/score.py "$results" native "$standard"
python validation/feat/rigid.py --stage reference --results "$results" --standard "$standard" --fsl "$FSLDIR"
python validation/feat/rigid.py --stage gpu --results "$results" --standard "$standard"
python validation/feat/rigid.py --stage compare --results "$results" --standard "$standard"
python validation/feat/figure.py "$results/sub-01" comparison.png --variant native
```

每例 reference、native 和 rigid 子目录分别保存对照、CUDA 输出和刚体结果。`compare.json` 给出每例误差和时间。生成的脑图逐列显示运动校正参考图、严格掩膜和刚体配准结果，每列从上到下为原软件、FNIT、绝对误差。

[Python API、命令行和论文](../../docs/feat/README.md) · [刚体配准参数](../../docs/flirt/README.md)

