# MMORF 真实数据验证

[返回功能说明](../../docs/mmorf/README.md)

## MMORF GPU 独立评测

[ds003138 独立四人逐例结果](ds003138-gpu.csv)已通过同卡复核，耗时比中位数 38.07×。开发两人和预留两人分别统计。

[标准组 10 人逐例结果](ds000114-gpu.csv) · [计时、精度和示例脑图](../../docs/mmorf/README.md#5-最新精度和运行时间)。十人均在同一张 H200 上与官方 1.0.1 GPU 版本完成配对，逐人耗时比中位数 32.95×。

[独立评测入口](../standard/independent/README.md#一键执行)分别准备 ds003138 的 4 人并运行原版 GPU 与 FNIT，[原网格扩展入口](../standard/expanded/README.md#运行方法)从 ds000114 的 10 人 71 帧 DWI 开始。两端共用分组后的标量、张量和单位矩阵。命令、二进制摘要和资源来源见[官方 GPU 程序](../standard/independent/README.md#mmorf-原版对照)。

以下命令适用于已有 `ready.json` 和经校验两组输入的工作目录。所有原版输出和计时都写入新的 GPU 目录，脚本根据已核验的输入重建命令，不执行历史回执里的命令。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export CUDA_VISIBLE_DEVICES=0
export FNIT_MMORF_CUDA="$FSLDIR/bin/mmorf_cuda"
input_root="$PWD/benchmark/mm"  # 每人一份 ready.json 和 mov、ref
result_root="$PWD/gpu-replay"   # 仅写新目录
selection=(--cases 1 2 3 4)
# 对已有 ds000114 的独立输入，换用下列两行
# input_root="$PWD/benchmark/old"
# selection=(--regression --cases 01 02 03 04 05 06 07 08 09 10)
for phase in native gpu score; do
  python -m validation.standard.independent.mm "$phase" --root "$input_root" \
    --reference "$result_root/reference" --out "$result_root/fnit" "${selection[@]}" || break
done
python -m validation.mmorf.gpu_summary --inputs "$input_root" \
  --reference "$result_root/reference" --candidate "$result_root/fnit" \
  --out "$result_root/audit" "${selection[@]}"
```

`native` 运行官方 GPU 程序，`gpu` 运行 FNIT，`score` 核验同主机、同卡及全部输入输出后评分。`--cases` 可只填一人。`--regression` 选择 ds000114 冻结输入格式，其余使用 ds003138 的 52 帧双壳分组。每人的 `native.json`、`timing.json` 和 `paired.json` 分别记录原版、FNIT 和配对结果。已有输入目录中的旧计时不会用于新配对。

汇总脚本独立重读原图和回执，重新计算全图及前景误差，拒绝缺失、非有限值、同文件自比及重复采集。每人一行写入 `cases.csv`，`summary.json` 给出全组及分组统计。把汇总命令的 `--out "$result_root/audit"` 换成 `--progress` 可只读统计已写出的回执数。原版全程包含启动与读写，FNIT 全程含调用和读写，两端均排除共享输入准备及评分。时间与原版/FNIT 时间比各取中位数，精度指标按人等权平均。显存为 FNIT PyTorch 分配器记录的字节。

## 历史多标量模板配准

[`report.public.json`](report.public.json) 记录一例真实 T1w、DTI FA 和 FSL 六通道 tensor 的双标量联合注册。FNIT 和官方 MMORF 0.3.2 使用相同图像、模板、五级计划以及相同的 FSL scaled-mm 矩阵。FNIT 的第二组 FA 矩阵由内部 PyTorchFLIRT 自动估计，再导出给官方配置。两组标量权重均为 0.5。报告分别给出线性、非线性和含写盘时间；共享 GPU 测试前后的负载及 FNIT 进程显存上限单独记录。

精度比较包含 warp、Jacobian、warped T1 和 warped FA 的完整 3D Pearson、MAE、RMSE。两张 warped scalar 都使用同一个 FNIT cubic sampler，仅替换 FNIT 或官方估计的 warp，因此采样器和线性矩阵保持不变。报告中的输入路径和病例标识已去除；真实 NIfTI 不随包分发。

## FNIT 运行

以下命令中的路径对应一例真实数据。`--mov-scalar` 与 `--ref-scalar` 按出现顺序成对；`AUTO` 表示该组缺失线性矩阵，由 PyTorchFLIRT 估计。`--memory-fraction 0.24` 对一张 H100 PCIe 约为 19.1 GiB 的进程上限，脚本记录运行前后的全卡占用。

```bash
PYTHONPATH=src python validation/mmorf/measure_real_multiscalar.py \
  --mov-scalar t1_brain.nii.gz \
  --ref-scalar MNI152_T1_1mm_brain.nii.gz \
  --mov-scalar dti_FA.nii.gz \
  --ref-scalar FSL_HCP1065_FA_1mm.nii.gz \
  --mov-tensor dti_tensor.nii.gz \
  --ref-tensor FSL_HCP1065_tensor_1mm.nii.gz \
  --aff-mov-scalar t1_to_MNI.mat \
  --aff-mov-scalar AUTO \
  --aff-mov-tensor FA_to_MNI.mat \
  --output-dir fnit_multiscalar \
  --device cuda:0 \
  --memory-fraction 0.24
```

`--mov-tensor` 和 `--ref-tensor` 是 `[X,Y,Z,6]` 的 FSL 张量；`--aff-mov-tensor` 映射 moving tensor 到第一张 reference scalar。未给的 reference 模态矩阵在同网格时为 identity。脚本在目录内生成 MMORF 结果、`mmorf_report.json` 以及额外的 `mmorf_benchmark.json`。

## 官方命令与配对比较

将 `mmorf_report.json` 中 `linear_alignment.moving_scalar[1].matrix` 写为 `FA_auto.mat`，按[功能页示例](../../docs/mmorf/README.md)准备官方 `multimodal.ini`，运行：

```bash
FSLOUTPUTTYPE=NIFTI_GZ "${FNIT_MMORF_CUDA:-mmorf_cuda}" --config multimodal.ini
```

此处使用现行 CUDA 程序检查同类配置。历史报告来自 0.3.2，版本与当前程序不同。官方产物为 `official_warp.nii.gz` 和 `official_jacobian.nii.gz`。生成逐体素比较与两个官方 warp 的匹配采样输出：

```bash
PYTHONPATH=src python validation/mmorf/compare_real_multiscalar.py \
  --fnit-dir fnit_multiscalar \
  --official-dir official_multiscalar \
  --mov-t1 t1_brain.nii.gz \
  --mov-fa dti_FA.nii.gz \
  --ref-t1 MNI152_T1_1mm_brain.nii.gz \
  --device cuda:0 \
  --memory-fraction 0.24 \
  --output comparison.json
```

输出 `comparison.json` 给出数值与 shape/affine/dtype 合同；`official_multiscalar/sampled_T1.nii.gz` 和 `sampled_FA.nii.gz` 用于重建对照图。`plot_mmorf.py` 绘制同网格、同显示范围的 T1 与 FA 切片。`SHA256SUMS` 校验当前公开报告、脚本和图。
