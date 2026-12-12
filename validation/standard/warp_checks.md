### 变形场质量核查

```bash
# RUN 为一次标准评估的输出目录。分批评估时，可传入含 batch1 到 batch5 的父目录。
python -m validation.standard.warp_checks "$RUN" --out warp_checks.json
```

程序核对两端已保存输出的 SHA-256、网格与有限值，读取已配对的记录，逐例和汇总指标写入 `--out` 指定的 JSON。未指定 `--out` 时仅打印汇总。请检查 `pairs`，尚未生成记录的任务不会纳入分母。

- **FNIRT** 按完整 BOLD 网格分别统计 FNIT 与 FSL 输出的非正 Jacobian 数量、涉及的配对数、两端共同出现非正值的位置数，以及默认 [0.01, 100] 范围之外的体素数。强度图相关性高仍可能伴有局部折叠。
- **invwarp** 先确认原始场与头几何推导的仿射相符。把 b0 网格各体素中心映射到 BOLD 体素坐标，三轴均落在 [0, 轴长−1] 内的点计为 `inside`。再向内缩 1 个体素得到 `core`，剩余内缘为 `rim`。其他点归入 `outside`。每区报告两端相对位移向量的欧氏距离，以及分别到同一解析反场的距离，单位 mm。解析反场延伸到场外只作为外推规则对照。FNIT 越界时使用边界位移值，详见 [采样实现](../../src/fnit/applywarp/core.py)及[求逆文档](../../docs/invwarp/README.md)。
- `mean_mm` 按区域内所有体素合并求均值，`median_subject_mean_mm` 先按配对分别求均值再取中位数。`outside_error_fraction` 为场外距离之和占全网格距离之和的比例。第 10 人 DWI 面内分辨率较高，合并统计给该例更大权重。
