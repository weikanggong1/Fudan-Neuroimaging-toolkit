# 2026-12-14 单张 H200 的十人 DK 验证

[重建、原版命令、评分方法和结论](../../../../docs/recon_all/MESH_DK68.md) · [前版结果](../20261214_mesh/) · [分解算法](../20261214_dk_decomposition/README.md)

**单张 H200，10/10 人在 5 分钟内完成，0/10 人的 68 区宏 Dice 达到 0.99。** 十人宏 Dice 中位数从 0.873744 升至 0.879689，10/10 人提高。FNIT 用时中位数 97.28 秒，范围 76.56–124.14 秒。原版中位数 3702.32 秒，逐人加速比中位数 38.22×。固定当前 DK 体素范围时，即便能任意重标，理论上界中位数也只有 0.967306。达到目标需要同时改进表面定位和解剖分区。

这是 `FNIT_recon_all(..., backend="mesh")` 的结果。该配方使用个体形变的固定网格，跳过逐缺陷有序遗传搜索。每例均生成 261 份科研文件，含标准 138 项。严格逐文件比较有 36/1380 项达到原版一致性要求，不能据此认定整个流程等价。数据见[逐人结果](subjects.csv)、[从高到低的 68 区](regions.csv)和[分步计时与 680 项原始分数](summary.json)。

## 如何读取

- [subjects.csv](subjects.csv) 每行一人。时间为秒。`ref` 为原版，`before` 为前版通过质控的一次，`after` 为新版，`x` 为原版除以新版，`x0` 为原版除以前版，`xchange` 为前版除以新版。`peak` 单位为 MiB。`strict` 为 138 份标准文件中通过原版一致性检查的数量。`dk` 为 68 区等权，`all` 为 aparc+aseg 的所有非零标签，`aseg`、`wm`、`ribbon` 各取该文件非零标签宏 Dice。`ribbon_binary` 仅取 3、42 的并集。`white` 和 `pial` 为双向最近点平均距离，`thick` 为 68 区厚度平均绝对误差，单位 mm。后缀 0 表示前版。`control_s`、`dk_control` 为仅更新表面与分类的对照。每人三套结果与同一份原版参考配对。
- [regions.csv](regions.csv) 按新版跨人中位数降序。`diff` 是两列中位数之差，`paired_delta` 是逐人变化的中位数。各误差列是十人合计体素数。共同区域的一次错分同时影响来源与目标的 Dice。不能把各区误差相加当作错误体素总数。`ref_to_neighbor` 为参考属于本区而候选被分到最常混淆区的体素数，`neighbor_to_ref` 为反方向。
- [summary.json](summary.json) 提供前版、对照、新版的每人 68 区向量。按 `label_ids` 查表。`cases[].current_s` 为各阶段秒数，`cases[].before` 和 `after` 为覆盖范围和分区误差分解。`current_recon_module_digest` 对重建目录中按文件名字典序排列的直接子文件 `*.py` 字节串连接后取 SHA-256。`source_sha256` 给出三个改动模块各自的摘要。
- [boundaries.png](boundaries.png) 为第 1 人局部切片。图中不参与评分的切面选择仅用于展示边界。
