### 字典学习

[流式十人复测](streaming.json)中的 `stream` 为优化前，`stream2` 为优化后。`paired_before_after` 先逐人计算修改前后的 GPU 耗时比再取中位数。8 个原子的流式路径和数组路径都使用兼容 LARS 的 CUDA 求解器，仍分别测量 HDF5 和内存输入。

两项测试都在每位受试者的 BOLD 前景内用 NumPy `default_rng(0)` 无放回抽取 512 个体素。按抽取顺序取出各体素的全部 184 帧，得到 512 × 184 的 float64 矩阵。每帧在 512 个体素间做标准化，标准差为零时分母取 0.1。每次拟合 8 个原子，每批 32 行，L1 惩罚为 1，随机种子为 0，最多训练 3 轮，可提前停止。

| FNIT 入口 | 与参考端共享的输入 | 计时范围 |
| --- | --- | --- |
| `FNIT_dictionary_learning` | 内存中的 NumPy 矩阵 | CPU 复用 scikit-learn，CUDA 直接读取内存矩阵，用 PyTorch float64 拟合。8 原子的标准协议走兼容 LARS，参考端始终为 scikit-learn。见[十人实测](../gpu3_1213/README.md) |
| `FNIT_dictionary_learning_streaming` | `bold_projected.h5` 中的 `data` | 两端均从打开 HDF5 开始。FNIT 用 PyTorch CUDA float64，每块至多 4096 行，稀疏求解最多 1000 步。当前小矩阵可整体载入显存 |

抽样和创建共享文件在计时前完成。参考端调用 [scikit-learn MiniBatchDictionaryLearning](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.MiniBatchDictionaryLearning.html)，使用 `fit_algorithm="lars"` 和 `transform_n_nonzero_coefs=1`，仅读取拟合所得的 `components_`。两端都对每个原子跨帧去均值，再除以整个字典的均方根，计时包含写出 `native.npy` 和 `fnit.npy`。两个字典均为 8 × 184，比较前按原子相似度一一匹配并校正符号。结果仅反映单人时序矩阵的字典拟合。更多参数、调用方法和文献见[字典学习说明](../../docs/dictionary_learning/README.md)。
