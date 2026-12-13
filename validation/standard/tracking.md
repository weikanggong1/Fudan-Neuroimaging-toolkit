### 局部扩散模型与追踪

两项缩减任务都使用原始 DWI 中央 8×8×8 体素及全部采集方向。取各轴中点向下取整后减 4 为起点，保留裁剪后的真实空间坐标。512 个体素的平均 b0 必须均为正。掩膜仅限定计算范围，未标注解剖结构。梯度使用该次扫描的 `bval`、`bvec`，未做运动和畸变校正。

| 函数 | 原软件调用与配对参数 | 比较目标 |
| --- | --- | --- |
| [FNIT_bedpostx](../../docs/bedpostx/README.md) | `xfibres_gpu --nf=2 --model=1 --nospat --fudge=1 --burnin=200 --njumps=200 --sampleevery=10 --seed=8665904`。双纤维球棍模型，按体素初始化，自动相关性判定权重为 1。预热 200 步，再走 200 步，每 10 步保留一次，共 20 个样本 | 后验均值图 `f1`、`f2` 为纤维分数，`d` 为扩散系数，`S0` 为基线信号。原版计入 split_parts_gpu、xfibres_gpu、merge_parts_gpu 和均值、方向图生成。两个实现都写出后验与方向图 |
| [FNIT_probtrackx2](../../docs/probtrackx/README.md) | `probtrackx2_gpu --opd -P 512 -S 80 --steplength=0.5 --cthr=0.2 --fibthresh=0.01 --rseed=12345`。中央 2×2×2 个种子体素各采样 512 次，最多 80 步，步长 0.5 mm，方向余弦阈值 0.2，纤维分数下限 0.01 | 逐体素路径计数 `fdt_paths`。两端读取同一份 xfibres_gpu 后验，准备命令、耗时以及文件 SHA-256 单列在 `preparation.json`，不计入追踪耗时 |

两端均固定随机种子，但随机数序列和采样算法不同。后验均值与路径密度反映这次局部采样的数值一致性，不能据此判断全脑连接组质量或长链收敛。完整参数、原实现和文献见两个函数页及 FSL [BEDPOSTX](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/bedpostx.html) 和 [ProbtrackX](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/probtrackx.html) 指南。
