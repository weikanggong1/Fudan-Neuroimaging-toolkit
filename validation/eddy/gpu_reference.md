# H200 上的 EDDY-CUDA 参考测量

此处只在独立验证进程中运行 [FSL EDDY](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/eddy/users_guide/index.html)。FNIT 的计算入口和依赖不变。参考程序直接使用 `eddy_cuda diffusion`，跳过可回退到 CPU 的 `eddy` 包装脚本。GPU 版要求 `--nthr=1`。

## 软件与验收

在单独的验证环境按 [FSL 官方说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/install/index.html)安装 Linux x86-64 软件。以下两个包均来自 [FSL 官方渠道清单](https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/linux-64/repodata.json)，使用前核对大小、包 SHA-256 和包内 `info/paths.json`。仓库不包含原软件文件。

| 包或文件 | 字节 | SHA-256 |
|---|---:|---|
| [fsl-eddy-cuda-2602.0-h1a432fe_2.conda](https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/linux-64/fsl-eddy-cuda-2602.0-h1a432fe_2.conda) | 112307341 | `578ab128353f240284a726323b41197a6908e6f3ffbf1fb055f58455e81e20d3` |
| `bin/eddy_cuda` | 263697024 | `7776ee201ef3a9827b5ccb5c8b70159b26faef9605d179791390075735d6b29b` |
| [fsl-cudabasisfield-2.0.0-hfcbabe4_1.conda](https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/linux-64/fsl-cudabasisfield-2.0.0-hfcbabe4_1.conda) | 468015 | `d8ccec0f09df046d70ab9eac044c0205d7edd23d5c9ba3610affdc5c13e2610c` |
| `lib/libfsl-cudabasisfield_cuda.so` | 1130208 | `c39d2419a86ecd13526392537f94e3cd30254b09860c97c7bada0e60193644f2` |

在项目环境中，将独立验证环境的 `bin` 加到 PATH，并配置其运行库。先用 `ldd "$(command -v eddy_cuda)"` 核对组件。设置 `CUDA_VISIBLE_DEVICES` 为一张预留 H200 的物理编号。验证脚本按该编号查询 UUID，并用 UUID 限制参考进程的可见设备。脚本核对可执行文件 SHA-256，使用 `nvidia-smi` 按进程号采样显存，只记录本次调用。缺少 GPU 采样、运行异常或对照协议不匹配时不能通过审核。采样最大值可能低于瞬时峰值。

## 运行和核对

* [原十人](../standard/dwi10/README.md)和[新四人](independent_1213/README.md)都可以从公开原始数据准备输入。单人、单函数均支持，使用新目录以保留已有回执。
* [两轮独立入口](optimizations/20261213_h200/README.md)给出了 6 个共同输入、运行参数、原始命令及评分脚本。原版时间包含进程启动、读写、CUDA 初始化和计算，排队和计分另计。首次运行可能包含驱动编译时间。FNIT 计同步 API 用时，含读写。
* [核对已发表的 14 个 FNIT 回执](verify_cuda14.py)专用于已有的[候选版本](../../docs/eddy/one_20261213/paired.json)。分组 `old`、`new` 分别指原十人和新四人。输入目录、候选目录和 EDDY-CUDA 目录下均按 `分组/编号` 存放。核验程序逐例重算哈希，检查发布版本源码、计时驱动、6 个输入、9 个科研输出、QC、命令、官方 GPU 设备和 4 个原版输出。单例通过后写入 `verified.json`，仅当全部 14 人通过时 `complete=true`。全新候选复测请用上方两组的独立入口。

```bash
# 在仓库根目录执行。三个目录按上述分组放置，各自对应数据、已测 FNIT 和新原版。
export PYTHONPATH="$PWD/src:$PWD"
python -m validation.eddy.verify_cuda14 \
  --data "$benchmark_root/data" --candidate "$benchmark_root/fnit" \
  --reference "$benchmark_root/eddy_cuda" --out "$benchmark_root/checked" --watch 10
```

`--watch` 为等候其余参考回执的轮询间隔，单位秒。省略时只审核一次，数据不完整则以非零状态结束。结果按个体先计分，脑内误差和 Pearson r 使用算术平均。时间与逐人比值分别取中位数。异常切片对 FSL 计 TP、FP、FN，再汇总算阳性 Dice。个体协议不可跨版本合并。原理见 [Andersson 与 Sotiropoulos，2016](https://doi.org/10.1016/j.neuroimage.2015.10.019) 和 [EDDY 源码](https://git.fmrib.ox.ac.uk/fsl/eddy)。
