# FIRST 皮层下结构分割

`fnit.first` 从已去颅骨、校正过偏场的 T1 加权脑图拟合 15 个皮层下结构。输出包括 T1 原空间标签图、每个结构的三角网格、体素数、体积和拟合质控。计算使用 FNIT 原生 CUDA 配准、形状拟合和组织分类，无须运行 Oxford 的可执行程序。

```bash
FNIT_first --input "$T1_BRAIN" --resources "$FIRST_DATA" --out "$OUTPUT_DIR"
```

参见[输入、参数、算法与参考命令](../../../docs/first/README.md)和[同输入真实数据验证](../../../validation/first/README.md)。
