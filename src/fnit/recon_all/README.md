# FNIT 单幅 T1w 重建

[公共入口](native_free.py)和[多被试调度](batch.py)共用 [CUDA 网格流程](mesh_profile.py)。`FNIT_recon_all` 从原始 T1w 和已核验的资源生成[261 项文件](mesh_outputs.py)，包括[标准 138 项](expected_outputs.py)，并独立核查双侧表面。单例报告写入 `fnit-native-free-run.json`。原软件输出只在独立对照时使用。

[使用说明](../../../docs/recon_all/README.md) · [单例实测、方法差异与误差](../../../validation/standard/expanded/mesh_default/README.md)

## HEAD 接口

[可选参数、适用条件、调用及同输入验证](../../../docs/head_fnit/NATIVE.md) · [多模态处理与实际用时](../../../docs/head_fnit/README.md)
