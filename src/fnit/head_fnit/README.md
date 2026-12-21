# FNIT_Head_fnit

静息态默认回归 WM、CSF、6 个刚体参数和 6 个一阶差分。MNI、fsLR、CIFTI 和 FC、振幅都基于回归后时序。批次请使用新目录。详见[模型、文件位置与两例验证](../../../docs/head_regress/README.md)。

从单次 BIDS 访视生成原空间、标准空间和皮层结果。三维 TOF 可复用已有 T1 解剖结果。

联影 3 T 与 5 T 沿用厂商磁化率图。非联影有定量幅相时可用[纯 FNIT 重建](../../../docs/head_qsm/RECONSTRUCTION.md)。厂商 QSM 与同名 JSON 放在 supplemental 对应访视的 scanner 子目录。先在 DICOM 转换阶段核验单位，再用新批次运行。FNIT 统一输出 ppb，只在输入为 ppm 时乘以 1,000。表格采用侧脑室 CSF 归零后的脑区中位数。影像缺失时保留 nan，有图但无法核实单位时停止并提示重新转换。详见[访视说明](engine/SESSION.md)。

[接口、参数和验证](../../../docs/head_fnit/README.md) · [测量表](../../../docs/head_fnit/SCHEMA.md) · [MRA 对照](../../../validation/head_fnit/COMPARE_ORIG.md)

[TOF 模型、参数与三空间对照](../../../docs/head_fnit/MRA.md)
