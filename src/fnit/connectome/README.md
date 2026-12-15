# Connectome 模块

用户入口、BIDS 输入、单/多 atlas 命令、输出结构和真实数据对照集中在[功能文档](../../../docs/connectome/README.md)。

`UKBConnectome_pipeline.run_bids()` 处理原始 BIDS DWI/T1；`UKBConnectome_pipeline.__call__()` 接收已校正 DWI。`pipeline.py` 负责响应、FOD、解剖、追踪与多 atlas 矩阵；`bids.py` 负责选片及 TOPUP/EDDY/recon-all 阶段复用。逐算子的独立验证保留在 [`validation/connectome/`](../../../validation/connectome/) 中。

当前 `tracking.py` 使用 PyTorch 在所选设备上完成 iFOD2/ACT 追踪。流线及接受的播种点直接以 RAS 毫米坐标返回，SIFT2 和精准 FA 采样从内存读取流线。MRtrix3 仅用于独立验证。详见[追踪算子说明](../../../docs/connectome/TRACKING_OPERATORS.md)和[校正 DWI 至四类连接矩阵的十人对照](../../../validation/standard/expanded/connectome117/independent/README.md)。
