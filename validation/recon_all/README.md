# recon-all 验证索引

[2026-12-21 网格重建与厚度十人标准测试](../../docs/recon_all/MESH_THICKNESS.md) · [组级结果与区域误差](optimizations/20261221_thickness/summary.json) · [双侧脑图](optimizations/20261221_thickness/thickness.png) · [独立评分脚本](score_cortical_thickness.py)

当前公开入口只运行 CUDA 网格流程。见[单例 H200 默认参数复测](../standard/expanded/mesh_default/README.md)和[调用说明](../../docs/recon_all/README.md)。下列旧版本记录用于回溯，原混合入口和有序拓扑路线的命令请参照[改版前源码](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/a1e66d96f56bfe487965e641d14c519974f30aba)。

[2026-12-14 单人 GPU 重建和 DK 68 区十人复验](../../docs/recon_all/MESH_DK68.md) · [逐人、逐区和分步结果](optimizations/20261214_dk68/) · [离线分解](optimizations/20261214_dk_decomposition/README.md)

[2026-10-16 cbaffa 两例原始 T1 整例与完成的 v2 事后评估](optimizations/20261016_accelerator-a-1_cbaffa_two_case/README.md)：
两例均退出 0，138/138 项输出齐全，生产网格门通过；严格逐文件诊断为 14/138、23/138。分区 Dice、双向表面距离、脑区统计和局部异常已评估；扩展网格检查仍发现 white/pial 互穿。整体指标等效、受控退化和同环境提速均未判定。

[2026-10-14 f016 两例部分运行与 sub-07 事后评估](optimizations/20261014_accelerator-a-1_f016_partial/README.md)：
sub-07 从原始 T1 完成且 138/138 输出，sub-06 在拓扑阶段失败；两例整体验收与整体指标等效均未判定。该记录绑定旧 f016 科学源码，不代表后续修复版结果。

[2026-10-01 五阶段优化历史整例结果](optimizations/20261001_serial/FINAL_RESULTS.md)：
两例从原始T1和空目录运行，138项均存在。完整命令4242.884→3453.936秒、
4043.589→3712.568秒；同目标H100与4线程，单次共享服务器观察。
对优化前七类标签Dice为1，68区厚度/面积/体积/曲率不变，有序white/pial不变。
MNI三个文件仍有差异；相对官方严格诊断为6/138、2/138，整体指标等效尚未判定。

完整机器报告、两例脑图、双向表面距离和局部异常均在该结果页。
源码、资源与程序SHA见[版本绑定](optimizations/20261001_serial/whole/integrated_main/source_after_main_merge.json)；
[复现脚本](optimizations/20261001_serial/REPRODUCE.md)区分冻结阶段、自产连续链和原始T1整例。
该版白/pial穿越阳性与优化前相同，不以旧的单表面拓扑检查代替互不穿越验收。

## 仍用于差异定位的历史证据

[2026-09-27连续链](python_gpu_port/NATIVE_FREE_CONNECTED_20260927.md)对应早期实现，
其52项缺失和1805.7秒不能代表当前标准流程。
[比较JSON](python_gpu_port/native_free_sub01_20260927/comparison.json)、
[严格138 JSON](python_gpu_port/native_free_sub01_20260927/strict_138.json)、
[旧运行与哈希](python_gpu_port/native_free_sub01_20260927/run.json)
保留为历史排错输入；[阶段移植](python_gpu_port/README.md)和
[门槛说明](python_gpu_port/RELEASE_GATES.md)不因性能通过而降低严格比较标准。
