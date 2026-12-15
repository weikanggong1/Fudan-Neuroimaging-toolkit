# 默认 CUDA 重建的单例复测

2026-12-15 · [使用说明](../../../../docs/recon_all/README.md) · [逐步计时、代码摘要和指标](results.json) · [上一版记录](../standalone/README.md)

`FNIT_recon_all` 的单人和批量入口现在只执行 CUDA 网格重建。省略 `backend` 即可，显式指定 `mesh` 仍兼容。旧的 `native`、`python`、分阶段后端及原生程序目录参数已移除。更早的实现和历史运行方式见[切换前的版本](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/a1e66d96f56bfe487965e641d14c519974f30aba)。

## 同一幅原始 T1w 的三次记录

在 [OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 sub-06、ses-test 访视上，从空目录运行。从调用进程启动计到退出，包含输入输出、资源核验和几何检查，离线评分另外执行。每次使用一张 NVIDIA H200 和 4 个 CPU 线程。此次默认入口使用另一张 H200。卡的负载、JIT 缓存和跟踪方式不同，单次时间差无法单独归因于代码优化。

| 运行方式 | 墙钟，秒 | aseg 宏 Dice | aparc+aseg 宏 Dice | DK68 宏 Dice |
|---|---:|---:|---:|---:|
| 原显式 mesh 入口 | 86.471 | 0.995436 | 0.912800 | 0.868745 |
| 移除混合后端的候选，含系统调用跟踪 | 99.055 | 0.995436 | 0.912800 | 0.868745 |
| 当前公开命令，无后端参数 | **81.707** | **0.995436** | **0.912800** | **0.868745** |

本次 Python API 用时 80.058 秒，PyTorch 显存峰值分配 15.30 GB、保留 18.15 GB。使用 FP32、TF32 和既有 FP64 几何计算。FreeSurfer 8.2.0 同输入的存档用时 5,735.363 秒，跨环境耗时比约为 70.2 倍。算法和执行环境不同，该比值不能当作同机等价实现的加速比。

| 环节 | FNIT 秒数 |
|---|---:|
| 资源预检 | 4.420 |
| 输入和标准网格转换 | 3.018 |
| SynthSeg | 1.520 |
| 解剖预处理 | 9.886 |
| 辅助分割 | 19.152 |
| 白质处理 | 2.541 |
| 拓扑处理 | 3.015 |
| 表面精修 | 1.361 |
| 球面配准 | 4.325 |
| DK 分区 | 1.610 |

上表列出部分环节。完整计时见 JSON 的 `stage_seconds`。各个原版步骤与固定网格算法无法逐一对应，原版仅列已有的全程时间。

## 输出与差异

重建完成后校验原始输入、独立参考完成记录及 261 项参考文件的 SHA-256。标准 138 项均包含在 261 项扩展输出中。双侧几何检查、261 项离线兼容性检查和连接组只读输入检查均通过。未运行新的连接组或表面 fMRI 全流程。表面投影仍需 Workbench 和同一网格的双侧中层面，详见[表面输入说明](../../../../docs/fmri/surface.md)。

与切换前显式选择 mesh 的输出比较，260 个文件逐字节相同。`mri/orig.mgz` 的体素、仿射和主头相同。两次[离线评价](../../../../tools/evaluate_recon_gpu.py)只有评价耗时字段不同。此处确认的是既有网格算法的复现情况。已移除的混合重建和 FreeSurfer 在拓扑搜索等步骤使用不同算法。

| 对照分割 | 区域数 | 宏 Dice |
|---|---:|---:|
| aseg.presurf | 37 | 0.999958 |
| aseg | 37 | 0.995436 |
| ribbon | 4 | 0.951337 |
| aparc+aseg | 103 | 0.912800 |
| wmparc | 171 | 0.899471 |
| aparc+aseg 中的 DK 皮层区 | 68 | 0.868745 |

宏平均排除背景。单侧出现的非零标签计零。DK 取左右各 34 区。上排为原版，中排为 FNIT，青线和橙线标出白质面和软脑膜面。下排标红的是体素标签差异。

![同一人的三视图、双层表面与体素分区差异](sub06.png)

**单人用时低于 300 秒，DK68 仍低于 0.99。** 这一次只测试同一人，未扩到十人。[误差分解](../../../recon_all/dk_error_decomposition.py)显示，皮层覆盖范围少 24,098 个体素、多 26,298 个体素。重叠范围内另有 27,815 个体素分区不同。若只更改皮层区名，保持当前皮层体素集合不变，这一例的宏 Dice 理论上限是 0.964703。后续还需要改善皮层边界。

## 复现与依赖核对

依照[资源说明](../../../../docs/recon_all/README.md#resources)准备权重和图谱。正式复测调用了已注册的 `fnit.api_cli.FNIT_recon_all` 函数，参数与下列命令一致。

```bash
FNIT_recon_all "$input_t1w" "$empty_subject_directory" \
  --weights-dir "$weights_directory" --assets-dir "$mesh_directory"
```

本次程序审计记录了直接启动的系统工具，未见原软件命令。另一次 99.055 秒的候选运行使用 Linux strace 跟踪整个进程树，核查了 116 项固定资源。首轮未归类的十项均来自 HPC-X 的 MPI、UCX、UCC 运行库及配置，加入核实的具体路径后[文件访问审计](../../../../tools/audit_mesh_native.py)通过。该次未发现原版程序、原版动态库或同一人的外部参考参与计算。两次审计范围见 JSON 的 `default_run_program_guard` 和 `prior_audited_run`。

FNIT 保留了参考 FreeSurfer 算法改写的实现、模型、模板和图谱。固定拓扑网格省略原版遗传搜索，GCA、缺陷掩模和球面配准仍有近似。`complete_recon_all=false` 在网格报告中保留。输出文件齐全不能证明数值或临床等效。方法来源见[第三方声明](../../../../THIRD_PARTY_NOTICES.md)和 [FreeSurfer recon-all](https://github.com/freesurfer/freesurfer/blob/d932c45/scripts/recon-all)。
