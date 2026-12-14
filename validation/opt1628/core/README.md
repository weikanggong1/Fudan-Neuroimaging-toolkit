# 连接组与功能像的分步复验

2026 年 12 月 14 日，以 d230979a 和本次源码交替处理 OpenNeuro ds000114 的 ses-test。依次交换每名受试者的新旧版本执行顺序。时间列为各版中位数，倍数按每人前版除以本版后取中位数。[脱敏回执](results.json)保留源码、脚本和输入摘要与逐人计时。共享设备上的单轮波动不代表稳定端到端收益。

| 范围 | 人数 | 前版 | 本版 | 配对倍数 | 更快人数 |
|---|---:|---:|---:|---:|---:|
| 5TT 五组织分类 · 毫秒 | 10 | 4.903 | 1.737 | 2.853× | 10/10 |
| 灰白质界面 · 毫秒 | 10 | 2.814 | 1.562 | 1.807× | 10/10 |
| 84 区重编码 · 毫秒 | 10 | 1.500 | 0.647 | 2.332× | 10/10 |
| T1w 最终重采样与保存 · 秒 | 10 | 8.479 | 6.308 | 1.333× | 10/10 |
| MNI 最终重采样与保存 · 秒 | 2 | 88.339 | 62.368 | 1.416× | 2/2 |
| 91k CIFTI 组装与保存 · 秒 | 10 | 7.010 | 5.783 | 1.207× | 10/10 |

## 输入、精度与测时范围

- 连接组使用十份同源的 aparc+aseg，独立 MRtrix3 参考沿用[既有三项评测](../../connectome_1213/README.md)。H200 同一张卡逐一同步，每项每版预热一次，再取三次中位数。输入已在设备上，计时包含算子校验，不含解压、上传和写盘。5TT 用单个带背景行的查找表和通道广播，灰白质界面采用切片差分保留一侧边界规则，84 区映射表改为一次上传。两版各 30 组逐值等于归档参考，峰值张量分配从 1,140,850,688 降到 805,306,368 字节。未评估追踪、SIFT2 及矩阵。原有追踪仍使用独立构建的 tckgen。
- 体积流程在 CPU 两线程下使用原始 184 帧 BOLD、固定运动及 BBR 变换、真实 T1w 目标网格，奇数例通过 FNIRT 的世界坐标接口，偶数例通过 SynthMorph 接口。两例 MNI 另加同源的稠密变换，均经 FNIRT 接口。新路径在读取后使用私有影像头传递 BIDS TR，在第一次写出前固定单位，省去再次解压和压缩。包含采样与保存，排除重新估计上游变换。T1w 10/10、MNI 2/2 的完整压缩文件、体素、仿射和头信息逐项相同。MNI 是同一批中的两例，不能加到分母。两例的前版与本版分别为 88.840 与 62.840 秒、87.838 与 61.896 秒。
- 表面流程复用同一批真实左、右 fsLR32k GIFTI 和 MNI BOLD。一次组装脑模型轴，按 8 帧一块检查所有体素的有限性，保留脑区及 x 优先体素顺序。CPU 两线程，含读取和写盘。10/10 人全部 184 × 91,282 个值、脑模型轴、时间轴及元数据与存档一致。新旧 CIFTI 文件逐字节相同。未重新计算上游表面配准或 Workbench 投影。
- fMRI 计时只覆盖相应阶段。完整 fMRIPrep 和完整连接组仍缺独立配对；这次没有替换此前的整条流水线记录。

## 复验

准备原版提交 d230979a 的源码目录和本版源码，将本版 src 放在 PYTHONPATH 首位。使用项目 Conda 环境。两个版本需要相同输入和依赖。基准程序仅在评估时载入前版模块。输入目录结构与既有评估一致，参考只用于事后核验。

- baseline 为前版仓库根目录，含 src/fnit。bids 为原始 BIDS 根目录。
- surface 每人位于 sub-XX/derivatives/sub-XX/ses-test，内含 anat 与 func。func 保留当时的双侧时间序列、dtseries、MNI/T1w 预处理图、运动、BBR 和稠密场。
- hcp 含已校验的 global/templates/standard_mesh_atlases 和 fmriprep 目录。connectome 下按 ten/reference/sub-XX/mri 提供 aparc+aseg.mgz，按 merged/cpu/sub-XX 提供 timing.json、five、interface 和 atlas 的 NIfTI 参考。
- out 必须是新目录，记录每人 JSON，临时图像核对后释放。stage 可选 anatomy、surface、volume。cases 采用从 1 开始的十人编号，默认全部。anatomy 使用当前可见的单张 CUDA 卡。

```bash
# 示例中的目录变量均为使用者已准备的绝对路径
export PYTHONPATH="$candidate_root/src"
tools="$candidate_root/validation/opt1628/core"
for stage in anatomy surface volume; do
  python "$tools/stages.py" --stage "$stage" --baseline "$baseline_root" \
    --bids "$bids_root" --surface "$surface_root" --hcp "$hcp_root" \
    --connectome "$connectome_root" --out "$results_root/$stage"
done
for case_id in 1 2; do
  python "$tools/mni.py" --baseline "$baseline_root" --case "$case_id" \
    --bids "$bids_root" --surface "$surface_root" --hcp "$hcp_root" \
    --out "$results_root/mni$case_id"
done
```
