# TorchInvWarp

在 `reference` 指定的输出网格上求 FSL dense 或 FNIRT 三次样条 pull 场的反场。常用场景是把 MNI 网格上的 diffusion→MNI 组合场反转到 diffusion 网格，再用 TorchApplyWarp 重采样 MNI 掩膜。经全网格验证的仿射稠密场使用解析反矩阵并在场外延续同一变换。其余输入先用 PyTorch 固定点求逆。FNIRT 系数场在四轮后仍未收敛且预算允许时改用分片线性求逆。该路径的 `qc["solver_converged"]` 记录分片求解状态，`qc["converged"]` 还要求实际返回场通过全网格三线性回代。FNIT 未复现 FSL 的拓扑约束。

```python
from fnit import TorchInvWarp

result = TorchInvWarp(device="cuda:0").run(
    reference="/data/nodif_brain_mask.nii.gz",  # diffusion 输出网格
    warp="/data/diff_to_MNI_warp.nii.gz",  # MNI 网格上的前向 pull 场
    output="/data/MNI_to_diff_warp.nii.gz",  # diffusion 网格上的反向三分量位移场
)
```

`result.image`、`result.valid_fraction`、`result.qc` 分别为反场、原场网格有效比例和收敛信息。命令行 `fnit invwarp --ref ... --warp ... --out ... --rel --device cuda:0` 对应 FSL `invwarp --ref=... --warp=... --out=... --rel`。完整参数、真实 DWI 对照和示意图见[功能页](../../../docs/invwarp/README.md)。
