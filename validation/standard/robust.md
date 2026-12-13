### 刚体配准与原版 CPU 对照

通过 `--device cuda:0` 在 GPU 上构建图像金字塔、执行插值、生成解析方程并求解 QR。单独测试本函数时可加 `--ordered-cpu-irls`，仅将稀疏选点形成的紧凑回归系统交给 CPU 保序求解，该混合路径单列。原有 `--device cpu` 保持不变。详见[十人复测](../gpu3_1213/README.md)。

[FNIT_mri_robust_register](../../docs/robust_register/README.md) 读取同一批受试者的原始 T1w。每例以第 1 人的图像为目标，第 1 人自身改用第 2 人。双方都以质心初始化，在最大边小于 96 体素的金字塔层进行 6 参数刚体配准。Tukey 饱和阈值为 50，每层最多更新 5 次，变换距离停止阈值为 0.01。该项仅检验粗层变换估计，不含全分辨率精配准、仿射阶段或图像重采样。

```bash
mri_robust_register --mov moving.nii.gz --dst fixed.nii.gz --lta native.lta \
  --sat 50 --maxsize 96 --maxit 5 --epsit 0.01 -verbose 0

# 可在已安装并授权 FreeSurfer 的 CPU 主机上独立生成整组参考。
python -m validation.standard.robust --data "$DATA" --out "$FS_REFERENCE"
```

`--data` 指向同一数据根目录，`--out` 指向独立参考目录，可加 `--subject sub-06` 单独运行。每例保留原版命令日志、LTA 和计时回执。另一台主机运行时，向主程序传入 `--fs-reference "$FS_REFERENCE"`。跨主机耗时分别报告。两端的输入 SHA-256、输出完整性及 LTA 的源和目标几何均须匹配。

两份 LTA 将同一组源图 scanner RAS 坐标映射到目标空间。沿三个体素轴从首至末各均匀取 5 点，共 125 个位置，报告变换后位置间欧氏距离的均值、均方根、99 分位和最大值，单位 mm。它们衡量变换差异，不能代表解剖标志点误差。原始算法与文献见 [FreeSurfer mri_robust_register](https://surfer.nmr.mgh.harvard.edu/fswiki/mri_robust_register)。
