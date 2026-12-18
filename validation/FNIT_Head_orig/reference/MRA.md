# 3D TOF 血管图

在 anat 中放入一套三维 TOF 幅度原图 `*_acq-TOF_angio.nii.gz` 和同名 JSON。去掉定位、重建投影与非 TOF 图。无合格图时跳过，多套候选时停止，核对后保留一套。已有结构像必须属于同一访视。

## 权重与方法

使用 [VesselBoost v2.0.5](https://github.com/KMarshallX/VesselBoost/tree/3f028bbd6784c8fac82ac872a70aa06de2e162ae) 的网络结构和[作者权重](https://huggingface.co/BrainVascuLab/VesselBoost/tree/f5cdbee052dde4f2a2a270674fd1c8d64dc8e861)。在 tools/mra/VesselBoost/manual_0429 放置原版 26,397,082 字节文件，SHA-256 为 `fb318efe161b0036f2af2585fb282dd92ab45c6f0258422154340f05a2b3ef80`。仅加载张量。运行环境需 PyTorch、NumPy、SciPy、nibabel、Matplotlib 和 scikit-image。代码包不含模型。参见[论文](https://apertureneuro.org/article/123217)。

参考实现使用六自由度 FLIRT 刚体变换。T1 脑掩膜填洞后先膨胀 4 mm、再腐蚀 3 mm，以保留颅底血管。全体积标准化后每块为 64³，每批两块。将响应恢复至原分辨率，限制在有效脑区，阈值为 0.1。26 邻域保留至少 10 个体素的连通域。Lee 细化生成骨架。血管候选图反映算法提取范围，缺少人工真值，模型响应未经概率校准。

## 复用已验收结构像

```bash
python -B extend_mra.py --session "$BIDS_VISIT" --source "$REFERENCE_VISIT" \
  --out "$NEW_MRA_VISIT" --tools "$TOOLS" --threads 8 --device cpu
```

前三项都是以相同 sub-标签/ses-访视 结尾的绝对路径，依次为原 BIDS、已完成的参考归档和独立新输出。tools 为模型及模板根目录。threads 为 1 至 8，device 可选 cpu 或 cuda。保留浮点 32 位计算，CUDA 允许 TF32。

- `mra/` 包括原图、脑掩膜、血管候选、模型响应、骨架、正逆矩阵、T1 叠图和 metrics.csv。度量按原空间体素体积计算。CSV 单独保存研究测量，不占用官方字段。
- `mni/mra/` 通过 TOF 至 T1 刚体矩阵和 T1 非线性场一次重采样到 1 mm。分别保存原图、采集覆盖、血管掩膜和响应。掩膜以最近邻插值。范围外不外推。
- 在 `qc/index.html` 比对三向最大密度投影、T1 和 MNI 叠图。重点检查颅底连续性、边缘伪影和部分覆盖。若未采集 TOF，见 `validation/skipped.json`。
