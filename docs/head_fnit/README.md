# FNIT_Head_fnit

## 输入

按[项目主页](../../README.md)安装 FNIT 和 CUDA 环境，从仓库根目录运行。以下示例用 `/data/head` 作为项目根目录，请替换路径和被试、访视编号。

- `bids/sub-001/ses-01/` 放全脑 T1w 和可用的 T2w、FLAIR、DWI、静息态 BOLD、MEGRE、ASL、TOF 等 NIfTI 和 JSON。DWI 需配套 bval 和 bvec。静息态使用 `task-rest`，无可用场图时记录未做畸变校正。
- `supplemental/sub-001/ses-01/scanner/` 可放厂商 SWI、QSM 等补充图及其 JSON。
- `assets/` 放[模板和模型](../../src/fnit/_release_asset_catalog.json)，`assets/schema/` 放[本地测量表](SCHEMA.md)。也可用 `--schema` 指定其他字典目录。

## 运行

```bash
project=/data/head
CUDA_VISIBLE_DEVICES=0 FNIT_Head_fnit --bids "$project/bids" --subject sub-001 --session ses-01 \
  --assets "$project/assets" --work-root "$project/work-fnit" \
  --output-root "$project/derivatives-fnit" --compact
```

加 `--check-only` 可预检。重复运行时会跳过输入和代码均未改变的已验收结果。更换输入或代码时用 `--batch` 指定新批次名。单卡处理所有访视时，将 `--subject sub-001 --session ses-01` 换成 `--all-visits`。

三卡批量运行时，每张卡处理一组被试。清单可与原软件版共用，已有 `head-visits.json` 时跳过第一行。

```bash
python validation/head_batch.py --project /data/head --plan
for gpu in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$gpu python -u validation/head_batch.py --engine fnit \
    --project /data/head --task "$((gpu+1))" --stride 3 >"/data/head/fnit-$gpu.log" 2>&1 &
done
wait
```

## 输出

每次访视交付到 `derivatives-fnit/sub-001/ses-01/`。`work-fnit/` 保存续跑文件。

- `anat/`、`dwi/`、`func/`、`gre/`、`perf/`、`mra/` 按实际采集保存原空间结果。`gre/` 中 QSM 用 ppb，T2* 用 ms，R2* 用 s⁻¹。
- `mni/` 保存标准空间影像。DWI 和 fMRI 为 2 mm，其余为 1 mm。`mni/voxel_files.tsv` 列出各图路径。多壳 NODDI 的 ICVF、ISOVF、OD 全图和骨架图分别在 `mni/dwi/` 和 `mni/tbss/`。
- 静息态回归后的时序保存在 `func/clean_native.nii.gz` 和 `mni/func/*desc-AROMA_bold.nii.gz`。表面处理完成后另有 `func/surface/fsLR32k/` 和 `mni/func/surface/rest.91k.dtseries.nii`。
- `idp/*_idp.csv` 的三列为 `UKB field id`、`IDP name`、`Value`。缺失项写 `nan`，静息态连接和振幅逐项列出。
- 打开 `qc/index.html` 查看质控图，`validation/` 保存验收记录。
