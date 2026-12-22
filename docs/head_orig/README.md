# FNIT_Head_orig

## 输入

从仓库根目录运行，先安装 [FNIT](../../README.md) 并配置[原软件和模板](../../validation/FNIT_Head_orig/reference/CONFIGURATION.md)。以下示例用 `/data/head` 作为项目根目录，请替换路径和被试、访视编号。

- `bids/dataset_description.json` 和 `bids/sub-001/ses-01/` 下的 NIfTI、JSON。全脑 T1w 使用 `*_acq-wholebrain_T1w.nii.gz`，其余模态按实际数据选取。DWI 需配套 bval 和 bvec，静息态 BOLD 使用 `task-rest`。
- `tools/` 放原软件资源。厂商补充图放 `supplemental/sub-001/ses-01/`。生成 IDP 时将 `HEAD_IDP_DIR` 指向已获授权的本地字典目录，未设置时只输出影像及质控等文件。

## 运行

```bash
export HEAD_REFERENCE_ROOT=/data/head
python validation/FNIT_Head_orig/FNIT_Head_orig.py --subject sub-001 --session ses-01 \
  --out "$HEAD_REFERENCE_ROOT/work-orig" --output-root "$HEAD_REFERENCE_ROOT/derivatives" \
  --cpus 8 --compact --execute
```

去掉 `--execute` 可预检。重复运行时会跳过输入和代码均未改变的已验收结果。已有完整归档时，可直接导出到尚未创建的访视目录。

```bash
FNIT_Head_orig --source /data/head/work-orig/sub-001/ses-01 --compact \
  --destination /data/head/derivatives/sub-001/ses-01
```

批量运行时先生成一次被试清单。每个任务使用 8 核、16 GB 内存，依次处理一人的各次访视。按清单提示调整数组范围和偏移量，每组最多 1,000 人。以下示例共 1,250 人。

```bash
python validation/head_batch.py --project /data/head --plan
sbatch --array=1-1000 validation/head_array.sh --project /data/head --offset 0
sbatch --array=1-250 validation/head_array.sh --project /data/head --offset 1000
```

## 输出

每次访视交付到 `derivatives/sub-001/ses-01/`。`work-orig/` 保存续跑归档。可用 `FNIT_Head_orig --verify /data/head/derivatives/sub-001/ses-01` 复核。

- `anat/`、`dwi/`、`func/`、`gre/`、`perf/`、`mra/` 按实际采集保存原空间结果。`gre/` 中 QSM 用 ppb，T2* 用 ms，R2* 用 s⁻¹。
- `mni/` 保存标准空间影像。DWI 和 fMRI 为 2 mm，其余为 1 mm。`mni/voxel_files.tsv` 列出各图路径。多壳 NODDI 的 ICVF、ISOVF、OD 全图和骨架图分别在 `mni/dwi/` 和 `mni/tbss/`。
- 静息态回归后的时序保存在 `func/clean_native.nii.gz` 和 `mni/func/*desc-AROMA_bold.nii.gz`。表面处理完成后另有 `func/surface/fsLR32k/` 和 `mni/func/surface/rest.91k.dtseries.nii`。
- 配置字典后，`idp/*_idp.csv` 的三列为 `UKB field id`、`IDP name`、`Value`。缺失项写 `nan`，静息态连接和振幅逐项列出。
- 打开 `qc/index.html` 查看质控图，`validation/` 保存验收记录。
