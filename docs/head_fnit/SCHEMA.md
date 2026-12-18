# 外置测量表

此模块把计算结果写入用户自己的测量表。公开代码按表头之后的行号定位各项，第一行数据的槽位为 0。完整流程需要三张 TSV 表，独立导入 `pipeline` 不会读取测量表。表、图谱、模型和受试者结果均须在获准使用的环境中单独保存。

## 选择数据字典

`FNIT_HEAD_SCHEMA` 指定包含三张表的目录。未设置时使用 `--assets` 指向的目录下的 `schema/`，调用公开入口须显式传入资源目录。运行前会检查行数、编号、顺序、扩散参数和图谱覆盖情况。已验证的部署表还会逐表核对 SHA-256。改变字典或资源后请指定新的 `--batch`，避免将旧结果写到新列中。

下面命令均从仓库的 `src/fnit/head_fnit/engine` 目录执行，使用安装了对应版本 FNIT 的 Python 环境。示例中的目录由调用者提供。

```bash
# 已有授权字典的环境
export FNIT_HEAD_SCHEMA="$MEASUREMENT_DIRECTORY"
python src/measurement_schema.py --check "$FNIT_HEAD_SCHEMA"

# 新项目也可以自行生成匿名表，目标位置应为空
unset FNIT_HEAD_SCHEMA
python src/measurement_schema.py --init "$ASSET_DIRECTORY/schema" --assets "$ASSET_DIRECTORY"
python src/measurement_schema.py --check "$ASSET_DIRECTORY/schema"
```

- `--check` 仅读取指定目录并打印检查结果。
- `--init` 向新目录写入三张表。发现同名表时停止。匿名编号从 100000 开始连续递增，数值列在实际运行后生成。
- `--assets` 指定图谱等资源目录。初始化匿名表时，程序从 `bb_autoPtx/structureList` 读取本地的 27 个纤维束名称。没有这份文件时会生成占位名称，适合检查表格式。运行纤维束追踪前，必须用实际资源在新目录重建表。

## Python 调用

```python
import os
import sys
from pathlib import Path

# 当前目录为 engine，ASSET_DIRECTORY 指向已准备的资源
sys.path.insert(0, str(Path("src").resolve()))
import measurement_schema as schema

assets = Path(os.environ["ASSET_DIRECTORY"]).resolve()
directory = schema.configure(assets)   # 优先读取 FNIT_HEAD_SCHEMA
print(directory, len(schema.files()))  # 三份 TSV，另可提供一份校验清单
print(schema.metadata()["counts"]["scalar"])
```

`schema.initialize(directory, assets)` 可在 Python 中创建匿名表。`schema.configure(assets)` 负责验证并返回实际目录，也会把该目录传给后续 Python 子进程。`schema.row(slot)` 按零起点槽位读取一行，`schema.key(slot)` 返回本地字符串编号，`schema.number(slot)` 返回相应整数。两种编号只供当前字典内部连接使用。

## 文件结构

所有 TSV 文件使用 UTF-8 编码，首行为表头。三份表可带额外列，列名不可修改。

| 文件 | 必需列 | 作用 |
| --- | --- | --- |
| `fields.tsv` | `field`、`title`、`group`、`kind`、`units`、`fmrib_name` | 本地唯一编号、显示名、分组、类型、单位与本地测量名称。保留行顺序、编号和类型。 |
| `dwi_field_map.tsv` | `field_id`、`parameter`、`jhu_label_or_tract` | 主表中的编号、扩散参数、骨架区编号或束协议名称。九个参数各需 48 个骨架区和 27 条束。 |
| `struct_fields.tsv` | `field_id`、`fmrib_name`、`roi_label` | 主表中的编号、解剖统计匹配键、图谱标签。非图谱项可以留空 `roi_label`。 |
| `fields.json`，可选 | `fields_sha256`、`counts.scalar` | 主表 SHA-256 与标量条目数。若含 `tables_sha256`，该对象须按三张 TSV 文件名列出对应 SHA-256。 |

布局共 2347 个槽位，包括 2299 项标量以及供网络等分支使用的槽位。主表按节点、节点对展开网络，最终有 8890 行数据。匿名模式生成的 `*_desc-FNIT_idp.csv` 三列为 `field_id`、`name`、`Value`。现有部署字典沿用其原有表头和文件名。缺失数值写为 `nan`，见 `missing.csv`、`audit.json` 和 `coverage.json`。

匿名表可改写显示名、单位并补充本地结构统计的映射。匿名初始化保留组织图谱统计和辅助对比度标志，未提供具体分区键的结构条目会留空。解剖重建及其原生统计文件正常保存。若需将这些数值加入主表，可在匿名表预留的结构槽位中添加与本地统计一致的键。皮层键由图谱、半球、统计量和分区标签依次用下划线拼接。具体匹配代码见 `src/anat_extended.py` 和 `src/anat_subregions.py`。两个配套表的编号必须出现在主表的标量行中。

## 工作目录与交付

`HEAD` 指向 BIDS 根的父目录，`O` 指向运行目录。完整交付目录默认是 `$HEAD/derivatives/head`，也可用公开入口的 `--output-root` 指向其他目录。暂存目录和交付目录须位于同一文件系统，便于校验后以目录重命名完成交付。指定 `--stage-only` 时只写入运行目录。设置 `FNIT_FIRST_RESOURCES` 指向包含 `first/` 和 `standard/` 的资源目录，`FNIT_MSM_EXTENSION` 指向包含已构建的 FNIT 扩展和对应 SHA-256 文件的目录。子进程从当前 Python 环境解析 FNIT，并继承已有的 `PYTHONPATH`。

本模块只做字典校验、结果关联及导出，无对应外部图像处理命令。核对数据时可逐项检查主表、计算产物和源文件摘要。空表校验仅测试格式，精度和耗时的比较需要使用相同真实输入。
