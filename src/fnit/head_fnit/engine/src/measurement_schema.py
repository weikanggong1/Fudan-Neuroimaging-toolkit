"""Resolve an external measurement schema without loading it at module import.

Slots are zero-based data row positions in fields.tsv, excluding its header.
The engine writes the selected local identifiers only inside the caller's workspace.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

TABLES = ("fields.tsv", "dwi_field_map.tsv", "struct_fields.tsv")
# Fingerprints of an optional existing deployment. Its records are not bundled.
COMPATIBILITY = (
    "9c903cc355d04e354b348c8adb98452f4efc1eec484f19517bb6776158849330",
    "89b123b4432d7fa578072530d2edf9bcb6c8d56d95de3c1912ecfe2f787d4a10",
    "2613a53d450cf5ecfdc145d7b76208458fd21b4e85f74551803705a7cec214c6",
)
PARAMETERS = ("FA", "MD", "MO", "L1", "L2", "L3", "ICVF", "OD", "ISOVF")
AGGREGATES = (1130, 1140, 1160, 1161, 1162, 1182, 1183, 1184, 1235, 1236, 1241)
NETWORKS = (*range(864, 870), *range(2341, 2347))
N_SLOTS = 2347
N_SCALARS = 2299
_active = None
_default = None


def output_root():
    configured = os.environ.get("FNIT_HEAD_OUTPUT")
    path = Path(configured) if configured else Path(os.environ["HEAD"]) / "derivatives/head"
    return path.expanduser().resolve()


def _digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _read_table(file, columns):
    with file.open(encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp, delimiter="\t")
        missing = set(columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{file.name} 缺少列 {sorted(missing)}")
        rows = list(reader)
    if any(None in r or any(x is None for x in r.values()) for r in rows):
        raise ValueError(f"{file.name} 的行列数不一致")
    return rows


def _scalar(i):
    return 7 <= i <= 2297 and i not in (*range(864, 870), 1019, 1020) or 2325 <= i <= 2340


def _validate(root):
    files = [root / name for name in TABLES]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"在 {root} 缺少 {', '.join(missing)}。请用 FNIT_HEAD_SCHEMA 指向已有三张表的目录，"
            "或运行 python src/measurement_schema.py --init <新目录> --assets <资源目录> 建立本地匿名表。"
        )
    hashes = tuple(_digest(p) for p in files)
    rows = _read_table(files[0], ("field", "title", "group", "kind", "units", "fmrib_name"))
    diffusion = _read_table(files[1], ("field_id", "parameter", "jhu_label_or_tract"))
    structure = _read_table(files[2], ("field_id", "fmrib_name", "roi_label"))
    if len(rows) != N_SLOTS or any(not r["title"].strip() or not r["group"].strip() or
                                  (r["kind"] == "scalar") != _scalar(i) for i, r in enumerate(rows)):
        raise ValueError("fields.tsv 的槽位数、类型、组别或标题不符合当前布局")
    if hashes[0] == COMPATIBILITY[0]:
        if hashes != COMPATIBILITY:
            raise ValueError("部署版结构或扩散映射与已确认的主字典不匹配")
    elif any(r["field"] != str(100000 + i) for i, r in enumerate(rows)):
        raise ValueError("自定义字典需采用 --init 生成的匿名编号和行序")
    metadata = {"fields_sha256": hashes[0], "counts": {"scalar": N_SCALARS}}
    manifest = root / "fields.json"
    if manifest.exists():
        supplied = json.loads(manifest.read_text(encoding="utf-8"))
        if (supplied.get("fields_sha256") != hashes[0] or
                supplied.get("counts", {}).get("scalar") != N_SCALARS or
                supplied.get("tables_sha256", dict(zip(TABLES, hashes))) != dict(zip(TABLES, hashes))):
            raise ValueError("fields.json 与当前测量表不一致")
        files.append(manifest)
    identifiers = {r["field"]: i for i, r in enumerate(rows)}
    if len(identifiers) != N_SLOTS:
        raise ValueError("fields.tsv 存在重复编号")
    for file, records in zip(files[1:3], (diffusion, structure)):
        keys = {r["field_id"] for r in records}
        if len(keys) != len(records) or any(k not in identifiers or not _scalar(identifiers[k]) for k in keys):
            raise ValueError(f"{file.name} 存在重复或未定义的编号")
    # Require all diffusion parameters to describe exactly the same ROI set.
    for n, (start, width) in enumerate(((173, 48), (605, 27))):
        block = {identifiers[r["field_id"]]: r for r in diffusion
                 if start <= identifiers[r["field_id"]] < start + len(PARAMETERS) * width}
        names = set()
        for j, param in enumerate(PARAMETERS):
            part = [block.get(i, {}) for i in range(start+j*width, start+(j+1)*width)]
            if any(r.get("parameter") != param for r in part):
                raise ValueError("扩散参数缺失或顺序错误")
            current = {r["jhu_label_or_tract"] for r in part}
            if len(current) != width or "" in current or j and current != names:
                raise ValueError("扩散区或纤维束缺失、重复或不匹配")
            names = current
        if n == 0 and names != {str(i) for i in range(1, width+1)}:
            raise ValueError("骨架图谱编号不完整")
    return root, rows, tuple(files), metadata


def configure(assets=None):
    """Select the external bundle before dispatch and pass its location to workers."""
    global _active, _default
    configured = os.environ.get("FNIT_HEAD_SCHEMA")
    implicit = not configured or (assets is not None and configured == _default)
    if implicit:
        assets = Path(assets) if assets is not None else Path(os.environ.get("O", ".")) / "assets"
        root = assets / "schema"
    else:
        root = Path(configured)
    _active = None
    _active = _validate(root.expanduser().resolve())
    os.environ["FNIT_HEAD_SCHEMA"] = str(_active[0])
    _default = str(_active[0]) if implicit else None
    return _active[0]


def _current():
    if _active is None:
        configure()
    return _active


def path(filename):
    if filename not in TABLES:
        raise ValueError(filename)
    return _current()[0] / filename


def files():
    return _current()[2]


def metadata():
    return _current()[3]


def deployment():
    return metadata()["fields_sha256"] == COMPATIBILITY[0]


def row(slot):
    return _current()[1][slot]


def key(slot):
    return row(slot)["field"]


def number(slot):
    return int(key(slot))


def aggregate(identifier):
    return any(identifier == key(slot) for slot in AGGREGATES)


def _group(i):
    for first, last, group in (
        (7, 56, "ASL"), (58, 81, "rest_volume"), (88, 94, "dMRI"), (95, 104, "rest_volume"),
        (105, 122, "SWI_QSM"), (123, 124, "FLAIR"), (125, 135, "T1w"), (136, 150, "FIRST"),
        (151, 164, "SWI_QSM"), (173, 604, "TBSS"), (605, 847, "AutoPtx"), (848, 852, "T1w"),
        (853, 853, "FLAIR"), (854, 854, "dMRI"), (855, 855, "SWI_QSM"), (856, 861, "rest_volume"),
        (863, 863, "dMRI"), (864, 869, "rest_volume"), (878, 878, "FLAIR"), (879, 1017, "FAST"),
        (1018, 1018, "dMRI"), (1021, 2293, "FreeSurfer"), (2294, 2297, "dMRI"),
        (2341, 2346, "rest_surface"),
    ):
        if first <= i <= last:
            return group
    return "reserved"


def initialize(root, assets=None):
    """Create unlabelled local slots. Read tract names from the user's atlas if present."""
    root = Path(root)
    protocols = Path(assets) / "bb_autoPtx/structureList" if assets else None
    if protocols and protocols.is_file():
        tracts = [x.split()[0] for x in protocols.read_text().splitlines()
                  if x.strip() and not x.lstrip().startswith("#")]
        if len(tracts) != 27 or len(set(tracts)) != 27:
            raise ValueError("结构列表应包含 27 条互不重复的纤维束")
    else:
        tracts = [f"tract_{i:02d}" for i in range(1, 28)]
        print("未找到结构列表，仅预留纤维束槽位。运行追踪前请使用实际模板重建空表。")
    root.mkdir(parents=True, exist_ok=True)
    if any((root / name).exists() for name in (*TABLES, "fields.json")):
        raise FileExistsError("请指定不含测量表的新目录")
    def save(index, header, rows):
        with (root / TABLES[index]).open("x", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp, delimiter="\t", lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
    def fields():
        for i in range(N_SLOTS):
            kind = "scalar" if _scalar(i) else "network" if i in NETWORKS else "reserved"
            name = f"slot_{i:04d}"
            if 7 <= i <= 56:
                name = f"roi_{(i-7)%25+1:02d}"
            yield 100000+i, f"slot {i:04d}", _group(i), kind, "", name
    def diffusion():
        for start, regions in ((173, list(range(1, 49))), (605, tracts)):
            for j, parameter in enumerate(PARAMETERS):
                for k, region in enumerate(regions):
                    yield 100000+start+j*len(regions)+k, parameter, region
    save(0, ("field", "title", "group", "kind", "units", "fmrib_name"), fields())
    save(1, ("field_id", "parameter", "jhu_label_or_tract"), diffusion())
    save(2, ("field_id", "fmrib_name", "roi_label"),
         [(100879+i, f"roi_{i+1:03d}", i+1) for i in range(139)] + [(101021, "contrast_used", "")])
    _validate(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--init", type=Path, help="Create a new local anonymous bundle")
    action.add_argument("--check", type=Path, help="Validate three existing external tables")
    parser.add_argument("--assets", type=Path, help="Atlas directory containing bb_autoPtx/structureList")
    args = parser.parse_args()
    if args.init:
        initialize(args.init, args.assets)
    root, rows, bundle, meta = _validate(args.init or args.check)
    print(f"Validated {len(bundle)} files, {len(rows)} slots, {meta['counts']['scalar']} scalar rows")
