"""选择一个可直接交给 HEAD 的扩散采集和同网格反相 b0。

只读取 NIfTI 头、梯度表以及调用方完成 BIDS 继承的元数据。run 指主采集
的 run 实体，允许 2、'02'、'run-02' 或完整影像文件名。成功返回四个
Path、profile 和 reason，失败只返回 reason。不会修改 BIDS 或生成梯度。
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import nibabel as nb
import numpy as np

_INPUT_ERRORS = (OSError, ValueError, KeyError, TypeError, ArithmeticError, EOFError,
                 nb.filebasedimages.ImageFileError, nb.spatialimages.HeaderDataError)


def _metadata(metadata, path):
    meta = metadata(path)
    if not isinstance(meta, dict):
        raise ValueError("无法读取 BIDS 元数据")
    return meta


def _entities(path):
    stem = path.name.split(".", 1)[0]
    return dict(item.split("-", 1) for item in stem.split("_")[:-1] if "-" in item)


def _images(session, datatype, suffix):
    for path in sorted((session / datatype).glob(f"*_{suffix}.nii*")):
        if not path.name.endswith((".nii", ".nii.gz")) or not path.is_file():
            continue
        tags = _entities(path)
        if session.name.startswith("ses-") and tags.get("ses") != session.name[4:]:
            continue
        subject = session.parent if session.name.startswith("ses-") else session
        if subject.name.startswith("sub-") and tags.get("sub") != subject.name[4:]:
            continue
        if tags.get("part", "mag") == "mag" and not {"space", "desc"} & tags.keys():
            yield path


def _run_key(value):
    name = str(value).removeprefix("run-")
    return str(int(name)) if name.isdecimal() else name


def _matches_run(path, run):
    if run is None:
        return True
    if Path(str(run)).name in (path.name, path.name.split(".", 1)[0]):
        return True
    return _run_key(_entities(path).get("run", "")) == _run_key(run)


def _sidecar(path, extension):
    """由近及远匹配同一后缀与实体，拒绝同层同优先级冲突。"""
    session = path.parent.parent
    root = session.parents[1] if session.name.startswith("ses-") else session.parent
    tags = _entities(path)
    suffix = path.name.split(".", 1)[0].split("_")[-1]
    folder = path.parent
    while True:
        matches = []
        for candidate in folder.glob(f"*{suffix}.{extension}"):
            if candidate.stem.split("_")[-1] != suffix or not candidate.is_file():
                continue
            entities = _entities(candidate)
            if all(tags.get(key) == value for key, value in entities.items()):
                matches.append((len(entities), candidate))
        if matches:
            highest = max(count for count, _ in matches)
            best = [item for count, item in matches if count == highest]
            if len(best) != 1:
                raise ValueError(f"多个同级 .{extension} 梯度文件可用")
            return best[0]
        if folder == root or folder.parent == folder:
            return None
        folder = folder.parent


def _header(path):
    image = nb.load(path)
    if image.ndim not in (3, 4) or min(image.shape[:3]) < 2 or min(image.shape) < 1:
        raise ValueError(f"无效的空间或时间维度 {image.shape}")
    if (not np.isfinite(image.affine).all() or
            abs(np.linalg.det(image.affine[:3, :3])) < 1e-10):
        raise ValueError("NIfTI 仿射矩阵无效")
    spacing = np.asarray(image.header.get_zooms()[:3])
    if not (np.isfinite(spacing) & (spacing > 0)).all():
        raise ValueError("NIfTI 体素尺寸无效")
    if image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError("空间单位不是毫米")
    return image


def _number(value, key):
    if isinstance(value, bool):
        raise ValueError(f"{key} 无效")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{key} 不是有限数值")
    return number


def _readout(header, meta):
    pe = meta.get("PhaseEncodingDirection")
    if pe not in ("i", "i-", "j", "j-"):
        raise ValueError(f"缺少或不支持 PhaseEncodingDirection={pe!r}，仅支持 i/i-/j/j-")
    total = meta.get("TotalReadoutTime")
    if total is not None:
        total = _number(total, "TotalReadoutTime")
    if meta.get("EffectiveEchoSpacing") is not None:
        length = header.shape["ij".index(pe[0])]
        if meta.get("ReconMatrixPE") is not None:
            if _number(meta["ReconMatrixPE"], "ReconMatrixPE") != length:
                raise ValueError("ReconMatrixPE 与 NIfTI 相位编码维度不一致")
        calculated = _number(meta["EffectiveEchoSpacing"], "EffectiveEchoSpacing") * (length - 1)
        if total is not None and not math.isclose(calculated, total, rel_tol=.005):
            raise ValueError("TotalReadoutTime 与 EffectiveEchoSpacing × (NPE−1) 不一致")
        if total is None:
            total = calculated
    if total is None or not 0 < total < 1:
        raise ValueError("缺少或无效的总读出时间，需 TotalReadoutTime 或 EffectiveEchoSpacing（秒）")
    return total


def readout_seconds(nifti_path, meta):
    """返回经核验的总读出时间（秒），供 staging 将派生值写入副本 JSON。"""
    return _readout(_header(Path(nifti_path)), meta)


def _bvals(path, volumes):
    values = np.loadtxt(path, dtype=float, ndmin=2)
    if (1 not in values.shape or values.size != volumes or
            not np.isfinite(values).all() or np.any(values < 0)):
        raise ValueError(f"bval 须含 {volumes} 个非负有限值")
    return values.ravel()


def _vectors(path, weighted):
    vectors = np.loadtxt(path, dtype=float, ndmin=2)
    if vectors.shape != (3, len(weighted)) or not np.isfinite(vectors).all():
        raise ValueError(f"bvec 须为有限的 3×{len(weighted)} 矩阵")
    if not np.allclose(np.linalg.norm(vectors, axis=0), weighted, atol=.01, rtol=0):
        raise ValueError("b0 梯度须为零，扩散梯度须为单位向量")
    return vectors


def _check_rank(vectors, name):
    x, y, z = vectors
    design = np.array([x*x, 2*x*y, 2*x*z, y*y, 2*y*z, z*z])
    if len(x) < 6 or np.linalg.matrix_rank(design) != 6:
        raise ValueError(f"{name} 方向不足或张量设计矩阵秩小于 6")


def _profile(values, vectors):
    b0 = values <= 50
    if not b0.any():
        raise ValueError("缺少 b0 (b≤50)")
    low = np.abs(values - 1000) < 100
    if np.all(b0 | low):
        _check_rank(vectors[:, low], "b1000")
        return "DTI64"
    # 与 src/dwi.py 的多壳输入检查一致，保留扫描仪记录的 1990 等原始 b 值。
    shells = np.rint(values / 100)
    if set(shells) != {0, 10, 20}:
        raise ValueError(f"不支持的球壳 {np.unique(values).tolist()[:16]}，需 b0+b1000 或 b0+b1000+b2000")
    for shell in (10, 20):
        _check_rank(vectors[:, shells == shell], f"b{100*shell}")
    return "NODDI"


def _check_type(path, meta):
    fields = meta.get("ImageType", [])
    if isinstance(fields, str):
        fields = re.split(r"[\\, ]+", fields)
    if ({"DERIVED", "ADC", "TRACE", "TRACEW", "FA", "PHASE"} &
            {str(value).upper() for value in fields}):
        raise ValueError("排除衍生图、相位图或常规 trace DWI")
    tags = _entities(path)
    protocol = " ".join(str(value) for value in (
        tags.get("acq", ""), meta.get("ProtocolName", ""), meta.get("SeriesDescription", "")))
    if re.search(r"(?i)(?<![a-z])(?:msh|clinical|routine|tracew?)(?![a-z])|常规|临床", protocol):
        raise ValueError("排除常规或临床 DWI")
    if "task" in tags or meta.get("TaskName"):
        raise ValueError("排除功能像")


def _strings(meta, key):
    data = meta.get(key, [])
    values = [data] if isinstance(data, str) else data
    if not isinstance(values, (list, tuple)) or any(
            not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError(f"{key} 格式错误")
    return set(values)


def _link(image, main, reverse):
    """显式关联必须相互一致。匹配完整 BIDS 路径，不能只匹配文件名。"""
    sources = _strings(main, "B0FieldSource")
    ids = _strings(reverse, "B0FieldIdentifier")
    intended = _strings(reverse, "IntendedFor")
    session = image.parent.parent
    subject = session.parent if session.name.startswith("ses-") else session
    relative = image.relative_to(subject.parent).as_posix()
    local = image.relative_to(subject).as_posix()
    targets = {v.removeprefix("bids::").lstrip("/") for v in intended}
    if sources and not (sources & ids):
        raise ValueError("B0FieldSource 与反相 B0FieldIdentifier 不匹配")
    if intended and not ({relative, local} & targets):
        raise ValueError("IntendedFor 未指向该 DWI")
    if sources or intended:
        return "B0FieldSource" if sources else "IntendedFor"
    shared = _strings(main, "B0FieldIdentifier")
    if shared or ids:
        if shared & ids:
            return "B0FieldIdentifier"
        raise ValueError("B0FieldIdentifier 无共同标识")
    return None


def _reverse_b0(path, header, meta):
    count = header.shape[3] if header.ndim == 4 else 1
    bvals = _sidecar(path, "bval")
    if bvals is not None:
        if (_bvals(bvals, count) > 50).any():
            raise ValueError("反相图含非 b0 体积")
    elif path.name.split(".", 1)[0].endswith("_dwi"):
        raise ValueError("反相 DWI 缺少 bval，无法确定为纯 b0")
    vectors = _sidecar(path, "bvec")
    if vectors:
        _vectors(vectors, np.zeros(count, dtype=bool))
    if "DiffusionBValue" in meta:
        values = np.atleast_1d(np.asarray(meta["DiffusionBValue"], dtype=float))
        if (values.size not in (1, count) or not np.isfinite(values).all()
                or (values < 0).any() or (values > 50).any()):
            raise ValueError("反相元数据 DiffusionBValue 不是纯 b0")


def _validate_pair(image, header, main, reverse, meta, link):
    _check_type(reverse, meta)
    if not link:
        # 无显式链接时，不能用不一致的采集或 run 标签推断配对。
        a, b = _entities(image), _entities(reverse)
        if "run" in a and "run" in b and _run_key(a["run"]) != _run_key(b["run"]):
            raise ValueError("未关联的反相图与主图 run 不同")
        if "acq" in a and "acq" in b and a["acq"] != b["acq"]:
            raise ValueError("未关联的反相图与主图 acq 不同")
        if re.search(r"(?i)bold|fmri|rest|asl|func|task", " ".join(
                [b.get("acq", ""), str(meta.get("ProtocolName", "")),
                 str(meta.get("SeriesDescription", ""))])):
            raise ValueError("未关联反相图疑似来自功能或灌注采集")
    direction = main["PhaseEncodingDirection"]
    opposite = direction[0] if direction.endswith("-") else direction + "-"
    if meta.get("PhaseEncodingDirection") != opposite:
        raise ValueError(f"反相 PhaseEncodingDirection 须为 {opposite}")
    other = _header(reverse)
    if (other.shape[:3] != header.shape[:3]
            or not np.allclose(header.affine, other.affine, rtol=0, atol=5e-4)
            or not np.allclose(header.header.get_zooms()[:3], other.header.get_zooms()[:3],
                               rtol=0, atol=5e-4)):
        raise ValueError("主图与反相图的网格、体素尺寸或仿射不同")
    if not math.isclose(_readout(header, main), _readout(other, meta), rel_tol=.005):
        raise ValueError("主图与反相图的总读出时间不一致")
    _reverse_b0(reverse, other, meta)


def _check_signal(image):
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    for i, volume in enumerate(np.moveaxis(data.reshape(*data.shape[:3], -1), -1, 0)):
        if not np.isfinite(volume).all() or volume.max() <= volume.min():
            raise ValueError(f"空卷或非有限信号，卷序号 {i}")


def _select(session, metadata, run):
    if not (session / "dwi").is_dir():
        return {"reason": "未找到 dwi 目录"}
    primary, notices = [], []
    reverse_images = list(_images(session, "fmap", "epi"))
    for image in _images(session, "dwi", "dwi"):
        match = _matches_run(image, run)
        try:
            if _entities(image).get("acq", "").lower() == "msh":
                raise ValueError("排除常规 MSH")
            header = _header(image)
            bval = _sidecar(image, "bval")
            if not bval:
                raise ValueError("缺少 bval")
            volumes = header.shape[3] if header.ndim == 4 else 1
            values = _bvals(bval, volumes)
            if np.all(values <= 50):
                reverse_images.append(image)
                continue
            if not match:
                continue
            if volumes < 7:
                raise ValueError("扩散卷数不足，排除常规短 DWI")
            bvec = _sidecar(image, "bvec")
            if not bvec:
                raise ValueError("缺少 bvec")
            profile = _profile(values, _vectors(bvec, values > 50))
            meta = _metadata(metadata, image)
            _check_type(image, meta)
            total = _readout(header, meta)
            if profile == "DTI64" and meta["PhaseEncodingDirection"][0] != "j":
                raise ValueError("单壳实现仅支持 j 或 j-")
            primary.append((image, header, bval, bvec, profile, meta, total))
        except _INPUT_ERRORS as error:
            if match:
                notices.append(f"{image.name}  {error}")
    if not primary:
        message = "无可用主 DWI" if run is None else f"指定 run={run} 无可用主 DWI"
        return {"reason": "，".join([message, *notices])}
    if run is not None and len(primary) > 1:
        return {"reason": "指定的 run 对应多份主 DWI，请指定完整文件名"}
    # Rank *pairs*, never a primary alone. An unpaired multishell series
    # must not hide a usable single-shell acquisition from the same visit.
    failures, fallback = [], None
    for candidate in sorted(primary, key=lambda x: (x[4] == "NODDI", x[1].shape[-1]), reverse=True):
        image, header, bval, bvec, profile, main, total = candidate
        if fallback and fallback["profile"] != profile:
            break
        try:
            _check_signal(header)
        except _INPUT_ERRORS as exc:
            failures.append(f"{image.name}  {exc}")
            continue
        result = _pair(session, candidate, reverse_images, metadata)
        if "image" in result:
            return result
        if fallback is None:
            fallback = dict(image=image, reverse=None, bval=bval, bvec=bvec, profile=profile,
                            reason=f"{profile}，无可用反相 b0，仅运行 EDDY。"+result["reason"])
        failures.append(result["reason"])
    return fallback or {"reason": "，".join(failures)}


def _pair(session, candidate, reverse_images, metadata):
    image, header, bval, bvec, profile, main, total = candidate
    linked, inferred, rejected = [], [], []
    declared_failure = False
    for reverse in reverse_images:
        link = None
        try:
            meta = _metadata(metadata, reverse)
            link = _link(image, main, meta)
            _validate_pair(image, header, main, reverse, meta, link)
            _check_signal(_header(reverse))
            (linked if link else inferred).append((reverse, link))
        except _INPUT_ERRORS as error:
            if link:
                declared_failure = True
            rejected.append(f"{reverse.name}  {error}")
    # 明确关联的图像失败时，禁止改用未关联图。反相 b0 不跨 run 盲配。
    options = linked or ([] if declared_failure else inferred)
    if not options:
        return {"reason": "，".join([f"{image.name} 缺少可配对的反相 b0", *rejected])}
    if len(options) > 1:
        names = "、".join(p[0].name for p in options)
        return {"reason": f"反相 b0 有多个候选（{names}），需要唯一 BIDS 关联"}
    reverse, link = options[0]
    if not link:
        # 多个同网格采集可共享一张反相图，但需要 BIDS 明示。选 run 仅选主图。
        same_run = _entities(reverse).get("run")
        for other in _images(session, "dwi", "dwi"):
            if other == image or other in reverse_images:
                continue
            if same_run and not _matches_run(other, same_run):
                continue
            if _entities(other).get("acq", "").lower() == "msh":
                continue
            try:
                shape = _header(other).shape
            except _INPUT_ERRORS:
                continue
            if len(shape) == 4 and shape[:3] == header.shape[:3] and shape[3] >= 7:
                return {"reason": "多个同网格 DWI 共用未关联反相图，需明确 IntendedFor 或 B0FieldSource"}
    rule = link or "无显式链接，按唯一反相、同网格和同读出时间推定，请复核"
    reason = f"{profile}，{header.shape[3]} 卷，PE={main['PhaseEncodingDirection']}，读出 {total:g} s，{rule}"
    return dict(image=image, reverse=reverse, bval=bval, bvec=bvec, profile=profile, reason=reason)


def select(session, metadata, run=None):
    """metadata(Path) 应返回完成继承的 JSON 字典，不改变源文件。"""
    return _select(Path(session).absolute(), metadata, run)

