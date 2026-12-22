"""多中心 BIDS 的可选静息态与 ASL 输入选择。只读，不重排或写回数据。

session 为 sub-* 或 sub-*/ses-* 目录。metadata(path) 由上游完成 BIDS 继承。
返回路径均指原文件，meta 是独立字典。失败只返回 reason，便于跳过单个分支。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re

import nibabel as nb
import numpy as np


class _Skip(ValueError):
    pass


def _need(ok, message):
    if not ok:
        raise _Skip(message)


def _number(value, key):
    _need(not isinstance(value, bool), f'{key} 不是有效数值')
    try:
        x = float(value)
    except (ValueError, TypeError):
        raise _Skip(f'缺少或无法解析 {key}') from None
    _need(math.isfinite(x), f'{key} 不有限')
    return x


def _stem(path):
    return path.name.removesuffix('.gz').removesuffix('.nii')


def _entities(path):
    result = {}
    for item in _stem(path).split('_')[:-1]:
        k, sep, v = item.partition('-')
        _need(sep and k and v and k not in result, '影像命名中的 BIDS 实体缺失或重复')
        result[k] = v
    return result


def _images(session, datatype, suffix):
    subject = session.parent if session.name.startswith('ses-') else session
    for path in sorted((session / datatype).glob('*_' + suffix + '.nii*')):
        if not path.name.endswith(('.nii', '.nii.gz')) or not path.is_file():
            continue
        ent = _entities(path)
        if subject.name.startswith('sub-') and ent.get('sub') != subject.name[4:]:
            continue
        if session.name.startswith('ses-') and ent.get('ses') != session.name[4:]:
            continue
        if subject == session and 'ses' in ent:
            continue
        if {'space', 'desc'} & ent.keys() or ent.get('part','mag') != 'mag':
            continue
        yield path, ent


def _read_meta(metadata, path, *, optional=False):
    try:
        m = metadata(path)
    except (KeyError, FileNotFoundError):
        if optional:
            return {}
        raise _Skip('缺少可继承的影像元数据') from None
    if optional and m is None:
        return {}
    _need(isinstance(m,dict), '继承后的 JSON 必须是对象')
    return dict(m)


def _header(path, ndim, *, singleton=False):
    im = nb.load(path)
    shape_ok = im.ndim == ndim or (singleton and ndim == 3 and im.ndim == 4 and im.shape[3] == 1)
    _need(shape_ok and min(im.shape[:3]) >= 2 and im.get_data_dtype().kind in 'iuf',
          f'{_stem(path).split("_")[-1]} 不是预期的 {ndim}D 标量影像')
    _need(np.isfinite(im.affine).all() and abs(np.linalg.det(im.affine[:3,:3])) > 1.e-6,
          'NIfTI 仿射矩阵缺失或不可逆')
    zoom = np.asarray(im.header.get_zooms()[:3])
    _need((zoom > 0).all() and np.isfinite(zoom).all() and
          im.header.get_xyzt_units()[0] in ('mm','unknown'), '影像空间单位或体素间距无效')
    return im


def _same_grid(a,b):
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine,b.affine,atol=1.e-4,rtol=0)


def _center_overlaps(a,b):
    # Independent field-map/M0 lattices may differ, but must have compatible FOVs.
    xyz = np.r_[(np.array(a.shape[:3])-1.)*.5, 1.]
    center = np.linalg.solve(b.affine,a.affine@xyz)[:3]
    return bool((center>=-.5).all() and (center < np.asarray(b.shape[:3])-.5).all())


def _normalized(value):
    return re.sub(r'[\s_\-./()]+', '', str(value).casefold())


def _rest(value):
    # Avoid substring matches on task names such as "forest" or "restVsTask".
    label = _normalized(value)
    return bool(re.fullmatch(
        r'(?:rest(?:ing)?(?:state)?(?:bold|fmri)?|rsfmri|rsbold|rs|静息(?:态)?)'
        r'(?:eyesopen|eyesclosed|eo|ec)?(?:\d+)?',label))


def _numeric_key(value):
    v = str(value).removeprefix('run-')
    return str(int(v)) if v.isdecimal() else v


def _match_run(path, tags, run):
    if run is None:
        return True
    if Path(str(run)).name in (path.name,_stem(path)):
        return True
    return 'run' in tags and _numeric_key(tags['run']) == _numeric_key(run)


def _compatible(a,b,keys):
    for k in keys:
        if k not in a or k not in b:
            continue
        if k in ('run','echo'):
            if _numeric_key(a[k]) != _numeric_key(b[k]):
                return False
        elif a[k] != b[k]:
            return False
    return True


def _strings(value,key):
    if value is None:
        return []
    items=[value] if isinstance(value,str) else value
    _need(isinstance(items,(tuple,list)) and items and all(isinstance(x,str) and x.strip() for x in items),
          f'{key} 必须是非空字符串或字符串数组')
    return [s.strip() for s in items]


def _intended(meta,target):
    entries=_strings(meta.get('IntendedFor'),'IntendedFor')
    if not entries:
        return None
    session=target.parent.parent
    subject=session.parent if session.name.startswith('ses-') else session
    subject_path=target.relative_to(subject).as_posix()
    root_path=subject.name+'/'+subject_path
    for entry in entries:
        text=entry.replace('\\','/')
        if text.startswith('bids::'):
            if text[6:]==root_path:
                return True
        elif text in (root_path,subject_path,target.relative_to(session).as_posix(),target.name):
            return True
    return False


def _pick(candidates,key):
    """An explicit target outranks entity matching. Ties are never broken by filename."""
    if not candidates:
        return None
    rank=max(score for score,_ in candidates)
    choices=[p for score,p in candidates if score==rank]
    _need(len(choices)==1, f'存在多份同等匹配的 {key}，无法唯一配对')
    return choices[0]


def _matching_aux(session,datatype,suffix,target,tags,metadata):
    matches=[]
    for path,other in _images(session,datatype,suffix):
        if suffix=='sbref' and 'task' in other and not _rest(other['task']):
            continue
        meta=_read_meta(metadata,path,optional=True)
        aimed=_intended(meta,target)
        if aimed is False:
            continue
        same=_compatible(tags,other,('sub','ses','acq','dir','rec','run','echo','ce','chunk'))
        if aimed is True and not same:
            # Explicit M0 linkage can legitimately use a separate acquisition or run.
            if suffix=='sbref':
                raise _Skip('SBRef 的 IntendedFor 与 BOLD 实体冲突')
            _need(_compatible(tags,other,('sub','ses')), 'M0 与 ASL 访视不一致')
        elif not same:
            continue
        exact=sum(k in other and k in tags and other[k]==tags[k] for k in ('acq','dir','rec','run','echo','task'))
        matches.append(((int(aimed is True),exact),(path,meta)))
    return _pick(matches,suffix)


def _fieldmaps(session,target,tags,bmeta,metadata,bold):
    sources=set(_strings(bmeta.get('B0FieldSource'),'B0FieldSource'))
    candidates=[]
    for path,ent in _images(session,'fmap','fieldmap'):
        m=_read_meta(metadata,path,optional=True)
        aimed=_intended(m,target)
        ids=set(_strings(m.get('B0FieldIdentifier'),'B0FieldIdentifier'))
        linked=bool(sources&ids)
        if linked and aimed is False:
            raise _Skip('场图的 B0FieldIdentifier 与 IntendedFor 指向冲突')
        if aimed is False:
            continue
        if sources and ids and not linked:
            _need(aimed is not True,'场图 IntendedFor 与 BOLD 的 B0FieldSource 冲突')
            continue
        if not linked and aimed is not True:
            # With no target metadata, use only a BOLD-specific acquisition label.
            if sources or _normalized(ent.get('acq','')) not in ('bold','fmri','rest','restingstate','rsfmri','func'):
                continue
            if not _compatible(tags,ent,('run','echo','dir')):
                continue
        if str(m.get('Units','')).strip()!='Hz':
            if linked or aimed is True:
                raise _Skip('明确指向该 BOLD 的直接场图缺少 Hz 单位，不能推测缩放')
            continue
        candidates.append(((int(linked or aimed is True),),(path,ent,m)))
    selected=_pick(candidates,'Hz 场图')
    if not selected:
        return None,None
    hz,entities,hm=selected
    h=_header(hz,3)
    _need(_center_overlaps(bold,h) or _center_overlaps(h,bold), 'BOLD 与场图的空间范围不匹配')
    matches=[]
    # BIDS direct field map uses magnitude. Some legacy series use magnitude1.
    for suffix in ('magnitude','magnitude1'):
        for p,e in _images(session,'fmap',suffix):
            def key(t):
                return {k:v for k,v in t.items() if k not in ('part','echo')}
            if key(entities)!=key(e) or not _compatible(entities,e,('echo',)):
                continue
            mm=_read_meta(metadata,p,optional=True)
            if _intended(mm,target) is False:
                continue
            ids=set(_strings(mm.get('B0FieldIdentifier'),'B0FieldIdentifier'))
            hids=set(_strings(hm.get('B0FieldIdentifier'),'B0FieldIdentifier'))
            if ids and hids and ids.isdisjoint(hids):
                continue
            matches.append(((int(suffix=='magnitude'),),p))
    magnitude=_pick(matches,'场图幅度图')
    _need(magnitude is not None,'Hz 场图缺少匹配的 magnitude 或 magnitude1')
    _need(_same_grid(h,_header(magnitude,3)),'场图和幅度图的空间网格不一致')
    return hz,magnitude


def _readout(meta,image):
    pe=meta.get('PhaseEncodingDirection')
    _need(pe in ('i','i-','j','j-','k','k-'),'缺少有效的 BIDS PhaseEncodingDirection')
    n=image.shape['ijk'.index(pe[0])]
    if meta.get('ReconMatrixPE') is not None:
        _need(_number(meta['ReconMatrixPE'],'ReconMatrixPE')==n,'ReconMatrixPE 与影像编码轴长度不一致')
    t=meta.get('TotalReadoutTime')
    e=meta.get('EffectiveEchoSpacing')
    _need(t is not None or e is not None,'需提供 TotalReadoutTime 或 EffectiveEchoSpacing，单位秒')
    if t is not None:t=_number(t,'TotalReadoutTime')
    if e is not None:e=_number(e,'EffectiveEchoSpacing')
    if e is None:e=t/(n-1)
    if t is None:t=e*(n-1)
    _need(0<t<1 and 0<e<1 and math.isclose(t,e*(n-1),abs_tol=1.e-5,rel_tol=0),
          'PE 读出时间不合理或与有效回波间隔不一致，需使用秒')
    meta.update(PhaseEncodingDirection=pe,TotalReadoutTime=t,EffectiveEchoSpacing=e)


def _bold(session,metadata,run,*,allow_no_sdc=False):
    candidates=[(p,t) for p,t in _images(session,'func','bold') if _rest(t.get('task','')) and _match_run(p,t,run)]
    _need(candidates,'没有匹配的静息态 BOLD 或指定 run')
    _need(len(candidates)==1,'静息态 BOLD 存在多个 run、echo 或其他候选，请明确指定完整影像名')
    path,tags=candidates[0]
    meta=_read_meta(metadata,path)
    _need(not meta.get('TaskName') or _rest(meta['TaskName']),'TaskName 与静息态任务标签不一致')
    image=_header(path,4)
    _need(image.shape[-1]>=4,'BOLD 时间点不足')
    if meta.get('EchoTime') is not None:
        te=_number(meta['EchoTime'],'EchoTime')
        _need(0<te<1,'EchoTime 应为单回波标量秒值')
        meta['EchoTime']=te
    tr=_number(meta.get('RepetitionTime'),'RepetitionTime')
    _need(0<tr<60 and image.header.get_xyzt_units()[1] in ('sec','unknown')
          and math.isclose(float(image.header.get_zooms()[3]),tr,abs_tol=1.e-5,rel_tol=1.e-5),
          'BOLD 的 NIfTI 与 JSON TR 不一致，需以秒表示')
    pe=meta.get('PhaseEncodingDirection')
    if pe is not None:_need(pe in ('i','i-','j','j-','k','k-'),'PhaseEncodingDirection 格式错误')
    has_readout=pe is not None and (meta.get('TotalReadoutTime') is not None or meta.get('EffectiveEchoSpacing') is not None)
    if has_readout:_readout(meta,image)
    else:
        for key in ('TotalReadoutTime','EffectiveEchoSpacing'):
            if meta.get(key) is not None:_need(0<_number(meta[key],key)<1,'无效的 '+key)
            elif key in meta:meta.pop(key)
        if pe is None:meta.pop('PhaseEncodingDirection',None)
    meta['RepetitionTime']=tr
    if not str(meta.get('TaskName','')).lower().startswith('rest'):
        meta['TaskName']='rest'
    sb=None
    notes=[]
    try:
        aux=_matching_aux(session,'func','sbref',path,tags,metadata)
        if aux is not None:
            ref,sm=aux
            _need(_same_grid(image,_header(ref,3)),'SBRef 与 BOLD 空间网格不一致')
            _need(pe is None or sm.get('PhaseEncodingDirection',pe)==pe,
                  'SBRef 与 BOLD 的相位编码方向不一致')
            sb=ref
    except (OSError,ValueError,nb.filebasedimages.ImageFileError) as exc:
        if not allow_no_sdc:raise
        notes.append('忽略不可用的 SBRef '+str(exc))
    if sb is None:
        _need(image.shape[3]>=20,'缺少独立 SBRef，且 BOLD 少于当前运动参考所需的 20 帧')
    try:
        hz,mag=_fieldmaps(session,path,tags,meta,metadata,image) if has_readout else (None,None)
    except (OSError,ValueError,nb.filebasedimages.ImageFileError) as exc:
        if not allow_no_sdc:raise
        hz=mag=None
        notes.append('忽略不可用的场图 '+str(exc))
    reason='静息态 BOLD 已核对，'+('有独立 SBRef' if sb else '无独立 SBRef')
    reason+='，'+('已匹配 Hz 场图和幅度图' if hz else '未找到明确对应的直接 Hz 场图')
    if not has_readout:reason+='，缺少 PE 或读出时间，禁用畸变校正'
    if notes:reason+='，'+'，'.join(notes)
    return dict(bold=path,sbref=sb,hz=hz,mag=mag,meta=meta,reason=reason)


def _seconds(meta,name):
    value=meta.get(name)
    unit=str(meta.get(name+'Units',meta.get(name+'Unit','s'))).strip().casefold()
    if unit in ('s','sec','second','seconds'):scale=1.
    elif unit in ('ms','msec','millisecond','milliseconds'):scale=.001
    else:raise _Skip(name+' 的单位无法确认')
    values=value if isinstance(value,(list,tuple)) else [value]
    _need(values,name+' 为空')
    result=[round(_number(v,name)*scale,9) for v in values]
    for suffix in ('Unit','Units'):
        if name+suffix in meta:meta[name+suffix]='s'
    return result


def _sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4194304),b''):
            h.update(block)
    return h.hexdigest()


def _calibrated(calibration,path,m0,meta):
    c=calibration if isinstance(calibration,dict) else json.loads(Path(calibration).read_text(encoding='utf-8-sig'))
    _need(isinstance(c,dict) and c.get('verified') is True,'ASL 标定记录未核准')
    method=c.get('labeling')
    bs=c.get('background_suppression')
    _need(method in ('PCASL','CASL') and isinstance(bs,bool),'标定记录缺少连续标记方式或背景抑制状态')
    _need(meta.get('ArterialSpinLabelingType') in (None,'',method),'ASL 标记类型与标定记录冲突')
    _need(meta.get('BackgroundSuppression') is None or meta['BackgroundSuppression'] is bs,
          'ASL 背景抑制与标定记录冲突')
    scope=c.get('scope','CBF+ATT')
    _need(scope in ('CBF+ATT','ATT'),'ASL 标定范围仅支持 CBF+ATT 或 ATT')
    keys=('blood_t1_s',) if scope=='ATT' else ('blood_t1_s','efficiency','partition_ml_g','m0_scale')
    for key in keys:
        x=_number(c.get(key),key)
        _need(x>0 and (key!='efficiency' or x<=1) and (key!='blood_t1_s' or x<10),
              f'无效的 ASL 标定参数 {key}')
    _need(c.get('source_sha256')==_sha(path) and c.get('m0_sha256')==_sha(m0),
          'ASL 标定记录与所选原图或 M0 摘要不一致')
    meta.update(ArterialSpinLabelingType=method,BackgroundSuppression=bs)
    return c


def _asl(session,metadata,calibration,*,pick=None):
    choices=list(_images(session,'perf','asl'))
    if pick is not None:choices=[pair for pair in choices if pair[0]==pick]
    _need(choices,'未发现正式 perf 目录中的 ASL')
    _need(len(choices)==1,'存在多份 ASL 采集或回波，无法唯一选择')
    path,tags=choices[0]
    im=_header(path,4)
    meta=_read_meta(metadata,path)
    method=str(meta.get('ArterialSpinLabelingType') or '').upper()
    _need(method in ('PCASL','CASL','','UNKNOWN','N/A'),'仅支持连续或伪连续标记，不能将 PASL 等协议当作连续标记')
    _need(meta.get('BolusCutOffFlag') is not True and not meta.get('HadamardSize'),
          '当前模型不支持截断或时编码 ASL')
    if method in ('PCASL','CASL'):
        meta['ArterialSpinLabelingType']=method
    else:
        meta.pop('ArterialSpinLabelingType',None)
    _need(meta.get('BackgroundSuppression') is None or isinstance(meta['BackgroundSuppression'],bool),
          'BackgroundSuppression 应为布尔值或留待核实')
    _need(meta.get('M0Type','Separate')=='Separate','当前仅支持独立 M0')
    context=path.with_name(_stem(path)[:-len('_asl')]+'_aslcontext.tsv')
    _need(context.is_file(),'缺少与 ASL 同名实体的 aslcontext.tsv')
    with context.open(encoding='utf-8-sig',newline='') as f:
        rows=csv.DictReader(f,delimiter='\t')
        _need('volume_type' in (rows.fieldnames or []),'ASL 上下文缺少 volume_type 列')
        kinds=[r.get('volume_type','').strip() for r in rows]
    _need(len(kinds)==im.shape[3] and set(kinds)=={'control','label'},
          'ASL 需要与影像帧数匹配的原始 control 和 label，不能含 m0scan、deltam 或 cbf')
    pld=_seconds(meta,'PostLabelingDelay')
    _need(len(pld)==len(kinds),'多延迟 ASL 要求逐卷 PLD，无法由单值或唯一延迟列表推断配对')
    _need(min(pld)>=0 and max(pld)<12,'PLD 超出支持范围，请核对秒或显式毫秒单位')
    unique=sorted(set(pld))
    _need(len(unique)>=3,'ASL 至少需要三个不同延迟')
    _need(len({round(v*1000) for v in unique})==len(unique),'PLD 在毫秒精度下重叠')
    repeats=[]
    for delay in unique:
        counts=[sum(kind==k and d==delay for kind,d in zip(kinds,pld)) for k in ('control','label')]
        _need(counts[0]==counts[1] and counts[0]>=2,'每个 PLD 至少需要两对且 control 与 label 数目相同')
        repeats.append(counts[0])
    pairs=sum(repeats)
    _need(_number(meta.get('TotalAcquiredPairs',pairs),'TotalAcquiredPairs')==pairs,'ASL 总对数不符')
    duration=_seconds(meta,'LabelingDuration')
    _need(len(duration) in (1,len(kinds)) and len(set(duration))==1 and 0<duration[0]<12,
          '仅支持恒定标记时长，单位为秒')
    field=_number(meta.get('MagneticFieldStrength',0),'MagneticFieldStrength')
    known_head=(field==5. and im.shape[:3]==(64,64,32) and repeats==[6]*5 and
                unique==[.5,1.,1.5,2.,2.5] and duration[0]==1.8)
    acquisition=str(meta.get('MRAcquisitionType') or '').upper()
    _need(acquisition=='3D' or (not acquisition and known_head),
          '需确认 3D ASL 采集，当前模型不支持多层 2D 的层间延迟')
    if meta.get('EchoTime') is not None:
        _need(0<_number(meta['EchoTime'],'EchoTime')<1,'ASL EchoTime 必须是单回波秒值')
    aux=_matching_aux(session,'perf','m0scan',path,tags,metadata)
    _need(aux is not None,'没有与 ASL 关联的独立 M0')
    m0,_=aux
    m0im=_header(m0,3,singleton=True)
    for obj in (im,m0im):
        _need(min(obj.shape[:3])>=3 and (obj.header['qform_code'] or obj.header['sform_code']),
              'ASL 或 M0 的空间维度或坐标系无效')
    _need(_center_overlaps(im,m0im) or _center_overlaps(m0im,im),'ASL 与 M0 视野不相交')
    meta.update(PostLabelingDelay=pld,LabelingDuration=duration[0],TotalAcquiredPairs=pairs,M0Type='Separate')
    if field:meta['MagneticFieldStrength']=field
    if calibration is not None:
        _calibrated(calibration,path,m0,meta)
        reason='ASL 配对、延迟和独立 M0 已核对，标定摘要通过'
    else:
        _need(field==5. and (known_head or method in ('PCASL','CASL')),
              '缺少匹配的已核准 ASL 标定参数，不能沿用 HEAD 5T 的条件分析设置')
        reason='仅支持 5T 连续标记假设下的条件分析，不发布已标定 CBF'
    return dict(asl=path,m0=m0,context=context,meta=meta,reason=reason)


def _select(fn,session,metadata,option):
    try:
        return fn(Path(session),metadata,option)
    except _Skip as exc:
        return {'reason':str(exc)}
    except (OSError,ValueError,TypeError,KeyError,AttributeError,EOFError,ArithmeticError,IndexError,
            RuntimeError,csv.Error,nb.filebasedimages.ImageFileError,nb.spatialimages.HeaderDataError) as exc:
        return {'reason':'可选影像、侧车或标定文件读取失败，需复核格式与元数据继承（'+type(exc).__name__+'）'}


def select_bold(session,metadata,run=None,*,allow_no_sdc=False,has_topup=False):
    """run 可为 2、'02'、'run-02' 或完整文件名。无明确 Hz 场图时不替调用方选择其他场图。"""
    from functools import partial
    select=partial(_bold,allow_no_sdc=allow_no_sdc)
    if run is not None:return _select(select,session,metadata,run)
    def ranked(s,meta,_):
        paths=[p for p,t in _images(s,'func','bold') if _rest(t.get('task',''))]
        if len(paths)<2:return select(s,meta,None)
        valid=[]
        for path in paths:
            result=_select(select,s,meta,path.name)
            if 'bold' not in result:continue
            with_field=result['hz'] is not None or (has_topup and 'TotalReadoutTime' in result['meta']
                                                    and 'PhaseEncodingDirection' in result['meta'])
            valid.append(((with_field,nb.load(path).shape[3]),result))
        _need(valid,'无有效静息态 BOLD')
        return max(valid,key=lambda item:item[0])[1]
    return _select(ranked,session,metadata,None)


def select_asl(session,metadata,calibration=None):
    """只读取正式 perf。calibration 为与 asl.py 一致的已验证 JSON 路径或字典。"""
    from functools import partial
    def ranked(s,meta,cal):
        choices=list(_images(s,'perf','asl'))
        if len(choices)<2:return _asl(s,meta,cal)
        valid=[_select(partial(_asl,pick=p),s,meta,cal) for p,_ in choices]
        valid=[v for v in valid if 'asl' in v]
        _need(valid,'没有与独立 M0、上下文及标定一致的 ASL')
        return max(valid,key=lambda v:v['meta']['TotalAcquiredPairs'])
    return _select(ranked,session,metadata,calibration)
