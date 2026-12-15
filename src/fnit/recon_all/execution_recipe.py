"""防止 FNIT 重建直接启动原软件阶段程序。"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import sys

_guard = ContextVar('fnit_original_stage_guard', default=None)
_hook_installed = False
_ENVIRONMENT_FLAG = 'FNIT_RECON_FORBID_ORIGINAL_STAGES'


def _audit_original_stage(event, arguments):
    record = _guard.get()
    if record is None or event not in {'subprocess.Popen', 'os.exec', 'os.posix_spawn'}:
        return
    executable = os.fsdecode(arguments[0])
    name = Path(executable).name
    resolved_name = Path(executable).resolve().name if '/' in executable else name
    forbidden = any(value.startswith(('mri_', 'mris_', 'mrisp_')) or value in {
        'recon-all', 'fnit_n4_itk'} for value in (name, resolved_name))
    record['observed_exec_names'].append(name)
    if forbidden:
        record['attempted_forbidden'].append(name)
        raise RuntimeError('Python production forbids original stage program: ' + name)


@contextmanager
def original_stage_guard(*, enabled: bool):
    """拦截Python直启原版阶段程序并传播到自有exec worker，退出恢复环境。

    enabled 为审计开关；返回不含参数/私有路径的执行名记录。
    不初始化CUDA，不禁止通用Python库/编译器/NVML遥测。审计直接
    subprocess/os.exec/posix_spawn及其文件路径别名；不是外部shell子孙
    的完整系统调用沙箱，外部访问证明须另列。原版参考需在单独进程评估。
    """
    global _hook_installed
    if not enabled:
        yield None
        return
    if not _hook_installed:
        sys.addaudithook(_audit_original_stage)
        _hook_installed = True
    record = {'enabled': True, 'observed_exec_names': [], 'attempted_forbidden': [],
              'scope': 'direct Python subprocess/exec/posix_spawn, including path aliases; not external shell descendant sandbox'}
    token = _guard.set(record)
    previous = os.environ.get(_ENVIRONMENT_FLAG)
    os.environ[_ENVIRONMENT_FLAG] = '1'
    try:
        yield record
    finally:
        _guard.reset(token)
        if previous is None:
            os.environ.pop(_ENVIRONMENT_FLAG, None)
        else:
            os.environ[_ENVIRONMENT_FLAG] = previous
