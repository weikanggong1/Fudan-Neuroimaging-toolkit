# 用 Linux 系统调用日志审核单例 GPU 重建

## 1. 目的

[离线审计工具](../../tools/audit_mesh_native.py)检查一次 `FNIT_recon_all` 的进程和文件访问记录。它允许原始 T1w、固定静态资源、程序运行环境和本次新建的输出。固定资源中包含 fsaverage 模板、分区标签、群体先验和训练权重。个体的 FreeSurfer 结果只在重建结束后的独立评估进程中读取。

```mermaid
flowchart TD
    T[原始 T1w 和校验过的静态资源] --> G[空目录中的 FNIT 重建]
    G --> O[本例输出和 mesh_report.json]
    G --> S[本地 strace 记录]
    S --> A[解析成功打开的文件和执行程序]
    C[固定目录和资源清单] --> A
    A --> J[脱敏 JSON 及退出状态]
```

## 2. Python 接口

在完整仓库根目录调用，工具本身只用 Python 标准库。示例用同一工作目录下的相对参数。

```python
from pathlib import Path
from tools.audit_mesh_native import audit

working_directory = Path("/data/fnit")
with (working_directory / "private/sub-06.trace").open(
    encoding="utf-8", errors="surrogateescape"
) as trace_lines:
    audit_report = audit(
        trace_lines,
        cwd=working_directory,  # 启动重建进程时的绝对工作目录
        t1="data/sub-06_ses-test_T1w.nii.gz",  # 唯一允许的个体输入
        subject_dir="runs/check/sub-06",       # 本次独立输出目录
        assets_dir="assets/mesh",              # 两个网格模板和两个网络文件
        weights_dir="assets/weights",          # 另外 112 项固定资源
        runtime_root=["/opt/python"],          # 按需附加受信的运行库目录
    )
print(audit_report["passed"], audit_report["violations"])
```

`audit` 接受文本行迭代器。相对参数以 `cwd` 为准。`runtime_root` 缺省为空，工具默认识别工作目录中的 `envs`、`workspaces/recon_gpu/src`，以及常用 Linux、NVIDIA 和编译缓存目录。附加目录只能指向可信运行库或源码，切勿指向数据集、工作目录或其上级。可选 `manifest` 指向[固定的 116 项 SHA-256 清单](../../validation/recon_all/optimizations/20261213_h200_dice/asset-sha256.json)副本。审计器核验清单内容摘要和重建时逐项打开记录，实际模型文件哈希由重建入口校验。

## 3. 命令行复核

Linux 需要有 `strace` 和本机跟踪权限。设置最小运行环境，保留 Python、CUDA、Triton 和编译工具的必要路径。原始 trace 含文件路径和启动参数，仅保存在受限目录，不上传或共享。启用 `-f` 跟踪子进程，`-yy` 记录真实文件描述符路径。不要用 `-ff` 拆分日志。工作目录、输入和输出路径应采用文件系统中的实际路径。

```bash
set -eu
cd /data/fnit
umask 077
unset FREESURFER_HOME SUBJECTS_DIR FS_TORCH_MODEL_DIR FS_LICENSE
mkdir -p private
trace_directory=$(mktemp -d "$PWD/private/capture-XXXXXXXX")
input_t1="$PWD/data/sub-06_ses-test_T1w.nii.gz"
subject_directory="$PWD/runs/check/sub-06"
mesh_directory="$PWD/assets/mesh"
weights_directory="$PWD/assets/weights"
# 先在不挂载个体参考结果的环境中完成重建
strace -f -qq -s 4096 -yy -e trace=open,openat,openat2,execve,execveat,creat \
  -o "$trace_directory/sub-06.trace" python -m fnit.recon_all.native_free \
  "$input_t1" "$subject_directory" --assets-dir "$mesh_directory" \
  --weights-dir "$weights_directory" --device cuda:0 --threads 4
# 使用独立进程读取日志，避免把后续对照分析计入重建
python workspaces/recon_gpu/tools/audit_mesh_native.py "$trace_directory/sub-06.trace" \
  --cwd "$PWD" --t1 "$input_t1" --subject-dir "$subject_directory" \
  --assets-dir "$mesh_directory" --weights-dir "$weights_directory" \
  --output "$trace_directory/sub-06-audit.json"
```

位置参数为 trace，`--output` 写入一个新 JSON 文件，已存在时拒绝覆盖。其他选项与 Python 参数同义。`--runtime-root` 可重复。退出码 0 表示本次策略检查通过，2 表示有违规或调用参数无效。另核对重建本身的成功退出状态和 `mesh_report.json`。记录耗时时需注明是否开启跟踪。v18 的三个正式计时都包含跟踪开销，另列的空缓存复跑关闭了跟踪。

## 4. 审计规则和边界

- 进程号分别处理未完成和恢复的调用。相对路径优先使用跟踪记录中的目录描述符。成功打开还核对内核给出的目标路径。输出目录内的文件在首次读取前应已有本次创建或截断记录。同一被试目录内部的合法别名可指向本次生成的目标。
- 报告中 `executables` 汇总成功执行的程序名和次数，需检查有无意外工具。`open_counts` 分组统计调用次数，`assets_read` 为去重后的静态资源数。`violations` 按原因计数，`examples` 提供最多 32 个原始行号。行号 0 表示整份记录缺少必要证据。
- 本工具检查已捕获的系统调用范围。无法据此证明原始 T1 的采集来源、模型的训练集组成、通过继承描述符或进程间通信传入的内容，以及未跟踪的系统调用。运行时应隔离参考目录、既有被试输出和无关数据，禁止临时替换输入或资源。保留原始 trace 和运行版本，以便复核。
- 支持的命令列表和默认运行目录见脚本。其他工具或环境可能触发误报，先在本地按行号复核。不要为通过审计而放宽个体输入限制。

## 5. 单例复核、早期三例与测试

2026-12-15 的[单入口候选审计](../../validation/standard/expanded/mesh_default/README.md)覆盖同一命令及其子进程，116 项固定资源全部读取。原始记录中 10 条未分类访问来自 HPC-X 的 Open MPI、UCX、UCC 库与 UCX 配置。逐项确认后用同一份日志复核，没有发现 FreeSurfer 程序、动态库或个体参考目录访问。

三例 `strace` 记录均在重建命令启动前开始，随命令退出而结束。v18 运行环境额外显式允许 HPC-X 动态库目录。每例读取 116 项固定资源以及一份原始扫描，成功启动的程序名包括 Python、CUDA 汇编器和系统运行环境查询工具。跟踪未发现启动外部影像软件、读取历史被试目录或原版分析文件。完整日志保留在运行机器，公开报告仅含[汇总和违规计数](../../validation/recon_all/optimizations/20261213_h200_dice/native-audit.json)及[日志哈希](../../validation/recon_all/optimizations/20261213_h200_dice/changes.json)。

### 解析器测试

```bash
# 在仓库根目录进行独立解析和策略回归
python tests/recon_all/test_audit_mesh_native.py
```

解析测试覆盖相对路径、进程交错、目录描述符、未完成记录、外部程序、未授权输入及路径泄漏。它们不构成临床验证。[strace 手册](https://man7.org/linux/man-pages/man1/strace.1.html)说明了记录格式。重建流程、实际数据与 FreeSurfer 基准见[扩展入口](MESH_EXTENDED.md)。
