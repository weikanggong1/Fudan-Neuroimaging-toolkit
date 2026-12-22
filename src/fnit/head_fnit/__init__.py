"""One FNIT visit from BIDS. The worker has its own environment and module path."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

__all__ = ["FNIT_Head_fnit"]


def FNIT_Head_fnit(bids, subject, session=None, *, assets, work_root, output_root=None,
                   supplemental=None, schema=None, calibration=None, site=None,
                   batch="head", picks=None, check_only=False, stage_only=False,
                   allow_no_sdc=True, mra_only=False, anatomy=None, compact=False):
    """Run one BIDS visit on the visible CUDA device and return its report.

    Paths refer to the BIDS root, resources, scratch space and optional
    output root. See docs/head_fnit/README.md for the resource contract,
    visit selection and the independent TOF route with existing anatomy.
    """
    base = Path(__file__).resolve().parent
    root = Path(bids).resolve(strict=True)
    work = Path(work_root).resolve()
    output = Path(output_root).resolve() if output_root else root.parent / "derivatives/head"
    if root == work or output == root or root in work.parents or root in output.parents:
        raise ValueError("Keep work and published derivatives outside the raw BIDS tree")
    if mra_only and (stage_only or calibration or supplemental or schema or compact):
        raise ValueError("MRA-only mode takes BIDS, assets, optional anatomy and the working directory")
    if anatomy and not mra_only:
        raise ValueError("Use anatomy only with mra_only=True")
    picks = dict(picks or {})
    allowed = {"mra"} if mra_only else {"T1w", "FLAIR", "T2w", "bold", "dwi", "gre", "mra"}
    if set(picks) - allowed or not all(isinstance(x, str) and x for x in picks.values()):
        raise ValueError("Invalid scan selection")
    paths = dict(bids=root, assets=Path(assets).resolve(), supplemental=supplemental,
                 calibration=calibration, anatomy=anatomy)
    params = {k: str(Path(v).resolve()) if v else None for k, v in paths.items()}
    params.update(subject=subject, session=session, site=site, batch=batch, picks=picks,
                  check_only=check_only, stage_only=stage_only, allow_no_sdc=allow_no_sdc,
                  mra_only=mra_only, compact=compact)
    env = dict(os.environ, HEAD=str(root.parent), O=str(work), FNIT_HEAD_OUTPUT=str(output),
               PYTHONDONTWRITEBYTECODE="1")
    if schema:
        env["FNIT_HEAD_SCHEMA"] = str(Path(schema).resolve(strict=True))
    env["PYTHONPATH"] = os.pathsep.join([str(base.parent.parent), *filter(
        None, env.get("PYTHONPATH", "").split(os.pathsep))])
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix=".run-") as folder:
        report = Path(folder) / "report.json"
        subprocess.run([sys.executable, "-Bu", str(base / "engine/pipeline.py"), str(report)],
                       input=json.dumps(params), text=True, env=env, check=True)
        return json.loads(report.read_text(encoding="utf-8"))

