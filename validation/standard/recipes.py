"""Optional site-specific paired jobs for inputs outside ds000114.

Recipes are executable configuration. Only use a local file you trust.
"""
from pathlib import Path
import json

from fnit.api_cli import COMMANDS, run_cli
from .anatomy import digest


def _child(root, relative):
    file = (root / relative).resolve()
    if not file.is_relative_to(root) or file == root:
        raise ValueError("output must be relative to its own result directory")
    return file


def build(name, inputs, out, device, spec, subject, data, record):
    if name not in COMMANDS:
        raise ValueError("Use the prepared-cohort API for group analyses")
    a, b = out / "candidate", out / "reference"
    a.mkdir()
    b.mkdir()
    shared = {**inputs, "subject": subject, "id": subject.removeprefix("sub-"),
              "device": device, "data": str(data)}
    bindings = {}
    for key, value in spec.get("files", {}).items():
        if key in shared or key in ("out", "reference"):
            raise ValueError(f"reserved input name {key}")
        path = Path(value.format_map(shared)).expanduser().resolve(strict=True)
        bindings[key] = digest(path)
        shared[key] = str(path)
    args = [s.format(**shared, out=a) for s in spec["args"]]
    native = [s.format(**shared, out=b) for s in spec["reference"]]
    if not native or not args or not spec["outputs"]:
        raise ValueError("supply FNIT options, a reference command, and output mappings")
    pairs = [(key, _child(a, left), _child(b, right), kind)
             for key, (left, right, kind) in spec["outputs"].items()]
    record.update(candidate_command=[name, *args], extra_inputs=bindings,
                  scope=spec.get("scope", "custom"))
    (out / "recipe.json").write_text(json.dumps(spec, indent=2))

    def execute():
        try:
            status = run_cli(name, args)
        except SystemExit as error:
            raise RuntimeError(f"{name} parser exited with {error.code}") from error
        if status:
            raise RuntimeError(f"{name} exited with {status}")

    return native, execute, pairs
