"""Launch an unmodified FreeSurfer entry point with a GPU budget and execution evidence.

This adapter is only used by the independent reference runner. The TensorFlow
branch can use the FreeSurfer 8.2 interpreter (Python 3.8).
"""
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path


def main():
    script, framework, *args = sys.argv[1:]
    sys.path.insert(0, str(Path(script).parent))
    sys.argv = [script, *args]
    proof = dict(framework=framework, pid=os.getpid(), visible=os.environ["CUDA_VISIBLE_DEVICES"])
    if framework == "torch":
        import torch

        if Path(script).name == "inference.py":
            import numpy as np

            # This trusted WMH checkpoint includes NumPy scalars in its training metadata.
            path = Path(os.environ["FREESURFER_HOME"]) / "models" / "WMH-SynthSeg_v10_231110.pth"
            if hashlib.sha256(path.read_bytes()).hexdigest() != (
                "0ece39dd651357aa95222fc4d45fa32d00f11e763d2583cae3f869989ce35988"
            ):
                raise ValueError("Unverified WMH-SynthSeg checkpoint")
            if hasattr(torch.serialization, "add_safe_globals"):
                torch.serialization.add_safe_globals([
                    np.core.multiarray.scalar, np.dtype, type(np.dtype("float64")),
                    type(np.dtype("float32")), type(np.dtype("int64")),
                ])
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible CUDA device")
        props = torch.cuda.get_device_properties(0)
        larger_wmh = os.environ.get("FNIT_WMH_REFERENCE_48GIB") == "1"
        if larger_wmh and (Path(script).name != "inference.py" or "--crop" in args):
            raise ValueError("The 48 GiB reference budget is restricted to WMH-SynthSeg")
        if larger_wmh:
            proof["reference_limit_bytes"] = 48 * 2**30
        budget = 48 * 2**30 if larger_wmh else 18_900_000_000
        torch.cuda.set_per_process_memory_fraction(budget / props.total_memory, 0)
        # Full-view WMH is paired with the FP32 FNIT benchmark.
        torch.backends.cuda.matmul.allow_tf32 = not larger_wmh
        torch.backends.cudnn.allow_tf32 = not larger_wmh
        proof.update(version=torch.__version__, gpu=props.name, conv3d=0,
                     tf32=bool(torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32))
        if larger_wmh:
            if proof["tf32"]:
                raise RuntimeError("Expected FP32 WMH without TF32")
            proof["conv_dtype"] = "float32"

        def verify(module, inputs, output):
            if isinstance(module, torch.nn.Conv3d):
                if (not inputs[0].is_cuda or not output.is_cuda or output.dtype != torch.float32
                        or (larger_wmh and (inputs[0].dtype != torch.float32
                                            or module.weight.dtype != torch.float32
                                            or torch.backends.cudnn.allow_tf32
                                            or torch.backends.cuda.matmul.allow_tf32))):
                    raise RuntimeError("Unexpected convolution device or precision")
                proof["conv3d"] += 1

        torch.nn.modules.module.register_module_forward_hook(verify)
    elif framework == "tensorflow":
        if Path(script).name == "mri_synthseg":
            os.environ["TF_CUDNN_WORKSPACE_LIMIT_IN_MB"] = "256"
            proof["cudnn_workspace_limit_mib"] = 256
        import tensorflow as tf

        physical = tf.config.list_physical_devices("GPU")
        if len(physical) != 1:
            raise RuntimeError("Expected one visible TensorFlow GPU")
        props = tf.config.experimental.get_device_details(physical[0])
        # Leave room for the CUDA context. The two full-grid segmentation
        # methods also need a contiguous final concatenation / softmax buffer.
        pool_mib = 17200
        if Path(script).name == "mri_synthseg":
            pool_mib = 18880 if "--parc" in args else 18432
        proof["pool_limit_mib"] = pool_mib
        tf.config.set_logical_device_configuration(
            physical[0], [tf.config.LogicalDeviceConfiguration(memory_limit=pool_mib)]
        )
        tf.debugging.set_log_device_placement(True)
        proof.update(version=tf.__version__, gpu=props["device_name"],
                     tf32=tf.config.experimental.tensor_float_32_execution_enabled())
    else:
        raise ValueError(framework)
    if proof["gpu"] != "NVIDIA H200":
        raise RuntimeError("This validation protocol requires an H200")
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    if framework == "torch":
        torch.cuda.synchronize()
        proof.update(allocated=torch.cuda.max_memory_allocated(),
                     reserved=torch.cuda.max_memory_reserved())
    else:
        proof.update(allocated=tf.config.experimental.get_memory_info("GPU:0")["peak"])
    Path("execution.json").write_text(json.dumps(proof, indent=2))
    output = Path("native.nii.gz")
    if not output.is_file() or output.stat().st_size == 0:
        # Some reference scripts catch a CUDA OOM, then report successful completion.
        raise RuntimeError("FreeSurfer wrote no output. Check reference.log for a CUDA error.")


if __name__ == "__main__":
    main()
