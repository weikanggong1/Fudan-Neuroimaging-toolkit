# Continuous T1 import through Talairach affine

`run_input_talairach_chain` connects the package's NIfTI import, single-run
copy, PyTorch conform, PyTorch SynthStrip, and PyTorch SynthMorph affine plus
Python LTA-to-MNI-XFM conversion in one process. It invokes no FreeSurfer or
FSL executable. The template and the two model weights are external files.
This is an early-stage chain, not complete recon-all; 33-class SynthSeg, N4,
surfaces and statistics are outside this call.

```python
from fnit.recon_all.input_talairach_chain import run_input_talairach_chain

report = run_input_talairach_chain(
    "sub-01_T1w.nii.gz", "/empty/sub01",
    "/external/weights", "/external/recon_all_assets",
    device="cpu", threads=4,
)
```

The same function has a module CLI (`python -m
fnit.recon_all.input_talairach_chain T1 SUBJECT_DIR --weights-dir WEIGHTS
--assets-dir ASSETS`). It requires an empty subject directory. The original
CPU run used source SHA-256
`8043810b543078220a876c1490b7b00d6b43560c02e248dca4e4af4222bd2284`;
the current chain additionally writes a voxel-space Talairach LTA.

A control-host CPU run used the original T1 SHA-256
`f20410a4efd8e6a05cd04d55730a4a5492ecf9ad1b234fe0fd4661e448270c6a`,
SynthStrip weight `37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33`,
SynthMorph affine weight `1ac5304b683036e5177f5b4ad38fa09fcbbe7883e742d6fa5bdaedd0e619ced6`,
and MNI305 stripped template
`fff93f13255a8d393c0e787fbfcfaf5eb379e88e955bda7e04e31552568878a4`.
The latter was copied to an external asset directory and checked against the
[verified asset manifest](ASSETS_VALIDATION.md). The asset downloader's
separate network attempt failed in this control-host session; the local checked
copy provided the exact required bytes.

| Output | Archived unmodified official | Archived hybrid |
| --- | ---: | ---: |
| `orig/001.mgz`, `rawavg.mgz`, `orig.mgz`, `synthstrip.mgz` | 0 voxel differences each; 284-byte MGH header, payload, dtype and affine exact | Same |
| `talairach.xfm` maximum 4×4 element difference | 1.526×10⁻⁵ | 3.052×10⁻⁵ |
| XFM displacement at eight input-grid corners, maximum | 0.0001569 mm | 0.0001355 mm |

The [comparison report](connected_input_talairach_comparison_20260926.json)
contains the four image hashes and all per-file gates. The
[run report](connected_input_talairach_cpu_20260926.json) records 0.499 s
import, 0.035 s copy, 2.117 s conform/tag, 6.039 s SynthStrip, and 16.051 s
Talairach. These are one CPU run's stage timings, not paired native timing or
an end-to-end speed ratio. The table above records the earlier CPU replay.
The current CUDA caller disables cuDNN TF32 during SynthStrip inference and
both matmul and cuDNN TF32 during SynthMorph affine inference, restoring the
entering flags after each call. On the same T1, `orig.mgz`,
`synthstrip.mgz`, `nu.mgz`, `T1.mgz`, `brainmask.mgz`, `norm.mgz`,
`ctrl_pts.mgz`, and `aseg.presurf.mgz` match every official voxel. The GCA
LTA is matrix-exact; the separate SynthMorph voxel LTA retains a maximum
element difference of 0.00008392 and an eTIV error of −0.894662 mm³. See
[the SynthStrip check](SYNTHSTRIP_TF32_UPSTREAM_FIX_20260927.md) and
[the later Talairach precision and downstream continuation](talairach_tf32_isolation_20260927/README.md).
Cortical outputs remain outside this targeted validation.

The current API also converts its saved affine LTA to
`transforms/talairach.xfm.lta` using Surfa, without a native executable. We
applied that conversion to the same saved Python affine from the above run,
without repeating model inference. Relative to the unmodified official voxel
LTA, source/target geometries were exact; the maximum matrix-element error
was 0.00012255, and the maximum displacement across eight input-grid corners
was 0.0004203 mm. Its determinant gives eTIV 1,310,267.038702 mm³ versus
1,310,266.552537 mm³ officially (absolute difference 0.486165 mm³). See
[the transform report](connected_talairach_voxel_lta_20260926.json) and
[replay comparator](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/validation/recon_all/python_gpu_port/experimental/compare_talairach_voxel_lta.py). The updated one-call API has been rerun from a new empty subject folder on accelerator-a-1; its SynthStrip inference took 9.80 s and reproduced the official voxel data. The earlier CPU voxel-LTA comparison above remains a separate historical replay.
