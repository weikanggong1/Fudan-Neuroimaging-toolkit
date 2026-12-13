"""Regression tests for volume orchestration and its surface handoff."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from fnit.fast.algorithm import _OrderedConfig
from fnit.fast.pipeline import _OrderedFAST
from fnit.fmri import end_to_end, surface_pipeline
from fnit.fmri.derivatives import fmri_derivative_paths, sidecar


def _save(path, values, affine=None, tr=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.asarray(values, dtype=np.float32), np.eye(4) if affine is None else affine)
    image.header.set_xyzt_units("mm", "sec")
    if tr is not None:
        image.header.set_zooms((*image.header.get_zooms()[:3], tr))
    nib.save(image, path)
    return path


@pytest.fixture
def volume_dependencies(tmp_path, monkeypatch):
    """Isolate control flow: these model doubles are not numerical benchmarks."""
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text(json.dumps({"Name": "test", "BIDSVersion": "1.11.1"}))
    t1 = _save(root / "sub-01/anat/sub-01_T1w.nii.gz", np.ones((4, 5, 6)))
    bold = _save(root / "sub-01/func/sub-01_task-rest_bold.nii.gz", np.ones((4, 5, 6, 3)), tr=.8)
    sbref = _save(root / "sub-01/func/sub-01_task-rest_sbref.nii.gz", np.ones((4, 5, 6)))
    inputs = SimpleNamespace(
        t1w_images=(t1,), bold=bold, sbref=sbref, bids_root=root,
        subject="01", session=None, task="rest", tr=.8,
        bold_metadata={"TaskName": "Resting State"},
    )
    asset = nib.load(Path(end_to_end.__file__).parent / "assets/mask_csf.nii.gz")
    template = _save(tmp_path / "MNI.nii.gz", np.ones(asset.shape), asset.affine)
    weights = tmp_path / "test.weights"
    weights.write_bytes(b"model-double")
    state = SimpleNamespace(csf_pve=0., wm_pve=1., resampled_sources=[], aroma_kwargs=None)

    class ArrayImage:
        def __init__(self, values, affine=None):
            self.data = values
            self.affine = np.eye(4) if affine is None else affine

        def save(self, path):
            _save(Path(path), self.data, self.affine)

    class Strip:
        def __init__(self, **kwargs):
            self.model_path = weights

        def __call__(self, path):
            image = nib.load(path)
            return SimpleNamespace(
                image=ArrayImage(np.asarray(image.dataobj), image.affine),
                mask=ArrayImage(np.ones(image.shape), image.affine),
            )

    def anatomical(t1w, mni_template, **kwargs):
        state.anatomical_kwargs = kwargs
        output = kwargs["work_dir"] / "anatomical"
        _save(output / "T1_brain.nii.gz", np.ones((4, 5, 6)))
        _save(output / "T1_mask.nii.gz", np.ones((4, 5, 6)))
        _save(output / "T1_pve_wm.nii.gz", np.full((4, 5, 6), state.wm_pve))
        _save(output / "T1_pve_csf.nii.gz", np.full((4, 5, 6), state.csf_pve))
        _save(output / "T1_wmseg.nii.gz", np.full((4, 5, 6), state.wm_pve >= .5))
        template_image = nib.load(mni_template)
        _save(output / "MNI_mask.nii.gz", np.ones(template_image.shape), template_image.affine)
        _save(output / "pull.nii.gz", np.zeros((*template_image.shape, 3)), template_image.affine)
        return SimpleNamespace(
            path=lambda name: output / name, reused=False, fingerprint=None,
            timing_seconds={name: 0. for name in ("t1_synthstrip", "template_preparation", "fast", "t1_to_mni_affine", "t1_to_mni_nonlinear", "warp_conversion", "anatomical_cache_lookup")},
            registration=SimpleNamespace(pull_ras=output / "pull.nii.gz", qc=None),
        )

    def feat(**kwargs):
        state.feat_kwargs = kwargs
        output = kwargs["output_dir"]
        reference = nib.load(str(kwargs["reference_image"]))
        epi = _save(output / "example_func.nii.gz", np.asarray(reference.dataobj), reference.affine)
        mask = _save(output / "mask.nii.gz", np.ones((4, 5, 6)))
        filtered = _save(output / "filtered_func_data.nii.gz", np.ones((4, 5, 6, 3)), tr=.8)
        motion = output / "motion.par"
        np.savetxt(motion, np.zeros((3, 6)))
        matrices = output / "motion_matrices"
        matrices.mkdir()
        for frame in range(3):
            np.savetxt(matrices / f"MAT_{frame:04d}", np.eye(4))
        return SimpleNamespace(output_dir=output, mask=mask, filtered_func_data=filtered,
                               motion_parameters=motion, motion_matrices=matrices)

    def bbr_save(output, omat):
        _save(Path(output), np.ones((4, 5, 6)))
        np.savetxt(omat, np.eye(4))

    def bbr(**kwargs):
        state.bbr_kwargs = kwargs
        return SimpleNamespace(
            matrix=np.eye(4), moving_to_fixed_world=np.eye(4), save=bbr_save,
            phase_timings={name: .01 for name in ("initial_flirt", "boundary_preparation", "coarse_bbr", "local_bbr", "final_resampling")},
        )

    def resample(source, reference, matrix, output, **kwargs):
        state.resampled_sources.append(Path(source).name)
        target = nib.load(reference)
        source_image = nib.load(source)
        shape = target.shape + source_image.shape[3:]
        values = np.full(shape, np.asarray(source_image.dataobj).mean(), dtype=np.float32)
        return _save(Path(output), values, target.affine, tr=.8 if len(shape) == 4 else None)

    def aroma(**kwargs):
        state.aroma_kwargs = kwargs
        output = kwargs["output_dir"]
        clean = _save(output / "clean.nii.gz", np.ones((4, 5, 6, 3)), tr=.8)
        noise = output / "noise.txt"
        noise.write_text("1\n")
        return SimpleNamespace(
            denoised_bold=clean, confounds_cleaned_bold=None, noise_components=noise,
            ica=SimpleNamespace(n_components=2, converged=True, n_iterations=12),
        )

    class TissueSampler:
        def __init__(self, **kwargs):
            pass

        def applyxfm(self, moving, fixed, *, init):
            destination = tmp_path / (Path(moving).stem + "_epi.nii.gz")
            path = resample(moving, fixed, init, destination)
            return SimpleNamespace(moved=nib.load(path))

    monkeypatch.setattr(end_to_end, "locate_bids_inputs", lambda *args, **kwargs: inputs)
    monkeypatch.setattr(end_to_end, "SynthStrip", Strip)
    monkeypatch.setattr(end_to_end, "prepare_anatomical", anatomical)
    monkeypatch.setattr(end_to_end, "run_feat_core", feat)
    monkeypatch.setattr("fnit.fmri.bbr.register_bbr", bbr)
    monkeypatch.setattr(end_to_end, "_resample_final_volume", resample)
    monkeypatch.setattr(end_to_end, "run_aroma_pipeline", aroma)
    monkeypatch.setattr(end_to_end, "TorchFLIRT", TissueSampler)
    # This fixture tests orchestration, independently of the fixed-template gate.
    monkeypatch.setattr(end_to_end, "_standard_template_identity", lambda path: {
        "StandardSpace": "MNI152NLin6Asym",
        "StandardTemplateIdentity": "TemplateFlow:MNI152NLin6Asym:res-02",
        "StandardTemplateSHA256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    })
    state.inputs = inputs
    state.call = dict(
        bids_root=root, derivatives_root=tmp_path / "derivatives", subject="01",
        mni_template=template, device="cpu", synthstrip_weights=weights, synthmorph_weights=weights,
    )
    return state


def test_aroma_only_does_not_require_unused_csf_or_wm_masks(volume_dependencies):
    state = volume_dependencies
    state.wm_pve = .6  # Present for BBR, but below the optional regression threshold.
    result = end_to_end.fMRIVolume_pipeline(**state.call)
    assert result.clean_mni.is_file()
    assert state.aroma_kwargs["wm_mask"] is None
    assert state.aroma_kwargs["regression_csf_mask"] is None
    assert not any(name.startswith("T1_pve_") for name in state.resampled_sources)


def test_robust_reference_is_shared_by_hmc_bbr_and_published_output(volume_dependencies, monkeypatch):
    """A supplied robust target must survive the full orchestration handoff."""
    state = volume_dependencies
    state.inputs.sbref = None
    calls = []

    def reference_builder(bold, output_dir, **options):
        calls.append((bold, options))
        target = _save(output_dir / "bold_reference.nii.gz", np.full((4, 5, 6), 42.))
        metadata = output_dir / "bold_reference.json"
        metadata.write_text(json.dumps({"strategy": "robust", "selected_indices": [0, 1]}))
        return SimpleNamespace(reference=target, metadata=metadata)

    monkeypatch.setattr(end_to_end, "prepare_bold_reference", reference_builder)
    result = end_to_end.fMRIVolume_pipeline(**state.call)
    assert len(calls) == 1 and calls[0][0] == state.inputs.bold
    assert state.feat_kwargs["reference_image"].name == "bold_reference.nii.gz"
    assert state.bbr_kwargs["epi"].name == "example_func.nii.gz"
    np.testing.assert_array_equal(np.asarray(nib.load(result.bold_reference).dataobj), 42.)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["FNIT"]["Configuration"]["bold_reference"]["selected_indices"] == [0, 1]
    assert json.loads(sidecar(result.bold_reference).read_text())["FNIT"]["Reference"]["strategy"] == "robust"
    actual_reference_sha = hashlib.sha256(result.bold_reference.read_bytes()).hexdigest()
    assert json.loads(sidecar(result.bold_reference).read_text())["FNIT"]["SHA256"] == actual_reference_sha
    assert actual_reference_sha != hashlib.sha256(state.inputs.bold.read_bytes()).hexdigest()


def test_middle_reference_retains_the_legacy_comparison_without_calling_builder(volume_dependencies, monkeypatch):
    state = volume_dependencies
    state.inputs.sbref = None

    def unexpected_builder(*args, **kwargs):
        raise AssertionError("legacy comparison must retain the original middle frame")

    monkeypatch.setattr(end_to_end, "prepare_bold_reference", unexpected_builder)
    result = end_to_end.fMRIVolume_pipeline(**state.call, bold_reference_strategy="middle")
    assert json.loads(result.metadata.read_text())["FNIT"]["Configuration"]["bold_reference"]["selected_indices"] == [1]
    assert json.loads(sidecar(result.bold_reference).read_text())["FNIT"]["SHA256"] == hashlib.sha256(result.bold_reference.read_bytes()).hexdigest()


def test_default_volume_keeps_slice_timing_disabled_with_bids_onsets(volume_dependencies):
    state = volume_dependencies
    state.inputs.bold_metadata.update({"RepetitionTime": .8,
                                      "SliceTiming": [0., .1, .2, .3, .4, .5]})
    # Three frames would fail the STC kernel's length check if accidentally run.
    result = end_to_end.fMRIVolume_pipeline(**state.call)
    metadata = json.loads(sidecar(result.preproc_mni).read_text())
    assert metadata["SliceTimingCorrected"] is False
    assert "StartTime" not in metadata
    assert metadata["FNIT"]["Configuration"]["slice_timing"] is False


@pytest.mark.parametrize("flags,enabled", [([], False), (["--slice-timing"], True),
                                        (["--ignore-slice-timing"], False)])
def test_volume_cli_slice_timing_is_opt_in(monkeypatch, flags, enabled):
    from fnit.fmri import cli
    calls = []
    def run(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(clean_mni=Path("output.nii.gz"))
    monkeypatch.setattr(cli, "fMRIVolume_pipeline", run)
    cli.main(["volume", "--bids-root", "bids", "--derivatives-root", "derivatives",
              "--subject", "01", "--mni-template", "template.nii.gz", *flags])
    assert calls[0]["slice_timing"] is enabled


def test_explicit_symlink_t1_retains_its_bids_source(volume_dependencies, tmp_path):
    state = volume_dependencies
    logical_t1 = state.inputs.t1w_images[0]
    actual_t1 = tmp_path / "external" / "t1.nii.gz"
    actual_t1.parent.mkdir()
    actual_t1.write_bytes(logical_t1.read_bytes())
    logical_t1.unlink()
    logical_t1.symlink_to(actual_t1)
    result = end_to_end.fMRIVolume_pipeline(**state.call, t1w_image=logical_t1)
    metadata = json.loads(result.metadata.read_text())
    assert metadata["FNIT"]["SourceT1w"] == "sub-01/anat/sub-01_T1w.nii.gz"
    assert "bids:raw:sub-01/anat/sub-01_T1w.nii.gz" in metadata["Sources"]


def test_requested_csf_regression_rejects_empty_tissue_mask(volume_dependencies):
    with pytest.raises(ValueError, match="regress_csf=True requires a nonempty EPI CSF mask"):
        end_to_end.fMRIVolume_pipeline(**volume_dependencies.call, regress_csf=True)


def test_only_requested_native_tissue_mask_is_prepared(volume_dependencies):
    state = volume_dependencies
    end_to_end.fMRIVolume_pipeline(**state.call, regress_wm=True)
    assert state.aroma_kwargs["wm_mask"] is not None
    assert state.aroma_kwargs["regression_csf_mask"] is None
    assert "T1_pve_wm.nii.gz" in state.resampled_sources
    assert "T1_pve_csf.nii.gz" not in state.resampled_sources


def test_volume_metadata_preserves_task_and_execution_settings(volume_dependencies):
    state = volume_dependencies
    result = end_to_end.fMRIVolume_pipeline(
        **state.call, ica_n_components=2, ica_max_iter=123, aroma_mode="aggr",
        motion_model=12, bandpass=(.01, .1), global_signal=True, confound_projection="afni",
        highpass_cutoff_seconds=80., batch_size=3, motion_iterations=(4, 3, 2),
        n_splits=17, random_state=29,
    )
    metadata = json.loads(result.metadata.read_text())
    assert metadata["TaskName"] == "Resting State"
    assert metadata["FNIT"]["Signal"] == "clean"
    configuration = metadata["FNIT"]["Configuration"]
    expected = {
        "ica_n_components": 2, "ica_max_iter": 123, "aroma_mode": "aggr",
        "motion_model": 12, "bandpass": [.01, .1], "global_signal": True, "confound_projection": "afni",
        "highpass_cutoff_seconds": 80., "batch_size": 3,
        "motion_iterations": [4, 3, 2], "n_splits": 17, "random_state": 29,
    }
    for key, value in expected.items():
        assert configuration[key] == value
    assert state.aroma_kwargs["confound_projection"] == "afni"
    assert configuration["fast_config"] == json.loads(json.dumps(asdict(_OrderedConfig())))
    assert configuration["weights"]["synthstrip"]["SizeBytes"] == len(b"model-double")
    source = metadata["FNIT"]["Source"]
    assert source["SourceSHA256"]["fmri/end_to_end.py"] == hashlib.sha256(Path(end_to_end.__file__).read_bytes()).hexdigest()
    assert all(not Path(key).is_absolute() for key in source["SourceSHA256"])
    assert metadata["FNIT"]["Denoising"] == {"Method": "ICA-AROMA", "Mode": "aggr", "Completed": True}
    preproc_metadata = json.loads(sidecar(result.preproc_mni).read_text())
    assert preproc_metadata["FNIT"]["Denoising"] == {"Method": None, "Mode": None, "Completed": False}
    assert preproc_metadata["FNIT"]["IntensityNormalization"] is None
    assert preproc_metadata["FNIT"]["ConfoundRegression"] == {"wm": False, "csf": False, "motion": False}
    assert result.motion_pull.is_file() and result.mni_pull.is_file()
    assert metadata["FNIT"]["Report"]["configuration"] == configuration
    assert configuration["reuse_anatomical"] is True
    assert configuration["anatomical_cache"] == {"reused": False, "fingerprint": None}
    assert configuration["bbr_execution_requested"] == "auto"
    assert configuration["bbr_execution"] == state.bbr_kwargs["execution"] == "batched"
    assert configuration["fnirt_execution"] == "optimized"
    assert state.anatomical_kwargs["reuse"] is True


def test_fast_metadata_matches_source_ordered_anatomical_estimator():
    assert asdict(_OrderedConfig()) == asdict(_OrderedFAST(device="cpu").config)


def test_volume_template_identity_rejects_matching_header_with_wrong_content(tmp_path):
    template = nib.load(Path(end_to_end.__file__).parent / "assets/mask_csf.nii.gz")
    lookalike = _save(tmp_path / "lookalike.nii.gz", np.ones(template.shape), template.affine)
    with pytest.raises(ValueError, match="content is not the verified TemplateFlow"):
        end_to_end._standard_template_identity(lookalike)


def test_second_run_rejects_changed_shared_t1_without_publishing(volume_dependencies):
    state = volume_dependencies
    first = end_to_end.fMRIVolume_pipeline(**state.call)
    _save(first.t1_brain, np.full((4, 5, 6), 2.))
    state.inputs.bold = _save(
        state.inputs.bold.with_name("sub-01_task-rest_run-2_bold.nii.gz"),
        np.ones((4, 5, 6, 3)), tr=state.inputs.tr,
    )
    second_paths = fmri_derivative_paths(state.inputs, state.inputs.t1w_images[0], state.call["derivatives_root"])
    with pytest.raises(FileExistsError, match="shared T1w derivative differs"):
        end_to_end.fMRIVolume_pipeline(**state.call)
    assert not second_paths.clean_mni.exists()
    assert not second_paths.preproc_mni.exists()
    np.testing.assert_array_equal(nib.load(first.t1_brain).get_fdata(), 2.)


def test_registration_execution_and_cache_options_are_forwarded_and_recorded(volume_dependencies):
    state = volume_dependencies
    result = end_to_end.fMRIVolume_pipeline(
        **state.call, registration_backend="fnirt", fnirt_execution="reference",
        bbr_execution="reference", reuse_anatomical=False,
    )
    configuration = json.loads(result.metadata.read_text())["FNIT"]["Configuration"]
    assert configuration["reuse_anatomical"] is False
    assert configuration["fnirt_execution"] == configuration["bbr_execution"] == "reference"
    assert configuration["fnirt_config"] is not None
    assert "synthmorph" not in configuration["weights"]
    assert state.anatomical_kwargs["reuse"] is False
    assert state.anatomical_kwargs["fnirt_execution"] == "reference"
    assert state.bbr_kwargs["execution"] == "reference"


def _handoff_metadata(inputs, *, legacy=False):
    details = {"SourceT1w": inputs.t1w_images[-1].relative_to(inputs.bids_root).as_posix(),
               "StandardSpace": "MNI152NLin6Asym",
               "StandardTemplateIdentity": "TemplateFlow:MNI152NLin6Asym:res-02",
               "StandardTemplateSHA256": "a" * 64}
    if legacy:
        details["Report"] = {"aroma_mode": "nonaggr", "ica_converged": True}
    else:
        details["Denoising"] = {"Method": "ICA-AROMA", "Mode": "nonaggr", "Completed": True}
    return {
        "RepetitionTime": inputs.tr,
        "Sources": [f"bids:raw:{path.relative_to(inputs.bids_root).as_posix()}"
                    for path in (inputs.bold, inputs.t1w_images[-1])],
        "FNIT": details,
    }


@pytest.mark.parametrize("legacy", [False, True])
def test_surface_accepts_aroma_only_volume_metadata(volume_dependencies, legacy):
    inputs = volume_dependencies.inputs
    surface_pipeline._validate_volume_metadata(_handoff_metadata(inputs, legacy=legacy), inputs, inputs.t1w_images[-1])


@pytest.mark.parametrize("problem", ["sources", "tr", "incomplete"])
def test_surface_rejects_invalid_volume_handoff(volume_dependencies, problem):
    inputs = volume_dependencies.inputs
    metadata = _handoff_metadata(inputs)
    if problem == "sources":
        metadata["Sources"] = []
    elif problem == "tr":
        metadata["RepetitionTime"] = 2.
    else:
        metadata["FNIT"]["Denoising"]["Completed"] = False
    with pytest.raises(ValueError):
        surface_pipeline._validate_volume_metadata(metadata, inputs, inputs.t1w_images[-1])


def test_surface_uses_selected_t1_before_checking_anatomical_derivative(volume_dependencies, monkeypatch, tmp_path):
    inputs = volume_dependencies.inputs
    second = _save(inputs.bids_root / "sub-01/anat/sub-01_acq-second_T1w.nii.gz", np.ones((4, 5, 6)))
    inputs.t1w_images = (inputs.t1w_images[0], second)
    root = tmp_path / "surface_derivatives"
    paths = fmri_derivative_paths(inputs, second, root)
    _save(paths.clean_native, np.ones((4, 5, 6, 3)), tr=inputs.tr)
    _save(paths.clean_mni, np.ones((4, 5, 6, 3)), tr=inputs.tr)
    _save(paths.t1_brain, np.ones((4, 5, 6)))
    paths.bbr_matrix.write_text("matrix")
    sidecar(paths.clean_mni).write_text(json.dumps(_handoff_metadata(inputs)))
    sidecar(paths.clean_native).write_text(json.dumps(_handoff_metadata(inputs)))
    monkeypatch.setattr(surface_pipeline, "locate_bids_inputs", lambda *args, **kwargs: inputs)
    # Passing handoff validation reaches the missing asset, not the first T1's nonexistent derivative.
    # The read-only inspector now reports missing external assets as an
    # invalid handoff; it still resolves the metadata-selected T1 first.
    with pytest.raises(ValueError, match="atlasroi"):
        surface_pipeline.fMRISurface_pipeline(inputs.bids_root, root, subject="01", recon_all=tmp_path / "recon", hcp_assets_dir=tmp_path / "assets", device="cpu", signal="clean")


def test_native_derivative_must_match_raw_reference_grid_and_tr(volume_dependencies):
    inputs = volume_dependencies.inputs
    valid = nib.load(inputs.bold)
    surface_pipeline._validate_native_bold(valid, inputs)
    shifted = valid.affine.copy()
    shifted[0, 3] = 1
    wrong_grid = nib.Nifti1Image(np.asarray(valid.dataobj), shifted, valid.header.copy())
    with pytest.raises(ValueError, match="reference grid"):
        surface_pipeline._validate_native_bold(wrong_grid, inputs)
    wrong_tr = nib.Nifti1Image(np.asarray(valid.dataobj), valid.affine, valid.header.copy())
    wrong_tr.header.set_zooms((*wrong_tr.header.get_zooms()[:3], 2.))
    with pytest.raises(ValueError, match="TR differs"):
        surface_pipeline._validate_native_bold(wrong_tr, inputs)
