"""Fudan Neuroimaging Toolkit."""
__version__ = "0.17.0"


from ._public_api import PUBLIC_APIS as _PUBLIC_APIS

__all__ = tuple(_PUBLIC_APIS)


def __dir__():
    return sorted(set(globals()) | set(__all__))


# Types and explicit imports resolve lazily to the same modules as the public APIs.
_MODULE_NAMES = {
    'dictionary_learning': 'fit_dictionary_learning fit_dictionary_learning_streaming',
    'synthstrip': 'SynthStrip StripResult',
    'synthmorph': 'SynthMorph RegistrationResult apply_transform convert_warp_to_fsl',
    'wmh_synthseg': 'WMHSynthSeg WMHResult',
    'synthseg_parc': 'SynthSeg SynthSegResult SynthSegPlus SynthSegPlusResult',
    'gems': 'GEMSAtlas TorchGEMS TorchGEMSResult SubregionResult segment_4_subregions',
    'synthsr': 'SynthSR SynthSRResult SynthSRImage',
    'fast': 'TorchFAST FASTResult FASTConfig FASTTensorResult segment_t1',
    'applywarp': 'TorchApplyWarp ApplyWarpResult',
    'convertwarp': 'TorchConvertWarp WarpFieldResult',
    'invwarp': 'TorchInvWarp',
    'mcflirt': 'TorchMCFLIRT MCFLIRTResult',
    'flirt': 'FLIRTResult TorchFLIRT flirt_to_world_affine flirt_to_world_pull voxel_to_fsl_scaled_mm world_to_flirt_affine',
    'fnirt': 'TorchFNIRT TorchFNIRTResult FNIRTConfig GMFNIRTConfig T1FNIRTConfig TBSSFNIRTConfig resolve_fnirt_config',
    'topup': 'TorchTOPUP TOPUPResult TOPUPConfig run_ukb_topup',
    'eddy': 'TorchEDDY EDDYResult EDDYConfig run_ukb_eddy',
    'dtifit': 'TorchDTIFIT DTIFITResult select_shell',
    'amico_noddi': 'TorchAMICONODDI AMICONODDIResult AMICONODDIConfig',
    'mmorf': 'TorchMMORF MMORFResult MMORFConfig apply_mmorf_warp run_mmorf',
    'dmri_pipeline': 'DMRIPipeline DMRIPipelineResult STANDARD_MAP_NAMES',
    'bedpostx': 'TorchBEDPOSTX BedpostXResult',
    'probtrackx': 'TorchProbtrackX ProbTrackXResult',
    'fslmaths': 'run_fslmaths',
    'space_conversion': 'convert_space',
    'superbigflica': 'run_superbigflica',
    'bwas': 'run_bwas BWASResult',
    'fast_vbm': 'FastVBM FastVBMResult VBMRegistrationResult',
    'msm': 'MSMAllConfig MSMAllInputs run_msmall MSMAllRegressionResult run_msmall_regression prepare_msmall_inputs compute_msmall_variance_normalization',
    'fmri': 'FeatCoreResult run_feat_core BIDSInputs locate_bids_inputs BBRResult register_bbr FMRIVolumeResult fMRIVolume_pipeline T1MNIResult register_t1_to_mni resample_world ICAResult decompose_spatial_ica AromaResult run_aroma_pipeline classify_aroma denoise_aroma clean_confounds motion_regressors SurfaceHemisphere SurfaceProjectionResult create_fmriprep_cifti run_fmriprep_surface_projection MSMSulcConfig MSMSulcInputs prepare_msmsulc_inputs run_msmsulc FMRISurfaceResult fMRISurface_pipeline T1SurfacePair T1SurfaceGeometry T1SurfacePreparation prepare_fmriprep_surface_inputs prepare_t1w_surface_geometry',
    'connectome': 'UKBConnectome_pipeline UKBConnectome ConnectomeResult',
}
_EXPLICIT = {name: module for module, names in _MODULE_NAMES.items() for name in names.split()}


def __getattr__(name):
    from importlib import import_module

    if name in _PUBLIC_APIS:
        module_name, attribute = _PUBLIC_APIS[name]
    elif name in _EXPLICIT:
        module_name, attribute = _EXPLICIT[name], name
    else:
        raise AttributeError(name)
    value = getattr(import_module("." + module_name, __name__), attribute)
    globals()[name] = value
    return value
