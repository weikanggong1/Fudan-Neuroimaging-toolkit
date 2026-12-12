"""BIDS fMRI volume and surface commands."""

import argparse
import json
from pathlib import Path

from .end_to_end import fMRIVolume_pipeline
from .surface_pipeline import fMRISurface_pipeline


def _bids_options(parser):
    parser.add_argument("--bids-root", required=True)
    parser.add_argument("--derivatives-root", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--session")
    parser.add_argument("--task", default="rest")
    parser.add_argument("--run")
    parser.add_argument("--acquisition")
    parser.add_argument("--direction")
    parser.add_argument("--reconstruction")
    parser.add_argument("--echo")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")


def _options_json(path):
    if path is None:
        return {}
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("options JSON must contain an object")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fnit-fmri")
    commands = parser.add_subparsers(dest="command", required=True)
    volume = commands.add_parser("volume", help="原始 BIDS 同时生成 preproc 与 clean 体积 BOLD")
    _bids_options(volume)
    volume.add_argument("--mni-template", required=True)
    volume.add_argument("--mni-brain-mask")
    volume.add_argument("--t1w-image")
    volume.add_argument("--no-anatomical-cache", action="store_true",
                        help="本次重新计算解剖结果；默认复用匹配 T1w、模板和配置的缓存")
    volume.add_argument("--bbr-execution", choices=("batched", "reference", "cuda_fast"),
                        default="batched", help="cuda_fast 只切换 BBR 的自动 FLIRT 初值，边界搜索仍为 batched")
    volume.add_argument("--fnirt-execution", choices=("optimized", "reference"), default="optimized")
    volume.add_argument("--registration-backend", choices=("synthmorph", "fnirt"), default="synthmorph")
    volume.add_argument("--fnirt-preset", choices=("default", "gm", "t1", "tbss"))
    volume.add_argument("--synthstrip-weights")
    volume.add_argument("--synthmorph-weights")
    volume.add_argument("--ica-n-components", type=int)
    volume.add_argument("--ica-max-iter", type=int, default=500)
    volume.add_argument("--aroma-mode", choices=("nonaggr", "aggr"), default="nonaggr")
    volume.add_argument("--regress-wm", action="store_true")
    volume.add_argument("--regress-csf", action="store_true")
    volume.add_argument("--regress-motion", action="store_true")
    volume.add_argument("--motion-model", type=int, choices=(6, 12, 24), default=24)
    volume.add_argument("--bandpass", nargs=2, type=float)
    volume.add_argument("--confound-projection", choices=("orthogonal", "afni"), default="orthogonal")
    volume.add_argument("--global-signal", action="store_true")
    volume.add_argument("--batch-size", type=int, default=8)
    volume.add_argument("--motion-iterations", nargs=3, type=int, default=(1, 1, 1))
    volume.add_argument("--bold-reference-strategy", choices=("robust", "middle"), default="robust",
                        help="BOLD参考策略；robust 使用选帧、漂移归一和运动校正后中位数；middle保留旧对照")
    volume.add_argument("--highpass-cutoff-seconds", type=float, default=100)
    timing = volume.add_mutually_exclusive_group()
    timing.add_argument("--slice-timing", dest="slice_timing", action="store_true",
                        help="显式开启 preproc 切片时间校正；默认关闭")
    timing.add_argument("--ignore-slice-timing", dest="slice_timing", action="store_false",
                        help="关闭切片时间校正（默认）")
    volume.set_defaults(slice_timing=False)
    volume.add_argument("--slice-time-reference", type=float, default=0.5)
    volume.add_argument("--n-splits", type=int, default=1000)
    volume.add_argument("--random-state", type=int, default=0)
    surface = commands.add_parser("surface", help="原始 BIDS 自动 volume、三种重建选项，到 fsLR32k 与 91k CIFTI")
    _bids_options(surface)
    surface.add_argument("--recon-all", help="已有同源 subject 目录或 ZIP，只读输入")
    surface.add_argument("--recon-all-backend", choices=("fnit", "freesurfer", "provided"),
                         help="默认有 --recon-all 时 provided，否则 fnit")
    surface.add_argument("--recon-all-output-dir", help="新重建的持久目录，与只读输入分开")
    surface.add_argument("--recon-all-options-json", help="重建参数 JSON，完整参数见 surface 文档")
    surface.add_argument("--recon-all-weights-dir", help="FNIT recon-all 模型目录")
    surface.add_argument("--recon-all-assets-dir", help="FNIT recon-all GCA/atlas 目录")
    surface.add_argument("--recon-all-native-bin-dir", help="Conda 独立源码编译的 native 目录")
    surface.add_argument("--recon-all-threads", type=int, help="重建 CPU 线程数（默认 4）")
    surface.add_argument("--freesurfer-recon-all-command", help="freesurfer 模式的原版 recon-all")
    surface.add_argument("--fs-license", help="freesurfer 模式的个人许可证路径")
    surface.add_argument("--mris-expand-command", help="补齐 graymid 的独立编译 mris_expand")
    surface.add_argument("--require-volume", action="store_true", help="要求 volume 已完整，关闭自动运行")
    surface.add_argument("--volume-options-json", help="自动 volume 全部科学参数的 JSON")
    surface.add_argument("--mni-template", help="自动 volume 的 MNI res-2 T1w；默认读取 surface assets")
    surface.add_argument("--mni-brain-mask", help="自动 volume 的 MNI 脑掩膜")
    surface.add_argument("--t1w-image", help="显式选择配对 T1w，多 T1 时必需")
    surface.add_argument("--surface-assets-dir", required=True)
    surface.add_argument("--wb-command", default="wb_command")
    surface.add_argument("--threads", type=int,
                         help="左右半球共用的CPU总线程数；默认读取OMP_NUM_THREADS或PyTorch设置")
    surface.add_argument("--serial-hemispheres", action="store_true",
                         help="顺序执行左右半球，供数值和耗时对照")
    surface.add_argument("--signal", choices=("preproc", "clean"), default="preproc",
                         help="读取对应 volume 分支；默认 preproc，clean 须显式选择")
    surface.add_argument("--fsnative-to-t1w", help="4x4 forward scanner-RAS affine text file")
    surface.add_argument("--registered-spheres", nargs=2, help="L/R registered native spheres; skips estimation")
    surface.add_argument("--goodvoxels", help="optional 3D ROI on the T1w BOLD grid")
    surface.add_argument("--msm-config", help="official MSMSulc configuration file; default HCP schedule")
    surface.add_argument("--msm-execution", choices=("optimized", "reference"), default="optimized")
    surface.add_argument("--msmsulc-qc-policy", choices=("report", "repair", "error"), default="report",
                         help="native MSMSulc sphere QC: preserve/report, repair folds, or error")
    surface.add_argument("--msmall-inputs-json", help="Prepared L/R multimodal feature manifest for optional MSMAll refinement")
    surface.add_argument("--msmall-config", help="Official MSMAll configuration; defaults to the HCP three-level refinement")
    surface.add_argument("--msmall-qc-policy", choices=("report", "repair", "error"), default="report",
                         help="final MSMAll native sphere QC: preserve/report, repair folds, or error before projection")
    args = parser.parse_args(argv)
    common = dict(
        bids_root=args.bids_root, derivatives_root=args.derivatives_root,
        subject=args.subject, session=args.session, task=args.task, run=args.run,
        acquisition=args.acquisition, direction=args.direction,
        reconstruction=args.reconstruction, echo=args.echo,
        device=args.device, overwrite=args.overwrite,
    )
    if args.command == "volume":
        result = fMRIVolume_pipeline(
            **common, mni_template=args.mni_template,
            reuse_anatomical=not args.no_anatomical_cache,
            bbr_execution=args.bbr_execution, fnirt_execution=args.fnirt_execution,
            mni_brain_mask=args.mni_brain_mask, t1w_image=args.t1w_image,
            registration_backend=args.registration_backend,
            fnirt_config=args.fnirt_preset,
            synthstrip_weights=args.synthstrip_weights,
            synthmorph_weights=args.synthmorph_weights,
            ica_n_components=args.ica_n_components,
            ica_max_iter=args.ica_max_iter, aroma_mode=args.aroma_mode,
            regress_wm=args.regress_wm, regress_csf=args.regress_csf,
            regress_motion=args.regress_motion, motion_model=args.motion_model,
            bandpass=tuple(args.bandpass) if args.bandpass else None,
            confound_projection=args.confound_projection,
            global_signal=args.global_signal, batch_size=args.batch_size,
            motion_iterations=tuple(args.motion_iterations),
            bold_reference_strategy=args.bold_reference_strategy,
            highpass_cutoff_seconds=args.highpass_cutoff_seconds,
            slice_timing=args.slice_timing,
            slice_time_reference=args.slice_time_reference,
            n_splits=args.n_splits, random_state=args.random_state,
        )
        print(result.clean_mni)
    else:
        volume_options = _options_json(args.volume_options_json)
        for key in ("mni_template", "mni_brain_mask"):
            if getattr(args, key) is not None:
                volume_options[key] = getattr(args, key)
        recon_options = _options_json(args.recon_all_options_json)
        for key, value in {
            "weights_dir": args.recon_all_weights_dir,
            "assets_dir": args.recon_all_assets_dir,
            "native_bin_dir": args.recon_all_native_bin_dir,
            "threads": args.recon_all_threads,
            "command": args.freesurfer_recon_all_command,
            "fs_license": args.fs_license,
            "mris_expand_command": args.mris_expand_command,
        }.items():
            if value is not None:
                recon_options[key] = value
        result = fMRISurface_pipeline(
            **common, recon_all=args.recon_all,
            hcp_assets_dir=args.surface_assets_dir,
            wb_command=args.wb_command,
            signal=args.signal, fsnative_to_t1w=args.fsnative_to_t1w,
            registered_spheres=args.registered_spheres, goodvoxels=args.goodvoxels,
            msm_config=args.msm_config,
            msm_execution=args.msm_execution,
            msmsulc_qc_policy=args.msmsulc_qc_policy,
            msmall_inputs=args.msmall_inputs_json,
            msmall_config=args.msmall_config,
            msmall_qc_policy=args.msmall_qc_policy,
            parallel=not args.serial_hemispheres, cpu_threads=args.threads,
            recon_all_backend=args.recon_all_backend,
            recon_all_output_dir=args.recon_all_output_dir,
            recon_all_options=recon_options, t1w_image=args.t1w_image,
            auto_volume=not args.require_volume, volume_options=volume_options,
        )
        print(result.dtseries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
