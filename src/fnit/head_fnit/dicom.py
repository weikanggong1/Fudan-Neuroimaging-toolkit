"""Convert one HEAD UIH examination to raw BIDS and scanner supplements."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import nibabel as nb
import numpy as np


def _dump(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _label(value, prefix):
    value = str(value).removeprefix(prefix + "-")
    if not re.fullmatch("[a-zA-Z0-9]+", value):
        raise ValueError("Expected an alphanumeric " + prefix + " label")
    return prefix + "-" + value


def _copy_image(source, target):
    # Do not re-quantize scaled phase, fieldmap or signed susceptibility values.
    with gzip.open(source, "rb") as src, target.open("xb") as dst:
        header = bytearray(src.read(352))
        if (len(header) != 352 or header[344:348] != b"n+1\0" or header[348]
                or float(nb.Nifti1Header(bytes(header[:348]))["vox_offset"]) != 352):
            raise ValueError("Expected single-file NIfTI-1 without extensions")
        header[148:252] = bytes(104)
        header[328:344] = bytes(16)
        with gzip.GzipFile(filename="", fileobj=dst, mode="wb", compresslevel=2, mtime=0) as out:
            out.write(header)
            shutil.copyfileobj(src, out, 2**20)


def _series(meta):
    description = meta.get("SeriesDescription", "").lower()
    protocol = meta.get("ProtocolName", "").lower()
    if re.search(r"mpr|batch|_crop|scout|motion curve", description):
        return None
    if protocol.startswith("t1_gre") and "fsp" in protocol:
        return "hippo" if "hippo" in protocol else "T1w"
    if protocol.startswith("t2_"):
        if "flair" in protocol:
            return "FLAIR"
        if "mx3d" in protocol or "fse" in protocol:
            return "T2w"
    if protocol.startswith("tof3d") and "mip" not in description:
        return "tof"
    if protocol.startswith("qsm_"):
        return {"m":"mag", "p":"phase", "localp":"LocalPhase", "qsm":"QSM",
                "deltap":"DeltaP", "minip":"MinIP", "swi":"SWI",
                "minip_c":"MinIPcombined", "swi_c":"SWIcombined"}.get(
                    description[len(protocol)+1:]) if description.startswith(protocol+"_") else None
    if protocol.startswith("epi_bold"):
        return "boldref" if description.endswith("_ref") else "bold"
    if protocol.startswith(("noddi", "epi_dti")):
        label = "NODDI" if protocol.startswith("noddi") else "DTI64"
        if "_b0" in protocol:
            return label+"_reverse"
        return label+("_ref" if description.endswith("_ref") else "_diff")
    if protocol.startswith(("b0_fieldmap", "b0map")):
        return {"echo1":"B0mag1", "echo2":"B0mag2", "b0map":"B0phaseUnscaled"}.get(
            description.rsplit("_", 1)[-1])
    if protocol.startswith("asl_"):
        return {"ctrl":"control", "tag":"label", "m0":"ASLM0", "sub":"ASLsubtraction",
                "cbf":"ASLcbf", "rgbcbf":"ASLdisplay"}.get(description.rsplit("_", 1)[-1])
    if protocol.startswith("epi_dwi_msh"):
        return {"adc":"MSHADC", "b0":"MSHb0", "b1000":"MSHb1000"}.get(description.rsplit("_",1)[-1])
    return None


def _clean(meta):
    # Limit the JSON to acquisition, geometry and verified unit metadata.
    keys = """Manufacturer ManufacturersModelName MagneticFieldStrength ImagingFrequency
    SoftwareVersions MRAcquisitionType Modality SeriesNumber ProtocolName SeriesDescription
    ImageType EchoTime EchoNumber RepetitionTime RepetitionTimeExcitation InversionTime
    FlipAngle SliceThickness SpacingBetweenSlices SliceTiming SliceEncodingDirection
    PhaseEncodingDirection InPlanePhaseEncodingDirectionDICOM ReconMatrixPE
    AcquisitionMatrixPE PhaseEncodingSteps PercentPhaseFOV PercentSampling
    MultibandAccelerationFactor ParallelReductionFactorInPlane ParallelAcquisitionTechnique
    EffectiveEchoSpacing TotalReadoutTime PixelBandwidth BandwidthPerPixelPhaseEncode
    ImageOrientationPatientDICOM ImagePositionPatient ConversionSoftware ConversionSoftwareVersion
    Units UnitsConfirmed UnitSource QSMUnitSource VerifiedVoxelCount DICOMSliceCount QSMUnitVersion
    ReceiveCoilName ReceiveCoilActiveElements MatrixCoilMode CoilCombinationMethod PulseSequenceType
    ScanningSequence SequenceVariant ScanOptions MRAcquisitionType PartialFourier PartialFourierDirection
    NumberOfAverages VariableFlipAngleFlag PhaseEncodingSteps PixelBandwidth UIHStorage UIHPhase ScaleToPPB PhysicalPolarityConfirmed SignInverted
    UIHASLContext UIHASLVolumeOnsets RepetitionTimePreparation PostLabelingDelay
    LabelingDuration BackgroundSuppression ArterialSpinLabelingType M0Type""".split()
    return {k:meta[k] for k in keys if k in meta}


def _paired_asl(records, image, meta, emit, stem, folder):
    groups = ["control", "label"]
    if not all(records[k] for k in groups + ["ASLM0"]):
        return False
    first = image("control")
    frames = []
    for key in groups:
        source = image(key)
        values = meta(key)
        times = values.get("UIHASLVolumeOnsets", [])
        delays = values.get("PostLabelingDelay", [])
        if (values.get("UIHASLContext") != key or source.ndim != 4
                or not isinstance(delays, list) or len(times) != source.shape[3]
                or len(delays) != len(times) or not values.get("LabelingDuration")
                or not values.get("RepetitionTimePreparation")):
            return False
        if (not np.allclose(source.affine, first.affine, atol=.001) or source.shape != first.shape
                or any(values[x] != meta("control")[x] for x in ("LabelingDuration","RepetitionTimePreparation"))):
            raise ValueError("Incompatible ASL control and label acquisitions")
        frames.extend((float(t), key, i, float(delays[i])) for i,t in enumerate(times))
    frames.sort()
    if (not np.isfinite([r[0] for r in frames]).all() or any(a[0]==b[0] and a[1]!=b[1] for a,b in zip(frames,frames[1:]))
            or not all(np.isfinite(r[3]) and r[3] > 0 for r in frames)
            or sorted(r[3] for r in frames if r[1]=="control") != sorted(r[3] for r in frames if r[1]=="label")):
        return False
    data = {k:image(k).get_fdata(dtype=np.float32) for k in groups}
    volume = np.stack([data[k][...,i] for _,k,i,_ in frames], axis=-1)
    target = folder/(stem+"acq-mPLD_asl")
    result = nb.Nifti1Image(volume, first.affine)
    info = _clean(meta("control"))
    for field in ("SeriesNumber","SeriesDescription","InversionTime","RepetitionTime",
                  "ImageType","TotalReadoutTime","UIHASLContext","UIHASLVolumeOnsets","RepetitionTimeExcitation"):
        info.pop(field, None)
    info.update(PostLabelingDelay=[r[3] for r in frames], M0Type="Separate", TotalAcquiredPairs=len(frames)//2)
    result.header.set_zooms((*first.header.get_zooms()[:3], info["RepetitionTimePreparation"]))
    result.header.set_xyzt_units("mm","sec")
    folder.mkdir(exist_ok=True,parents=True)
    nb.save(result,str(target)+".nii.gz")
    _dump(target.with_suffix(".json"),info)
    target.with_name(target.name+"context.tsv").write_text("volume_type\n"+"".join(r[1]+"\n" for r in frames))
    emit("ASLM0","perf_pending","acq-mPLD_m0scan",dict(RepetitionTimePreparation=info["RepetitionTimePreparation"]))
    return True

def organize(converted, root, subject, session):
    """Route UIH HEAD acquisitions by protocol, description, echo time and geometry."""
    root = Path(root)
    relative = Path(subject)/session
    stem = subject+"_"+session+"_"
    raw, extra = root/"bids"/relative, root/"supplemental"/relative
    raw.mkdir(parents=True, exist_ok=False)
    extra.mkdir(parents=True, exist_ok=False)
    _dump(root/"bids/dataset_description.json",
          dict(Name="HEAD MRI", BIDSVersion="1.10.0", DatasetType="raw"))
    (root/"bids/README").write_text(
        "HEAD MRI visit. Resting-state BOLD is assigned by the HEAD protocol. "
        "See the separate conversion report and scanner supplements. "
        "Images have not been defaced.\n", encoding="utf-8")
    entries = defaultdict(list)
    skipped = []
    for file in sorted(Path(converted).glob("*.json")):
        if not file.with_suffix(".nii.gz").is_file():
            continue
        meta = json.loads(file.read_text(encoding="utf-8-sig"))
        key = _series(meta)
        if key and str(meta.get("Manufacturer","")).strip().upper() == "UIH":
            entries[key].append((file,meta))
        else:
            skipped.append(meta.get("SeriesNumber"))
    multi = {"phase","mag","SWI","MinIP","LocalPhase"}
    for k, values in entries.items():
        if k in multi:
            values.sort(key=lambda p:float(p[1]["EchoTime"]))
            times = [float(t[1]["EchoTime"]) for t in values]
            if not all(np.isfinite(t) and 0<t<1 for t in times) or not np.all(np.diff(times)>0):
                raise ValueError("Ambiguous or invalid echo times for "+k)
        elif len(values) != 1:
            raise ValueError("Select one acquisition per HEAD role: "+k)
    if not any(entries[k] for k in ("T1w","T2w","FLAIR","mag","tof","bold","DTI64_diff","NODDI_diff")):
        raise ValueError("No recognized HEAD source volumes")
    if entries["QSM"] and not all(entries["QSM"][0][1].get(k) for k in
                                       ("UnitsConfirmed","UnitSource","VerifiedVoxelCount","UIHStorage")):
        raise ValueError("UIH QSM could not be verified with the raw scanner series")
    def image(k, i=0):
        return nb.load(entries[k][i][0].with_suffix(".nii.gz"))
    def meta(k, i=0):
        return entries[k][i][1]
    def same(a,b,i=0):
        x,y=image(a,i),image(b,i)
        return x.shape[:3]==y.shape[:3] and np.allclose(x.affine,y.affine,rtol=0,atol=.001)
    def emit(k,folder,suffix,attributes=None,i=0):
        if not entries[k]:
            return
        parent = raw if folder in ("anat","func","dwi","fmap") else extra
        target = parent/folder/(stem+suffix)
        target.parent.mkdir(exist_ok=True,parents=True)
        f,source=entries[k][i]
        output = _clean(source)
        output.update(attributes or {})
        if k.endswith("_ref") or k=="boldref":
            for field in ("EffectiveEchoSpacing","TotalReadoutTime"):
                output.pop(field,None)
        if folder not in ("func","dwi","fmap"):
            output.pop("TotalReadoutTime",None)
        if k=="QSM" and (output.get("Units")!="ppb" or not output.get("UnitSource")):
            raise ValueError("QSM requires verified UIH ppb metadata")
        if k=="ASLM0" and folder=="perf_pending":
            for field in ("RepetitionTime","RepetitionTimeExcitation","InversionTime","PostLabelingDelay"):
                output.pop(field,None)
        dest=target.with_suffix(".nii.gz")
        _copy_image(f.with_suffix(".nii.gz"),dest)
        if k in ("phase", "LocalPhase", "DeltaP"):
            if output.get("Units") == "rad":
                expected = {"phase": "P", "LocalPhase": "LOCALP", "DeltaP": "DELTAP"}[k]
                if (output.get("UIHPhase", {}).get("Type") != expected
                        or not output.get("UnitsConfirmed")
                        or hashlib.sha256(f.with_suffix(".nii.gz").read_bytes()).hexdigest()
                        != source.get("ImageSHA256")):
                    raise ValueError("Unverified UIH phase source")
            else:
                output["Units"] = "arbitrary"
        if k=="QSM" or output.get("UIHPhase"):
            output["ImageSHA256"]=hashlib.sha256(dest.read_bytes()).hexdigest()
        _dump(target.with_suffix(".json"),output)
        return target
    for k,name in (("T1w","acq-wholebrain_T1w"),("T2w","T2w"),("FLAIR","FLAIR"),
                   ("hippo","acq-hippo_T1w"),("tof","acq-TOF_angio")):
        emit(k,"anat",name)
    if entries["phase"]:
        if len(entries["mag"])!=len(entries["phase"]) or not all(
                same("mag","phase",i) and np.isclose(meta("mag",i)["EchoTime"],meta("phase",i)["EchoTime"])
                for i in range(len(entries["mag"]))):
            raise ValueError("Unpaired GRE echoes")
    for k in ("mag","phase"):
        for i in range(len(entries[k])):
            emit(k,"anat",f"acq-QSM_echo-{i+1}_part-{k}_MEGRE",i=i)
    for k in ("SWI","MinIP","LocalPhase"):
        for i in range(len(entries[k])):
            emit(k,"scanner",f"{k}Echo{i+1}",i=i)
    for k in ("QSM","SWIcombined","MinIPcombined","DeltaP","MSHb0","MSHb1000","MSHADC",
              "ASLsubtraction","ASLcbf","ASLdisplay"):
        emit(k,"scanner",k)
    if not _paired_asl(entries,image,meta,emit,stem,extra/"perf_pending"):
        for k in ("ASLM0","control","label"):
            emit(k,"scanner",k)
    def intended(folder,name):
        return "bids::"+(relative/folder/(stem+name+".nii.gz")).as_posix()
    for profile in ("NODDI","DTI64"):
        k=profile+"_diff"
        if not entries[k]:
            continue
        name="acq-"+profile
        reverse=profile+"_reverse"
        roles=[name+"_dwi"]+([name+"_sbref"] if entries[profile+"_ref"] else [])
        linked={}
        if entries[reverse]:
            directions=[meta(t).get("PhaseEncodingDirection") for t in (k,reverse)]
            if set(directions)!={"j","j-"} or not same(k,reverse):
                raise ValueError("Verify reverse PE geometry and polarity")
            group="pepolar"+profile
            linked["B0FieldSource"]=group
            # Direction labels only describe these confirmed transverse acquisitions.
            rev_dir=nb.aff2axcodes(image(reverse).affine)[1]
            if rev_dir not in ("A","P"):
                raise ValueError("Non-AP diffusion PE axis")
            polarity = (directions[1]=="j") == (rev_dir=="A")
            suffix=name+("_dir-PA_epi" if polarity else "_dir-AP_epi")
            emit(reverse,"fmap",suffix,dict(B0FieldIdentifier=group,IntendedFor=[intended("dwi",n) for n in roles]))
        p=emit(k,"dwi",name+"_dwi",linked)
        emit(profile+"_ref","dwi",name+"_sbref",linked)
        for ending in (".bval",".bvec"):
            src=entries[k][0][0].with_suffix(ending)
            data=np.loadtxt(src)
            expected=(image(k).shape[3],)
            if data.shape != (expected if ending==".bval" else (3,*expected)) or not np.isfinite(data).all():
                raise ValueError("Invalid diffusion table")
            shutil.copyfile(src,p.with_suffix(ending))
    fmap=["B0mag1","B0mag2","B0phaseUnscaled"]
    linked=dict(TaskName="rest")
    hz=False
    if entries["bold"] and all(entries[k] for k in fmap) and same(fmap[0],fmap[2]) and same("bold",fmap[0]):
        first,second=[float(meta(k)["EchoTime"]) for k in fmap[:2]]
        hz=second>first and np.isclose(float(image(fmap[2]).dataobj.slope),1/(8192*(second-first)),rtol=1e-6)
        if hz:
            linked["B0FieldSource"]="grebold"
            roles=["task-rest_bold"]+(["task-rest_sbref"] if entries["boldref"] else [])
            emit(fmap[0],"fmap","acq-bold_magnitude",dict(B0FieldIdentifier="grebold"))
            emit(fmap[1],"scanner","B0mag2")
            emit(fmap[2],"fmap","acq-bold_fieldmap",dict(B0FieldIdentifier="grebold",Units="Hz",
                 EchoTime1=first,EchoTime2=second,IntendedFor=[intended("func",n) for n in roles]))
    if not hz:
        for k in fmap:
            emit(k,"scanner",k)
    emit("bold","func","task-rest_bold",linked)
    emit("boldref","func","task-rest_sbref",linked)
    files=[str(p.relative_to(root)) for p in sorted(root.rglob("*.nii.gz"))]
    return dict(volumes=files, ignored_series=skipped, fieldmap_hz=bool(hz),
                converted_series={k:len(v) for k,v in entries.items() if v})


def convert_visit(dicom_root, output, subject, session="01", *, converted=None, workers=1):
    """Publish a new single-visit tree atomically. Keep previously converted files untouched."""
    from .uih import merge_uih_sidecars
    if subject is None or session is None:
        raise ValueError("A single subject and session are required")
    source=Path(dicom_root).resolve(strict=True)
    target=Path(output).resolve()
    subject,session=_label(subject,"sub"),_label(session,"ses")
    if Path(output).is_symlink() or target.exists() or source in target.parents or not source.is_dir():
        raise ValueError("Choose a new output outside the DICOM directory")
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix=".head-") as temp:
        temp=Path(temp)
        if converted is None:
            raw=temp/"series"
            raw.mkdir()
            subprocess.run(["dcm2niix","-g","i","-b","y","-ba","y","-d","9","-z","i",
                            "-w","2","-f","s%s","-o",str(raw),str(source)], check=True)
        else:
            raw=Path(converted).resolve(strict=True)
            if raw in target.parents:
                raise ValueError("Converted and published directories must be separate")
        parsed=temp/"parsed"
        merge_uih_sidecars(source,raw,flat=True,output_dir=parsed,workers=workers)
        assembled=temp/"visit"
        report=organize(parsed/"converted",assembled,subject,session)
        roles=report["converted_series"]
        if roles.get("ASLM0") and (roles.get("ASLsubtraction") or
                                   (roles.get("control") and roles.get("label"))):
            from fnit.head_asl.visit import annotate_visit
            evidence=annotate_visit(source,assembled/"bids",subject,session,
                                    supplemental=assembled/"supplemental",workers=workers)
            report["asl_evidence"]=evidence["asl"]["mode"]
        shutil.copyfile(parsed/"uih_audit.json",assembled/"uih_audit.json")
        _dump(assembled/"conversion.json",report)
        if target.exists():
            raise FileExistsError(target)
        assembled.rename(target)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("dicom-root","output","subject"):
        parser.add_argument("--"+key,required=True)
    parser.add_argument("--session",default="01")
    parser.add_argument("--converted",type=Path)
    parser.add_argument("--workers",type=int,default=1)
    print(json.dumps(convert_visit(**vars(parser.parse_args(argv)))))


if __name__=="__main__":
    main()

