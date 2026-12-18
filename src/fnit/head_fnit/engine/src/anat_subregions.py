"""FNIT GEMS subregion fitting with the existing native mesh anatomy."""
import measurement_schema as ms
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import torch

from anat import clean, dev, dump
from anat_extended import norm_label, save_stage

REGIONS = ('brainstem','thalamus','hippo-amygdala-left','hippo-amygdala-right')
FAMILIES = {'brainstem':'Brainstem','thalamus':'ThalamNuclei',
            'hippocampus':'HippSubfield','amygdala':'AmygNuclei'}
SIDES = {'left':'lh','right':'rh','':'global'}
PACKS = ('BrainstemSS','HippoSF','ThalamicNuclei')
ATLAS_FILES = ('AtlasDump.mgz','AtlasMesh.gz','compressionLookupTable.txt')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda:fp.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def verified_input(root, assets):
    from fnit.recon_all.assets import ASSET_FILES
    from fnit.weights import verify_file
    resources = assets/'subregions'
    checksums = {}
    for pack in PACKS:
        for name in ATLAS_FILES:
            key = 'average/'+pack+'/atlas/'+name
            size,sha = ASSET_FILES[key][:2]
            if not verify_file(resources/key,size,sha):
                raise ValueError('Missing or incorrect FNIT GEMS atlas: '+key)
            checksums[key] = sha
    for filename in ('norm.mgz','aseg.mgz','aparc+aseg.mgz','wmparc.mgz'):
        checksums[filename] = digest(root/filename)
    return checksums


def read_volumes(path, source):
    records = {}
    with path.open() as fp:
        for row in csv.DictReader(fp,delimiter='\t'):
            parent = row['parent']
            atlas = FAMILIES[parent]
            side = row['hemisphere']
            hemi = SIDES[side]
            label = row['name']
            if side:
                expected = side.title()+'-'
                if not label.startswith(expected):
                    raise ValueError('Mismatched hemisphere for '+label)
                label = label[len(expected):]
            if source.startswith('hippo-amygdala-') and not source.endswith('-'+side):
                raise ValueError('Mismatched source for '+row['name'])
            field = '_'.join((atlas, hemi, 'volume', norm_label(label)))
            value = float(row['soft_volume_mm3'])
            if field in records or not math.isfinite(value) or value<0:
                raise ValueError('Invalid or duplicate regional measurement '+field)
            records[field] = dict(source=source,label_id=int(row['label_id']),
                                  name=row['name'],soft_volume_mm3=value)
    return records


def map_fields(dictionary, results):
    values, provenance, missing = {}, {}, {}
    with dictionary.open() as fp:
        for row in csv.DictReader(fp,delimiter='\t'):
            key, field = row['field_id'], row['fmrib_name']
            if field.split('_',1)[0] not in FAMILIES.values():
                continue
            if field not in results:
                missing[key] = ('No reported aggregate for ' if '_Whole-' in field else
                                'No matching native subregion measurement for ')+field
                continue
            source = results[field]
            values[key] = source['soft_volume_mm3']
            provenance[key] = source
    return values, provenance, missing


def run(out, assets, regions=REGIONS):
    from fnit.gems import FNIT_fs_segment_subregions, prepare_subregion_atlases
    start = time.monotonic()
    root = out/'recon'/'mri'
    destination = out/'subregions'
    destination.mkdir(exist_ok=True)
    if not json.loads((out/'recon'/'mesh_report.json').read_text())['all_paths_present']:
        raise ValueError('Incomplete FNIT reconstruction')
    hashes = verified_input(root,assets)
    atlas = destination/'prepared'
    print('Preparing verified FNIT GEMS atlas packs',flush=True)
    prepare_subregion_atlases(atlas,asset_dir=assets/'subregions',device=dev)
    torch.cuda.synchronize()
    report = dict(implementation='FNIT_fs_segment_subregions',device=dev,hashes=hashes,
                  seconds_prepare=time.monotonic()-start,regions={},failures={},
                  volume_definition='native fine-grid posterior sum times voxel mm3',
                  aggregate_rule='No Whole-* value inferred from incomplete definitions')
    def emit():
        values, provenance, missing = map_fields(ms.path('struct_fields.tsv'),results)
        report.update(fields=provenance,missing=missing,seconds_total=time.monotonic()-start)
        save_stage(out,'subregions',values,report)
    results = {}
    for region in REGIONS:
        dst = destination/region
        receipt = dst/'completed.json'
        path = dst/'volumes.tsv'
        if receipt.is_file():
            prior = json.loads(receipt.read_text())
            if prior['hashes']!=hashes or digest(path)!=prior['volumes_sha256']:
                raise ValueError('Stale subregion outputs for '+region)
            report['regions'][region] = prior['metrics']
            results.update(read_volumes(path,region))
            print('Verified previously completed',region,flush=True)
    emit()
    for region in dict.fromkeys(regions):
        if region in report['regions']:
            continue
        start_stage = time.monotonic()
        print('Starting FNIT GEMS',region,flush=True)
        dst = destination/region
        try:
            clean()
            fit = FNIT_fs_segment_subregions(
                t1=root/'norm.mgz',atlas_root=atlas,structures=region,
                coarse_segmentation=root/'aseg.mgz',
                cortical_parcellation=root/'aparc+aseg.mgz',wmparc=root/'wmparc.mgz',
                device=dev,threads=2,parallel_regions=False,output_dir=dst,
                save_highres=True,save_posteriors=False)
            torch.cuda.synchronize()
            metrics = dict(seconds=time.monotonic()-start_stage,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           timings=fit.timings)
            del fit
            path = dst/'volumes.tsv'
            records = read_volumes(path, region)
            if not records or any(key in results for key in records):
                raise ValueError('Empty or duplicate GEMS family '+region)
            dump(dst/'completed.json',dict(hashes=hashes,volumes_sha256=digest(path),metrics=metrics))
            results.update(records)
            report['regions'][region] = metrics
            print('Completed',region,metrics,flush=True)
        except Exception as exc:
            traceback.print_exc()
            report['failures'][region] = type(exc).__name__+': '+str(exc)
        emit()
    if report['failures']:
        raise RuntimeError('FNIT GEMS incomplete. See subregions_qc.json')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--stage',choices=('all',)+REGIONS,default='all')
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA device required')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(min(.95,18e9/torch.cuda.get_device_properties(0).total_memory),0)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.set_num_threads(2)
    run(args.out.resolve(),args.assets.resolve(),REGIONS if args.stage=='all' else (args.stage,))

