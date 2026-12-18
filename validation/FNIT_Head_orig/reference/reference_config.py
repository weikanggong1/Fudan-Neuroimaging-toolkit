"""Access an optional, locally licensed phenotype schema. No labels are bundled."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

CONFIGURED = bool(os.getenv('HEAD_IDP_DIR'))
ROLES = (
    'alignment_diffusion',
    'alignment_echo',
    'alignment_linear',
    'alignment_nonlinear',
    'alignment_rest',
    'alignment_secondary',
    'alignment_task',
    'atlas_begin',
    'atlas_end',
    'chi_begin',
    'chi_extra',
    'chi_partner',
    'contrast_begin',
    'contrast_stop',
    'decay_begin',
    'decay_extra',
    'decay_extra_partner',
    'decay_partner',
    'deformation',
    'diffusion_rigid',
    'diffusion_spikes',
    'diffusion_translation',
    'eddy_build',
    'eddy_x',
    'eddy_y',
    'eddy_z',
    'flow_begin',
    'gray_native',
    'gray_scaled',
    'lesion_inner',
    'lesion_outer',
    'lesion_total',
    'motion_rest',
    'motion_task',
    'noise_contrast',
    'noise_signal',
    'outlier_count',
    'reconstruction_begin',
    'reconstruction_end',
    'rest_acquisition',
    'rest_displacement',
    'rest_gain',
    'rest_relative',
    'rest_rigid',
    'rest_source',
    'sequence_flag',
    'size_begin',
    'subcortical_begin',
    'subcortical_end',
    'surface_large_amp',
    'surface_large_corr',
    'surface_large_partial',
    'surface_small_amp',
    'surface_small_corr',
    'surface_small_partial',
    'surface_source',
    'surface_stop',
    'surface_task_begin',
    'task_acquisition',
    'task_gain',
    'task_region_begin',
    'task_region_stop',
    'task_rigid',
    'task_source',
    'temporal_after',
    'temporal_before',
    'temporal_clean',
    'temporal_raw',
    'temporal_task',
    'tissue_native',
    'tissue_scaled',
    'transit_begin',
    'transit_stop',
    'volume_large_amp',
    'volume_large_corr',
    'volume_large_partial',
    'volume_small_amp',
    'volume_small_corr',
    'volume_small_partial',
    'volume_stop',
    'white_native',
    'white_scaled',
)
RESOURCES = ('fields.tsv','fields.json','struct_fields.tsv','dwi_field_map.tsv')


def private_file(name):
    if not CONFIGURED:
        raise RuntimeError('IDP export requires HEAD_IDP_DIR. See CONFIGURATION.md.')
    p = Path(os.environ['HEAD_IDP_DIR']).expanduser()
    if not p.is_absolute():
        raise ValueError('HEAD_IDP_DIR must be absolute')
    p = p.resolve(strict=True)
    code = Path(__file__).resolve().parent
    if p == code or code in p.parents:
        raise ValueError('Separate private resources from the public source tree')
    if name not in (*RESOURCES, 'bindings.json'):
        raise ValueError('Unknown private resource')
    q = p / name
    if q.is_symlink() or not q.is_file():
        raise FileNotFoundError(q)
    return q


@lru_cache(maxsize=1)
def schema():
    doc = json.loads(private_file('bindings.json').read_text(encoding='utf-8'))
    if doc.get('version') != 1 or set(doc.get('roles', {})) != set(ROLES):
        raise ValueError('Incomplete IDP role bindings')
    ids = doc['roles']
    if not all(type(v) is int and v > 0 for v in ids.values()) or len(set(ids.values())) != len(ids):
        raise ValueError('Role bindings must use distinct positive integers')
    actual = {name: hashlib.sha256(private_file(name).read_bytes()).hexdigest() for name in RESOURCES}
    if actual != doc.get('sha256'):
        raise ValueError('Private dictionary files do not match the supplied checksums')
    meta = json.loads(private_file('fields.json').read_text(encoding='utf-8'))
    if actual['fields.tsv'] != meta['fields_sha256']:
        raise ValueError('Inconsistent metadata for the licensed dictionary')
    return doc


def field_number(role):
    return schema()['roles'][role]


def field_text(role):
    return str(field_number(role))


def dictionary_digest():
    if not CONFIGURED:
        return None
    schema()
    return hashlib.sha256(private_file('bindings.json').read_bytes()).hexdigest()


def check_visit(out):
    """Never silently change between IDP and image-only modes during a visit."""
    driver = Path(out) / 'logs' / 'driver.json'
    if driver.exists():
        binding = json.loads(driver.read_text())
        if binding.get('dictionary_sha256') != dictionary_digest():
            raise ValueError('Different phenotype configuration. Use the original configuration or a fresh visit.')
    if not CONFIGURED and (Path(out) / 'idp' / 'coverage.json').exists():
        raise ValueError('Existing table detected. Restore the matching HEAD_IDP_DIR first.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', action='store_true', help='Print a non-runnable JSON schema with example identifiers')
    args = parser.parse_args()
    if args.example:
        print(json.dumps(dict(version=1, roles={name: i for i, name in enumerate(ROLES, 900000001)},
                              sha256={name: 'replace-with-sha256' for name in RESOURCES}), indent=2))
    else:
        print('Private dictionary verified' if dictionary_digest() else 'Image-only mode')
