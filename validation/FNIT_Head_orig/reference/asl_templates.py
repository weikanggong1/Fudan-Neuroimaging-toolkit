"""Download the Oxford UKB ASL region atlases at a fixed public commit.

Usage: python asl_templates.py --out /path/to/tools/idp/asl
Only the 8 named GitLab blobs are fetched. Existing valid files are reused.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

PIN = '41a97c95'
PROJECT = 'https://git.fmrib.ox.ac.uk/api/v4/projects/1539/repository/files/'
ROOT = 'bb_asl_pipeline/ukb_rois/'
BLOBS = {
    'HO_L_Cerebral_WM_thr80.nii.gz': '0a9915c9001743274413d790285a0694c234b93f',
    'HO_L_Cerebral_WM_thr80.txt': '276b1b344a49b4fe7d9de1403b8ee0f5da8c85ea',
    'HO_R_Cerebral_WM_thr80.nii.gz': '8995e17a0ab56524691a4b14520bc7343063fd4b',
    'HO_R_Cerebral_WM_thr80.txt': 'feccf33770e93e3b66787c8875c96e2d0b4b2ab4',
    'MNI_seg_max_prob_masked_RandL.nii.gz': '3a1e4a1abba7b61073b9c7712f0afbd692e0ce14',
    'MNI_seg_max_prob_masked_RandL.txt': '131eec9f27bf05874db5a74460ebe895d8bc3d96',
    'VascularTerritories_ero.nii.gz': '96e1baee17cb6391e47c419f2dd7f76e5f0eb7ef',
    'VascularTerritories_ero.txt': 'a52555c03bce024730b944b549a9ec5e1b54747c',
}


def verify(name, data):
    """Check the canonical Git object ID including length, not a URL checksum."""
    header = ('blob %d\0' % len(data)).encode('ascii')
    if hashlib.sha1(header + data).hexdigest() != BLOBS[name]:
        raise ValueError('Oxford UKB ASL blob hash mismatch: ' + name)
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def download(directory, name):
    path = directory / name
    url = PROJECT + quote(ROOT + name, safe='') + '/raw?ref=' + PIN
    if path.exists():
        data = path.read_bytes()
        sha = verify(name, data)
    else:
        for attempt in range(3):
            try:
                req = Request(url, headers={'User-Agent': 'HEAD-ASL/1.0'})
                with urlopen(req, timeout=60) as r:
                    data = r.read(16 * 1024 ** 2)
                sha = verify(name, data)
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        save(path, data)
    return dict(name=name, url=url, git_blob=BLOBS[name], sha256=sha, bytes=len(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    directory = parser.parse_args().out
    directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        files = list(pool.map(lambda name: download(directory, name), BLOBS))
    manifest = json.dumps(dict(commit=PIN, files=files), indent=2) + '\n'
    save(directory / 'manifest.json', manifest.encode())
    print('Verified %d Oxford UKB ASL files at %s in %s' % (len(files), PIN, directory))


if __name__ == '__main__':
    main()
