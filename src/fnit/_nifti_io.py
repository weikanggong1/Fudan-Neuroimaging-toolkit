"""Bounded parallel NIfTI output. NiBabel still serializes the header and voxel data."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import struct
import zlib

import nibabel as nib


def _encode(payload, final):
    codec = zlib.compressobj(1, zlib.DEFLATED, -zlib.MAX_WBITS)
    end = zlib.Z_FINISH if final else zlib.Z_FULL_FLUSH
    return codec.compress(payload) + codec.flush(end)


class _GzipWriter(io.BufferedIOBase):
    """One gzip member with ordered DEFLATE blocks and a single checksum."""

    def __init__(self, raw, pool, block_size=4 << 20):
        self.raw_file = raw
        self.pool = pool
        self.block_size = block_size
        self.pending = deque()
        self.block = bytearray()
        self.size = self.crc = 0
        raw.write(bytes.fromhex("1f8b0800000000000403"))

    def writable(self):
        return True

    def tell(self):
        return self.size

    def seek(self, offset, whence=0):
        if whence == 0 and offset == self.size:
            return self.size
        raise io.UnsupportedOperation("Only sequential NIfTI writes are supported")

    def _submit(self, final):
        self.pending.append(self.pool.submit(_encode, self.block, final))
        self.block = bytearray()
        if len(self.pending) >= 6:
            self.raw_file.write(self.pending.popleft().result())

    def write(self, data):
        view = memoryview(data).cast("B")
        self.crc = zlib.crc32(view, self.crc)
        self.size += len(view)
        while view:
            n = min(self.block_size - len(self.block), len(view))
            self.block.extend(view[:n])
            view = view[n:]
            if len(self.block) == self.block_size:
                self._submit(False)
        return len(data)

    def finish(self):
        self._submit(True)
        while self.pending:
            self.raw_file.write(self.pending.popleft().result())
        self.raw_file.write(struct.pack("<II", self.crc, self.size & 0xFFFFFFFF))


def save_nifti(image, path):
    """Stream a large .nii.gz in parallel without materializing a second image."""
    path = Path(path)
    if (not path.name.endswith(".nii.gz") or image.ndim < 4
            or not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image))):
        nib.save(image, str(path))
        return
    original = image.file_map
    with path.open("wb") as raw, ThreadPoolExecutor(max_workers=4) as pool:
        stream = _GzipWriter(raw, pool)
        mapping = image.make_file_map()
        mapping["image"].fileobj = stream
        try:
            image.to_file_map(mapping)
            stream.finish()
        finally:
            image.file_map = original


def save_many(pairs):
    """Write a small set of independent scalar and vector maps using four workers."""
    def save(pair):
        image, path = pair
        nib.save(image, str(path))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(save, pairs):
            pass
