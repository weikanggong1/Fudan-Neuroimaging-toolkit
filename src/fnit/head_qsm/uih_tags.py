"""Read one classic UIH QSM DICOM slice in the verified signed-ppb layout.

The private rescale tuple is preserved as metadata. Only `to_ppb` applies
to the stored pixels when producing ppb. Signed storage does not establish
whether paramagnetic tissue has positive physical susceptibility.
"""

import math
import struct


def _private(ds, tag):
    if tag not in ds:
        raise ValueError(f"Missing UIH QSM field {tag:08X}")
    return ds[tag].value


def _scalar(blob, name, kind, fmt):
    """Read a fixed-size little-endian scalar without loading a serialized object."""
    key = struct.pack("<Q", len(name)) + name
    size = struct.calcsize(fmt)
    prefix = key + struct.pack("<Q", len(kind)) + kind + struct.pack("<QQ", 1, size)
    start = blob.find(prefix)
    if (blob.count(key) != 1 or start < 0 or
            start + len(prefix) + size > len(blob)):
        raise ValueError("Invalid UIH QSM scalar " + name.decode("ascii"))
    return struct.unpack_from(fmt, blob, start + len(prefix))[0]


def parse_uih(ds):
    """Validate a pydicom Dataset and return JSON-safe UIH storage metadata.

    Reject incomplete, unknown or contradictory encodings. The private tuple
    (0065,1053) contains `scale`, `intercept` and `digits`. In this layout
    scale is about 0.001 and its reciprocal matches `store_scale` (1000).
    The unit declared for stored pixels is ppb, so `to_ppb` is exactly 1.
    """
    if str(ds.get("Manufacturer", "")).strip().upper() != "UIH":
        raise ValueError("Expected a UIH scanner")
    types = ds.get("ImageType", [])
    if isinstance(types, str):
        types = types.split("\\")
    if not types or not hasattr(types, "__len__") or len(types) < 3 or str(types[2]).strip().upper() != "QSM":
        raise ValueError("Expected a UIH QSM image")

    # Some UIH exports omit the creator for block 11. The adjacent block
    # alone cannot identify it, so the encoded tag inside 0065 must also agree.
    if (_private(ds, 0x0065_0010) != "Image Private Header" or
            _private(ds, 0x0061_0040) != "Common Private Header" or
            (0x0061_0011 in ds and ds[0x0061_0011].value != "Common Private Creator")):
        raise ValueError("Unrecognized UIH QSM private creators")
    if _private(ds, 0x0061_1112) != "ppb":
        raise ValueError("Unsupported UIH QSM stored unit")
    blob = _private(ds, 0x0065_1073)
    unit_tag = struct.pack("<HHI", 0x1112, 0x0061, 0)
    if (not isinstance(blob, bytes) or blob.count(unit_tag) != 1 or
            unit_tag + struct.pack("<HH", 1, 3) + b"ppb" not in blob):
        raise ValueError("Missing or conflicting UIH QSM embedded unit")

    # No second mapping is expected on this scanner layout. A different
    # standard mapping needs explicit review before interpreting raw pixels.
    for keyword in ("RescaleSlope", "RescaleIntercept", "RescaleType",
                    "ModalityLUTSequence", "RealWorldValueMappingSequence",
                    "MeasurementUnitsCodeSequence", "PixelValueTransformationSequence",
                    "RealWorldValueSlope", "RealWorldValueIntercept", "Units"):
        if keyword in ds:
            raise ValueError("Unexpected additional UIH QSM mapping: " + keyword)
    if tuple(ds.get(k) for k in ("PixelRepresentation", "BitsAllocated",
                                 "BitsStored", "HighBit")) != (1, 16, 16, 15):
        raise ValueError("Expected signed 16-bit UIH QSM pixels")

    raw = _private(ds, 0x0065_1053)
    try:
        if isinstance(raw, (bytes, str)):
            raise ValueError
        scale, intercept, digits = map(float, raw)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Invalid UIH QSM scale tuple") from None
    store_scale = _scalar(blob, b"pixel_store_scale", b"float", "<f")
    signed = _scalar(blob, b"pixel_sign_type", b"int64", "<q")
    store_type = _scalar(blob, b"pixel_store_type", b"int64", "<q")
    store_digits = _scalar(blob, b"pixel_store_digit", b"int64", "<q")
    if (store_scale != 1000.0 or not math.isclose(scale * store_scale, 1, rel_tol=1e-6)
            or intercept != 0.0 or digits != 4 or digits != store_digits
            or signed != 1 or store_type != 1):
        raise ValueError("Conflicting or unsupported UIH QSM storage parameters")
    return dict(unit="ppb", scale=scale, intercept=intercept,
                store_scale=store_scale, signed=True, digits=store_digits,
                to_ppb=1.0, physical_polarity="unverified")
