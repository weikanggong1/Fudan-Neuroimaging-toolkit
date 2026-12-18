"""Offline unit tests for the constrained UIH decoder. No images required."""

import json
import struct
import unittest

from pydicom.dataset import Dataset

from fnit.head_qsm.uih_tags import parse_uih


def _item(key, value, typ=b"int64", fmt="<q"):
    return (struct.pack("<Q", len(key)) + key + struct.pack("<Q", len(typ)) + typ
            + struct.pack("<QQ", 1, struct.calcsize(fmt)) + struct.pack(fmt, value))


def _unit(name=b"ppb"):
    return struct.pack("<HHIHH", 0x1112, 0x0061, 0, 1, len(name)) + name


def _sample():
    ds = Dataset()
    ds.Manufacturer = "UIH"
    ds.ImageType = ["ORIGINAL", "PRIMARY", "QSM"]
    ds.PixelRepresentation = 1
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.add_new((0x0061, 0x0011), "LO", "Common Private Creator")
    ds.add_new((0x0061, 0x0040), "LO", "Common Private Header")
    ds.add_new((0x0061, 0x1112), "LO", "ppb")
    ds.add_new((0x0065, 0x0010), "LO", "Image Private Header")
    ds.add_new((0x0065, 0x1053), "DS", ["0.00100000005", "0.0", "4"])
    blob = (_item(b"pixel_sign_type", 1) + _item(b"pixel_store_digit", 4)
            + _item(b"pixel_store_scale", 1000, b"float", "<f")
            + _item(b"pixel_store_type", 1) + _unit())
    ds.add_new((0x0065, 0x1073), "OB", blob)
    return ds


class TestUIH(unittest.TestCase):
    def test_two_creator_layouts_and_no_double_scaling(self):
        ds = _sample()
        expected = dict(unit="ppb", scale=0.00100000005, intercept=0.0,
                        store_scale=1000.0, signed=True, digits=4,
                        to_ppb=1.0, physical_polarity="unverified")
        self.assertEqual(json.loads(json.dumps(parse_uih(ds), allow_nan=False)), expected)
        del ds[0x0061_0011]
        self.assertEqual(parse_uih(ds), expected)

    def test_required_tags(self):
        for tag in (0x0065_0010, 0x0061_0040, 0x0061_1112, 0x0065_1053, 0x0065_1073):
            with self.subTest(tag=tag):
                ds = _sample()
                del ds[tag]
                self.assertRaises(ValueError, parse_uih, ds)

    def test_foreign_or_unknown_record(self):
        for tag in (0x0065_0010, 0x0061_0040, 0x0061_0011, 0x0061_1112):
            with self.subTest(tag=tag):
                ds = _sample()
                ds[tag].value = "ppm" if tag == 0x0061_1112 else "Unknown"
                self.assertRaises(ValueError, parse_uih, ds)
        for key, value in (("ImageType", ["ORIGINAL", "PRIMARY", "P"]),
                           ("Manufacturer", "Other"), ("RescaleSlope", "1"),
                           ("Units", "OTHER"), ("RealWorldValueMappingSequence", [Dataset()]),
                           ("BitsStored", 12), ("PixelRepresentation", 0)):
            with self.subTest(key=key):
                ds = _sample()
                setattr(ds, key, value)
                self.assertRaises(ValueError, parse_uih, ds)

    def test_contradictory_or_malformed_rescale_tuple(self):
        for numbers in ([1, 0, 4], [0.001, 1, 4], [0.001, 0, 3], [0.001, 0], [0.001]):
            with self.subTest(numbers=numbers):
                ds = _sample()
                ds[0x0065_1053].value = numbers
                self.assertRaises(ValueError, parse_uih, ds)

    def test_reject_unknown_or_incomplete_binary_data(self):
        ds = _sample()
        blob = ds[0x0065_1073].value
        scale = _item(b"pixel_store_scale", 1000, b"float", "<f")
        for index, invalid in enumerate((
                b"ppb", blob[:-1], blob + _unit(), blob + _unit(b"ppm"),
                blob.replace(b"ppb", b"ppm"), blob.replace(_unit(), b"ppb"),
                blob + scale, blob.replace(b"float", b"int64"),
                blob.replace(scale, b"") + scale[:-1],
                blob.replace(scale, _item(b"pixel_store_scale", 1, b"float", "<f")),
                blob.replace(_item(b"pixel_sign_type", 1), _item(b"pixel_sign_type", 0)),
                blob.replace(_item(b"pixel_store_digit", 4), _item(b"pixel_store_digit", 0)),
                blob.replace(_item(b"pixel_store_type", 1), _item(b"pixel_store_type", 0)))):
            with self.subTest(index=index):
                ds[0x0065_1073].value = invalid
                self.assertRaises(ValueError, parse_uih, ds)


if __name__ == "__main__":
    unittest.main()
