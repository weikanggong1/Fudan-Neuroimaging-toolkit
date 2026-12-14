from io import BytesIO
import struct

import pytest

from fnit.recon_all.gcsa_initial import _read_prior_nodes


def test_prior_records_and_position():
    # One label, four neighbourhoods of distinct sizes.
    header = struct.pack(">iiif", 1, 3, 23, .5)
    blocks = b"".join(struct.pack(">ii", 5, k) + struct.pack(">if", 7, .3)*k for k in (2, 0, 3, 1))
    body = struct.pack(">ii", 0, 0) + header + blocks
    stream = BytesIO(b"prefix" + body + b"colors")
    stream.seek(6)
    assert _read_prior_nodes(stream, 2) == [(), ((23, .5),)]
    assert stream.read() == b"colors"
    for i in range(len(body)):
        with pytest.raises(ValueError, match="Truncated"):
            _read_prior_nodes(BytesIO(body[:i]), 2)
    with pytest.raises(ValueError, match="Negative"):
        _read_prior_nodes(BytesIO(header + struct.pack(">ii", 1, -1)), 1)
