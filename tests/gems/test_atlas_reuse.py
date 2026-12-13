"""Read once per atlas pack and preserve channel order, geometry and counts."""

import gzip
import os
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.gems import pipeline
from fnit.gems.atlas import GEMSAtlas
from fnit.gems.recipes import base, HippoAmygdalaRecipe


def write_pack(directory, row="10 2.5 -0.3 0.45e+1"):
    directory.mkdir()
    mesh = directory / "AtlasMesh.gz"
    with gzip.open(mesh, "wt") as stream:
        stream.write(f"""Number of points: 4
Number of cells: 1
Number of labels: 3
Number of meshes: 3
Reference position
10 0 0 0
20 1 0 0
40 0 1 0
70 0 0 1
K: 0.1
Position 0
70 0 0 1
20 1 0 0
40 0 1 0
10 .5 0 0
Position 1
40 0 1 0
{row}
70 0 0 1
20 1 0 0
Position 2
10 3.5 0 0
40 0 1 0
20 1 0 0
70 0 0 1
Cells:
0 TETRAHEDRON 10 20 40 70
Point parameters:
10 1 0 0 true true true true
20 0 1 0 true true true true
40 0 0 1 true true true true
70 0 0 1 true true true true
""")
    lut = directory / "compressionLookupTable.txt"
    lut.write_text("0 0 Unknown\n7010 2 Central\n203 1 CA1\n")
    return mesh, lut


def test_requested_position_respects_noncontiguous_point_ids(tmp_path):
    mesh, lut = write_pack(tmp_path / "atlas")
    for index, first in enumerate(((.5, 0., 0.), (2.5, -.3, 4.5), (3.5, 0., 0.))):
        atlas = GEMSAtlas.from_freesurfer(mesh, lut, mesh_index=np.int64(index))
        expected = atlas.reference_vertices.copy()
        expected[0] = first
        np.testing.assert_array_equal(atlas.vertices, expected)
        assert atlas.tetrahedra.tolist() == [[0, 1, 2, 3]]
        assert base.atlas_label_pairs(atlas) == ((0, "Unknown"), (203, "CA1"), (7010, "Central"))
    with pytest.raises(IndexError):
        GEMSAtlas.from_freesurfer(mesh, lut, mesh_index=3)
    with pytest.raises(TypeError):
        GEMSAtlas.from_freesurfer(mesh, lut, mesh_index=.5)


@pytest.mark.parametrize("selected", (0, 1, 2))
@pytest.mark.parametrize("row,exc", [
    ("99 2 3 4", KeyError), ("10 2 3", ValueError), ("10 2 3 f", ValueError)
])
def test_unselected_mesh_keeps_format_and_id_checks(tmp_path, selected, row, exc):
    mesh, lut = write_pack(tmp_path / "atlas", row)
    with pytest.raises(exc):
        GEMSAtlas.from_freesurfer(mesh, lut, mesh_index=selected)


@pytest.mark.parametrize("share_mesh,share_lut", [(True, True), (True, False), (False, True)])
def test_bilateral_read_count_and_merge(tmp_path, monkeypatch, share_mesh, share_lut):
    left = tmp_path / "hippo-amygdala-left"
    right = tmp_path / "hippo-amygdala-right"
    mesh, lut = write_pack(left)
    right.mkdir()
    for path, shared in ((mesh, share_mesh), (lut, share_lut)):
        if shared:
            os.link(path, right / path.name)
        else:
            (right / path.name).write_bytes(path.read_bytes())
    if not share_lut:
        (right / lut.name).write_text("0 0 Unknown\n203 1 Special\n7010 2 Central\n")
    reads = []
    read = GEMSAtlas.from_freesurfer

    def tracked(path, table):
        reads.append(path)
        return read(path, table)

    def fit_intensity(recipe, atlas, context, device):
        # The two meshes start from the same reference and own independent positions.
        assert atlas.vertices[0, 0] == 0
        atlas.vertices[0, 0] = 7
        raw = torch.zeros(context.data.shape, dtype=torch.long)
        raw[2, 2, 2] = 203
        raw[3, 2, 2] = 203
        posterior = torch.zeros((3, *raw.shape))
        posterior[1, 2, 2, 2] = .8
        posterior[1, 3, 2, 2] = .9 if recipe.side == "right" else .7
        return SimpleNamespace(labels=raw, posterior=posterior, affine=context.image.affine), None, {}

    monkeypatch.setattr(GEMSAtlas, "from_freesurfer", staticmethod(tracked))
    monkeypatch.setattr(base, "estimate_mask_affine", lambda *a, **k: (np.eye(4), 1.))
    monkeypatch.setattr(HippoAmygdalaRecipe, "alignment_image", lambda self: None)
    monkeypatch.setattr(HippoAmygdalaRecipe, "fit_segmentation_mesh",
                        lambda self, atlas, *a: (atlas, {}))
    monkeypatch.setattr(HippoAmygdalaRecipe, "fit_intensity_mesh", fit_intensity)
    image = nib.Nifti1Image(np.ones((7, 7, 7), np.float32), np.diag([2., 2., 2., 1.]))
    coarse = np.full(image.shape, 17, np.int32)
    coarse[3:] = 53
    result = pipeline.segment_4_subregions(
        image, tmp_path, structures="hippo-amygdala", device="cpu", threads=1,
        coarse_segmentation=coarse, wmparc=coarse)
    assert len(reads) == (1 if share_mesh and share_lut else 2)
    assert list(result.label_table) == [0, 203, 7010, 10203, 17010]
    assert result.label_table[10203] == ("Right-CA1" if share_lut else "Right-Special")
    assert result.labels.dataobj[2, 2, 2] == 203  # equal confidence keeps the first side
    assert result.labels.dataobj[3, 2, 2] == 10203
    for label, volume in result.volumes.items():
        count = np.count_nonzero(np.asarray(result.labels.dataobj) == label)
        assert volume["hard_volume_mm3"] == pytest.approx(count * 8)
