"""TR correction happens before the first write for each resampling backend."""
import nibabel as nib
import numpy as np
import pytest

from fnit.fmri import end_to_end


@pytest.mark.parametrize("backend", ["fnirt", "synthmorph"])
def test_direct_preproc_writes_tr_once_and_leaves_source_unchanged(tmp_path, monkeypatch, backend):
    frames = np.arange(5 * 6 * 7 * 3, dtype=np.float32).reshape(5, 6, 7, 3)
    source = tmp_path / "bold.nii.gz"
    reference = tmp_path / "ref.nii.gz"
    output = tmp_path / "out.nii.gz"
    raw = nib.Nifti1Image(frames, np.eye(4))
    raw.header.set_zooms((1., 1., 1., 1500.))
    raw.header.set_xyzt_units("mm", "msec")
    nib.save(raw, source)
    nib.save(nib.Nifti1Image(frames[..., 0], np.eye(4)), reference)
    before = [f.read_bytes() for f in (source, reference)]
    saved = []
    save = nib.save
    def capture(image, path, **kwargs):
        saved.append(image.header.get_zooms())
        return save(image, path, **kwargs)
    monkeypatch.setattr(nib, "save", capture)
    end_to_end._resample_final_volume(
        source, reference, np.eye(4), output, backend=backend, device="cpu",
        interpolation="nearest", tr_seconds=0.8)
    assert len(saved) == 1 and saved[0][-1] == np.float32(.8)
    img = nib.load(output)
    assert img.header.get_xyzt_units() == ("mm", "sec")
    assert np.array_equal(np.asarray(img.dataobj), frames)
    assert before == [f.read_bytes() for f in (source, reference)]
    for invalid in (0., -1., float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive TR"):
            end_to_end._resample_final_volume(
                source, reference, np.eye(4), output, backend=backend, device="cpu",
                tr_seconds=invalid)
    assert len(saved) == 1
