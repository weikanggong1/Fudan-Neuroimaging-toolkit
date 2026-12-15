"""The mesh CLI may choose process-local pages, never a system setting."""
import pytest
from fnit.recon_all import _command_pages as pages


@pytest.mark.parametrize("initial", [-1, 0, 1, 3])
def test_no_page_policy_leak_on_failure(monkeypatch, initial):
    changes = []
    def control(op, value, *unused):
        if op == pages._PR_GET_THP_DISABLE:
            return initial
        assert op == pages._PR_SET_THP_DISABLE
        changes.append(value)
        return 0

    monkeypatch.setattr(pages, "_page_control", lambda: control)
    with pytest.raises(ValueError, match="fixture"):
        with pages.reconstruction_command_pages() as state:
            assert state == ("disabled_for_command" if initial == 0 else "inherited")
            raise ValueError("fixture")
    assert changes == ([1, 0] if initial == 0 else [])


def test_nonlinux_or_unavailable_is_noop(monkeypatch):
    monkeypatch.setattr(pages, "_page_control", lambda: None)
    with pages.reconstruction_command_pages() as state:
        assert state == "inherited"


def test_failed_set_preserves_inherited_policy(monkeypatch):
    def deny(op, *args):
        return 0 if op == pages._PR_GET_THP_DISABLE else -1

    monkeypatch.setattr(pages, "_page_control", lambda: deny)
    with pages.reconstruction_command_pages() as state:
        assert state == "inherited"
