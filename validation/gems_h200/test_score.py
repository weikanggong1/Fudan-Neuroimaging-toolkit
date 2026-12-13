"""只测试计分边界和输入约束，不产生基准数据。"""
import pytest

from .score import check_clock, summarize_metrics


@pytest.mark.parametrize("n", [float("inf"), float("nan"), 0., -1.])
def test_bad_clock(n):
    with pytest.raises(ValueError):
        check_clock(n)


def test_empty_single_side_and_boundary():
    def item(a, b, i):
        n = a + b
        return dict(first_voxels=a, second_voxels=b, intersection_voxels=i,
                    dice=2*i / n if n else None,
                    hard_volume_relative_difference=2*abs(a-b) / n if n else None,
                    soft_volume_relative_difference=None)

    metrics = summarize_metrics([item(0, 0, 0), item(0, 1, 0), item(20, 20, 19), item(39, 41, 39)])
    assert metrics["passed"] == 2
    assert metrics["failed"] == 1
    assert metrics["both_empty"] == 1
    assert metrics["mean_dice"] == pytest.approx((0.95 + 0.975) / 3)
    assert metrics["weighted_dice"] == pytest.approx(116/121)
    with pytest.raises(ValueError):
        summarize_metrics([item(0, 0, 0)])
