import statslib
import transforms
import validators


def test_median_even():
    assert statslib.median([1, 2, 3, 4]) == 2.5


def test_median_odd():
    assert statslib.median([5, 1, 3]) == 3


def test_no_collateral_damage():
    assert statslib.mean([2, 4]) == 3
    assert statslib.clamp(5, 1, 3) == 3
    assert transforms.double([1, 2]) == [2, 4]
    assert validators.is_positive(-1) is False
