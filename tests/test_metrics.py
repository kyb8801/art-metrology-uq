import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from artuq.metrics import aurc, winkler


# ---------------------------------------------------------------- aurc


def test_aurc_perfect_ranking_beats_reversed():
    """Errors parked at the low-confidence end must score lower."""
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    good = aurc(conf, np.array([1, 1, 0, 0]))
    bad = aurc(conf, np.array([0, 0, 1, 1]))
    assert good == pytest.approx(0.208333, abs=1e-6)
    assert bad == pytest.approx(0.791667, abs=1e-6)
    assert good < bad


def test_aurc_all_correct_is_zero():
    assert aurc([0.9, 0.5, 0.1], [1, 1, 1]) == pytest.approx(0.0)


def test_aurc_all_wrong_is_one():
    assert aurc([0.9, 0.5, 0.1], [0, 0, 0]) == pytest.approx(1.0)


def test_aurc_ignores_confidence_scale():
    """Only the ranking matters, not the absolute confidence values."""
    correct = np.array([1, 1, 0, 0])
    assert aurc([0.9, 0.8, 0.7, 0.6], correct) == pytest.approx(
        aurc([100.0, 3.0, 2.0, 1.0], correct)
    )


def test_aurc_shape_mismatch_raises():
    with pytest.raises(ValueError, match="same shape"):
        aurc([0.9, 0.5], [1])


# ------------------------------------------------------------- winkler


def test_winkler_covered_interval_pays_width_only():
    y = np.array([0.0, 0.0, 0.0])
    assert winkler(y, y - 1.0, y + 1.0) == pytest.approx(2.0)


def test_winkler_miss_adds_two_over_alpha_per_unit():
    """y=2 sits 1.0 above the upper edge -> 2 + (2/0.1)*1.0 = 22."""
    assert winkler([2.0], [-1.0], [1.0], alpha=0.1) == pytest.approx(22.0)


def test_winkler_penalty_is_symmetric():
    below = winkler([-2.0], [-1.0], [1.0])
    above = winkler([2.0], [-1.0], [1.0])
    assert below == pytest.approx(above)


def test_winkler_smaller_alpha_punishes_misses_harder():
    assert winkler([2.0], [-1.0], [1.0], alpha=0.05) > winkler(
        [2.0], [-1.0], [1.0], alpha=0.10
    )


def test_winkler_honest_beats_too_tight_and_too_wide():
    """The score cannot be gamed from either side."""
    y = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    honest = winkler(y, y - 1.645, y + 1.645)      # tracks y, 100 % covered
    too_tight = winkler(y, np.full_like(y, -0.3), np.full_like(y, 0.3))
    too_wide = winkler(y, y - 5.0, y + 5.0)        # covers all, pays width
    assert honest == pytest.approx(3.29)
    assert too_wide == pytest.approx(10.0)
    assert too_tight == pytest.approx(19.8)
    assert honest < too_wide < too_tight


def test_winkler_shape_mismatch_raises():
    with pytest.raises(ValueError, match="same shape"):
        winkler([1.0, 2.0], [0.0], [3.0])
