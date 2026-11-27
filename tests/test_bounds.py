import math

from ebocs.bounds import (ACCEPT, REJECT, REJECT_BORDERLINE, REJECT_CLEAR, checkpoints, decide,
                                 gain_and_bound, is_small_step)


def test_examples_from_the_doc():
    # B to Medium after all 100 queries: 0 fixed, 0 broken -> bound 2.8 points, clearly below 3
    gain, bound = gain_and_bound(0, 0, 100)
    assert gain == 0 and math.isclose(bound, 2 * math.sqrt(2) / 100)
    assert decide(0, 0, 100, 100, 0.03) == REJECT_CLEAR
    # the same counts after the first 100 of 400 queries stop the test there
    assert decide(0, 0, 100, 400, 0.03) == REJECT_CLEAR
    # D to Large after 400 queries: 10 fixed, 0 broken -> 2.5 ± 1.7 points: borderline, but a small step
    gain, bound = gain_and_bound(10, 0, 400)
    assert math.isclose(gain, 0.025) and math.isclose(bound, 2 * math.sqrt(12) / 400)
    assert decide(10, 0, 400, 400, 0.03) == REJECT_BORDERLINE
    assert is_small_step(10, 0, 400, 400)


def test_never_accepts_before_the_last_query():
    assert decide(50, 0, 100, 400, 0.03) is None
    assert decide(50, 0, 400, 400, 0.03) == ACCEPT


def test_without_bounds_decides_only_at_the_end():
    assert decide(0, 0, 100, 400, 0.03, use_bounds=False) is None
    assert decide(2, 0, 100, 100, 0.03, use_bounds=False) == REJECT
    assert decide(3, 0, 100, 100, 0.03, use_bounds=False) == ACCEPT


def test_checkpoints():
    assert checkpoints(100) == (25, 50, 100)
    assert checkpoints(400) == (100, 200, 400)
    assert checkpoints(10, (0.5,)) == (5, 10)
