"""The paired test that decides an upgrade.

The upgraded configuration and the current one run on the same queries. Only the queries where
they disagree carry information: `fixed` (the upgrade is right, the current configuration was
wrong) and `broken` (the reverse). This is the comparison McNemar's test uses.

    gain  = (fixed - broken) / n
    bound = z * sqrt(fixed + broken + 2) / n

The true gain is likely between gain - bound and gain + bound. The +2 counts one imaginary fixed
and one imaginary broken query, so a test that has changed nothing yet is not treated as certain."""
from __future__ import annotations

import math

ACCEPT = "accept"
REJECT = "reject"                      # original rule, no bounds
REJECT_CLEAR = "reject (clear)"        # even the high end of the gain is below the minimum
REJECT_BORDERLINE = "reject (borderline)"
SMALL_STEP = "accept (small step)"


def gain_and_bound(fixed: int, broken: int, n: int, z: float = 2.0) -> tuple[float, float]:
    return (fixed - broken) / n, z * math.sqrt(fixed + broken + 2) / n


def checkpoints(n_total: int, fractions: tuple[float, ...] = (0.25, 0.5, 1.0)) -> tuple[int, ...]:
    """Query counts at which a running test is checked; the last one is always all queries."""
    points = {max(1, int(n_total * f)) for f in fractions if 0 < f < 1}
    return tuple(sorted(points | {n_total}))


def decide(fixed: int, broken: int, n: int, n_total: int, min_gain: float, z: float = 2.0,
           use_bounds: bool = True) -> str | None:
    """Decision at a checkpoint, or None to keep running.

    Before the last query a test only ever stops to reject: an accepted upgrade has to run on all
    queries anyway to become a staircase point, so accepting early would save nothing."""
    gain, bound = gain_and_bound(fixed, broken, n, z)
    if not use_bounds:
        if n < n_total:
            return None
        return ACCEPT if gain >= min_gain else REJECT
    if gain + bound < min_gain:
        return REJECT_CLEAR
    if n < n_total:
        return None
    return ACCEPT if gain >= min_gain else REJECT_BORDERLINE


def is_small_step(fixed: int, broken: int, n: int, n_total: int, z: float = 2.0) -> bool:
    """A rejected test that ran every query and whose gain is surely above zero, only smaller than
    the minimum. It is kept and taken once no upgrade is left."""
    gain, bound = gain_and_bound(fixed, broken, n, z)
    return n == n_total and gain - bound > 0
