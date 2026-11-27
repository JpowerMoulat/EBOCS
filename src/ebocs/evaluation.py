"""Ground truth for experiments: run every configuration, find the true frontier, and measure how
far a search's frontier falls below it."""
from __future__ import annotations

import itertools
from statistics import fmean
from typing import Iterable, Sequence

from .cache import CallCache
from .pipeline import Config, Pipeline, Query
from .records import SearchResult
from .runner import Runner


def exhaustive(pipeline: Pipeline, queries: Sequence[Query], cache: CallCache | None = None
               ) -> tuple[dict[Config, tuple[float, float]], Runner]:
    """List price and accuracy of every configuration on `queries`, run with the cache. Returns the
    table and the runner (its `calls` and `price` are what exhaustive search costs)."""
    runner = Runner(pipeline, cache)
    table = {}
    for cfg in itertools.product(*(pipeline.candidates(a) for a in pipeline.names)):
        acc = fmean(runner.run(q, cfg).correct for q in queries)
        table[cfg] = (pipeline.list_price(cfg), acc)
    return table, runner


def frontier(table: dict[Config, tuple[float, float]]) -> list[Config]:
    """Configurations that no other configuration beats on both price and accuracy."""
    best, out = -1.0, []
    for cfg, (price, acc) in sorted(table.items(), key=lambda kv: (kv[1][0], -kv[1][1])):
        if acc > best:
            out.append(cfg)
            best = acc
    return out


def best_under(points: Iterable[tuple[float, float]], budget: float) -> float:
    """Best accuracy among (price, accuracy) points with price at most `budget` (0 if none)."""
    xs = [a for c, a in points if c <= budget]
    return max(xs) if xs else 0.0


def gap(result: SearchResult, table: dict[Config, tuple[float, float]], budgets: Sequence[float]) -> float:
    """Average over the budgets of how far the best frontier point within the budget falls below
    the best configuration within it. Frontier points are scored with their accuracy in `table`."""
    truth = list(table.values())
    pts = [(pt.list_price, table[pt.config][1]) for pt in result.frontier]
    return fmean(best_under(truth, b) - best_under(pts, b) for b in budgets)
