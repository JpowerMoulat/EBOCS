"""What a search returns: the Pareto frontier of what it measured, the path it took, the log of tests and the final load estimate."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from .pipeline import Config


@dataclass
class StaircasePoint:
    """A configuration measured on all training queries."""
    config: Config
    accuracy: float
    list_price: float      # sum of the models' prices per query
    mean_cost: float       # measured price per query (equals list_price unless calls report their cost)
    mean_latency: float    # per query, along the slowest path
    via: str = "start"     # "start", "accept", "accept (small step)" or "rejected"


@dataclass
class TestRecord:
    """One test of an upgrade: one agent (or a coupled group) moved up one model, in `context`."""
    agents: tuple[str, ...]
    from_models: tuple[str, ...]
    to_models: tuple[str, ...]
    context: Config            # the current configuration the upgrade was tried in
    config: Config             # the upgraded configuration
    n: int                     # queries run before the decision
    fixed: int
    broken: int
    gain: float
    bound: float
    decision: str
    calls: int                 # new agent calls this test paid for
    price: float
    priority: float            # share per unit of extra price (gain per extra price for small steps)
    shares: dict[str, float] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return "+".join(self.agents)

    def describe(self) -> str:
        moves = ", ".join(f"{a} {f} -> {t}" for a, f, t in zip(self.agents, self.from_models, self.to_models))
        return (f"{moves}: {self.n} queries, fixed {self.fixed}, broken {self.broken}, "
                f"gain {100 * self.gain:+.1f} ± {100 * self.bound:.1f} points -> {self.decision} "
                f"({self.calls} new calls)")


def pareto(points: Iterable[StaircasePoint]) -> list[StaircasePoint]:  # The points no other point beats on both measured cost and accuracy, cheapest first
    best, out = -1.0, []
    for pt in sorted(points, key=lambda pt: (pt.mean_cost, -pt.accuracy)):
        if pt.accuracy > best:
            out.append(pt)
            best = pt.accuracy
    return out


@dataclass
class SearchResult:
    staircase: list[StaircasePoint]   # the path the search took; `frontier` is the result to choose from
    tests: list[TestRecord]
    shares: dict[str, float]          # final load estimate
    groups: list[tuple[str, ...]]
    calls: int                        # new agent calls during the search
    price: float
    cache_hits: int
    llm_calls: int
    stop_reason: str
    agent_names: list[str] = field(default_factory=list)
    query_ids: list[str] = field(default_factory=list)        # the queries the search ran on
    invalid_outputs: int = 0          # calls whose output stayed broken after every attempt (used once, not stored)
    model_order: dict[str, list[str]] = field(default_factory=dict)  # agent -> its models in the order tried; empty without a pilot
    expected_costs: dict[str, dict[str, float]] = field(default_factory=dict)  # agent -> model -> measured or estimated cost of one call; empty without a pilot
    measured: list[StaircasePoint] = field(default_factory=list)  # every configuration that ran on all training queries, including dominated ones
    frontier: list[StaircasePoint] = field(default_factory=list)  # the Pareto frontier of `measured`, cheapest first
    settings: dict = field(default_factory=dict)      # the Settings this search ran with, including order_seed
    models: list[tuple[str, float]] = field(default_factory=list)  # every model in the pool and its price, cheapest first
    version: str = ""                                  # the ebocs version that produced this result

    @property
    def final(self) -> StaircasePoint:
        return self.staircase[-1]

    def best_within(self, max_price: float) -> StaircasePoint | None:
        """The most accurate frontier point whose measured cost per query is at most `max_price`."""
        pts = [p for p in self.frontier if p.mean_cost <= max_price]
        return pts[-1] if pts else None

    def summary(self) -> str:
        lines = [f"Pareto frontier ({len(self.frontier)} of {len(self.measured)} configurations measured on all training queries, cheapest first):"]
        for k, p in enumerate(self.frontier):
            cfg = ", ".join(f"{a}={m}" for a, m in zip(self.agent_names, p.config)) if self.agent_names else ", ".join(p.config)
            lines.append(f"  {k}. {cfg}  accuracy {100 * p.accuracy:.1f}%  cost {p.mean_cost:.6g} per query  "
                         f"latency {p.mean_latency:.3g}s  ({p.via})")
        lines.append(f"Tests: {len(self.tests)}  new agent calls: {self.calls}  price: {self.price:g}  "
                     f"cache hits: {self.cache_hits}  LLM calls: {self.llm_calls}")
        if self.invalid_outputs:
            lines.append(f"Broken outputs (not stored, used once): {self.invalid_outputs}")
        lines.append(f"Stopped: {self.stop_reason}")
        lines.append("Load estimate: " + ", ".join(f"{a} {s:.0f}" for a, s in
                                                  sorted(self.shares.items(), key=lambda kv: -kv[1])))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
