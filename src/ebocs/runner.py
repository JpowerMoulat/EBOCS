"""Runs queries through a configuration, looking every agent call up in the cache first, and
counts the calls that cost money."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .cache import CallCache, CallRecord, call_key
from .pipeline import Agent, CallResult, Config, Model, Pipeline, Query


@dataclass
class Trace:
    """One query run through one configuration."""
    query: Query
    config: Config
    outputs: dict[str, str]     # agent -> output
    correct: bool
    cost: float                 # price of this query on this configuration, cached calls included
    latency: float              # along the slowest path, from the time stored with each call
    agent_costs: dict[str, float] = field(default_factory=dict)  # agent -> what its call cost, cached calls included


@dataclass(frozen=True)
class Progress:  # A running phase's state, passed to a `progress` callback: `done` of `total` queries, and the new calls, their price and the cache hits so far in the whole run
    label: str
    done: int
    total: int
    calls: int
    price: float
    hits: int


class Runner:
    """`calls` and `price` count only new calls, the ones that cost money during the search.
    With `use_cache=False` every call is new (this is how the original algorithm ran)."""

    def __init__(self, pipeline: Pipeline, cache: CallCache | None = None, *, use_cache: bool = True,
                 max_workers: int = 1):
        self.pipeline = pipeline
        self.cache = cache if cache is not None else CallCache()
        self.use_cache = use_cache
        self.max_workers = max_workers
        self.calls = 0
        self.price = 0.0
        self.hits = 0
        self.invalid = 0           # calls whose output stayed broken after every attempt; they were used once and not stored
        self._lock = threading.Lock()

    def run(self, query: Query, config: Config) -> Trace:
        p = self.pipeline
        outputs: dict[str, str] = {}
        finish: dict[str, float] = {}
        agent_costs: dict[str, float] = {}
        for agent, model_name in zip(p.agents, config):
            rec = self._record(query, agent, model_name, {src: outputs[src] for src in agent.inputs})
            outputs[agent.name] = rec.output
            finish[agent.name] = rec.latency + max((finish[s] for s in agent.inputs), default=0.0)
            agent_costs[agent.name] = rec.cost
        correct = bool(p.score(query, outputs[p.output_agent]))
        return Trace(query, config, outputs, correct, sum(agent_costs.values()), max(finish.values()), agent_costs)

    def _record(self, query: Query, agent: Agent, model_name: str, inputs: dict[str, str]) -> CallRecord:  # One agent call, from the cache if it is there
        key = call_key(self.pipeline.version, query.id, query.input, agent.name, model_name, inputs)
        rec = self.cache.get(key) if self.use_cache else None
        if rec is None:
            rec, ok = self._call(agent, self.pipeline.model(model_name), query, inputs)
            if self.use_cache and ok:
                self.cache.put(key, rec)
        else:
            with self._lock:
                self.hits += 1
        return rec

    def price_agent(self, traces: Sequence[Trace], agent_name: str, model_name: str, on_done: Callable[[int], None] | None = None) -> list[float]:
        """Runs one agent alone on the queries of `traces`, reading the outputs in those traces, and
        returns what each call cost. No other agent is called. The calls are cached, so a test of
        the same upgrade from the same configuration reuses them."""
        agent = self.pipeline.agents[self.pipeline.index(agent_name)]
        lock, finished = threading.Lock(), 0

        def one(t: Trace) -> float:
            nonlocal finished
            cost = self._record(t.query, agent, model_name, {src: t.outputs[src] for src in agent.inputs}).cost
            if on_done:
                with lock:
                    finished += 1
                    on_done(finished)
            return cost
        if self.max_workers <= 1 or len(traces) <= 1:
            return [one(t) for t in traces]
        with ThreadPoolExecutor(self.max_workers) as pool:
            return list(pool.map(one, traces))

    def _call(self, agent: Agent, model: Model, query: Query, inputs: dict[str, str]) -> tuple[CallRecord, bool]:  # Calls the agent until its output is valid or max_attempts is reached; the record adds up the cost and latency of every attempt, as a pipeline that retries pays them
        p = self.pipeline
        cost = latency = 0.0
        for _ in range(p.max_attempts if p.valid else 1):
            t0 = time.perf_counter()
            res = p.call(agent, model, query, inputs)
            elapsed = time.perf_counter() - t0
            if not isinstance(res, CallResult):
                res = CallResult(res)
            out = p.normalize(agent, res.output) if p.normalize else res.output
            price = model.price if res.cost is None else res.cost
            cost += price
            latency += elapsed if res.latency is None else res.latency
            with self._lock:
                self.calls += 1
                self.price += price
            ok = p.valid is None or bool(p.valid(agent, out))
            if ok:
                break
        if not ok:
            with self._lock:
                self.invalid += 1
        return CallRecord(out, cost, latency), ok

    def run_many(self, queries: Sequence[Query], config: Config, on_done: Callable[[int], None] | None = None) -> list[Trace]:
        """Run several queries, in parallel threads when max_workers > 1. Results keep the order
        of `queries`. `on_done` gets how many of them have finished, after each one."""
        lock, finished = threading.Lock(), 0

        def one(q: Query) -> Trace:
            nonlocal finished
            trace = self.run(q, config)
            if on_done:
                with lock:
                    finished += 1
                    on_done(finished)
            return trace
        if self.max_workers <= 1 or len(queries) <= 1:
            return [one(q) for q in queries]
        with ThreadPoolExecutor(self.max_workers) as pool:
            return list(pool.map(one, queries))

    def reporter(self, progress: Callable[[Progress], None] | None, label: str, before: int, total: int) -> Callable[[int], None] | None:  # An `on_done` for run_many that reports to `progress`, after announcing the start so a slow first call still shows
        if progress is None:
            return None

        def on_done(done: int) -> None:
            progress(Progress(label, before + done, total, self.calls, self.price, self.hits))
        on_done(0)
        return on_done
