"""The load estimate: a share of importance per agent (the load heatmap) and the coupled groups.

The estimate only decides the order in which upgrades are tried. It never accepts or rejects
anything, so a wrong estimate costs extra test runs but never puts an unmeasured number on the
staircase.

An estimator has two methods. `initial` is called once, after the starting configuration has run
on all queries (its failed traces are in the context). `update` is called after every accepted
upgrade when dynamic estimates are on.

Groups are locked in at `initial`: `update` keeps re-estimating shares, but never adopts the
groups a later reading names, so a pair is only ever named once, at the start."""
from __future__ import annotations

import hashlib
import json
import random
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from statistics import fmean, stdev
from typing import Any, Callable, Protocol, Sequence

from .cache import CallCache
from .pipeline import Config, Pipeline
from .records import StaircasePoint, TestRecord
from .runner import Trace


@dataclass
class LoadEstimate:
    shares: dict[str, float]                               # agent -> share, summing to about 100
    groups: list[tuple[str, ...]] = field(default_factory=list)   # agents that only help together
    reason: str = ""


@dataclass
class EstimateContext:
    """What an estimator may read. All of it is free: the traces are already in the cache."""
    pipeline: Pipeline
    config: Config                      # the current configuration
    traces: Sequence[Trace]             # the current configuration on every training query
    tests: Sequence[TestRecord]         # the log so far
    staircase: Sequence[StaircasePoint]

    @property
    def failed(self) -> list[Trace]:
        return [t for t in self.traces if not t.correct]


class LoadEstimator(Protocol):
    def initial(self, ctx: EstimateContext) -> LoadEstimate: ...
    def update(self, ctx: EstimateContext, current: LoadEstimate) -> LoadEstimate: ...


class FixedEstimate:
    """A hand-made estimate that never changes. Useful as a baseline, or to replay an estimate."""

    def __init__(self, shares: dict[str, float], groups: Sequence[Sequence[str]] = ()):
        self.estimate = LoadEstimate(dict(shares), [tuple(g) for g in groups], "fixed")

    def initial(self, ctx: EstimateContext) -> LoadEstimate:
        return self.estimate

    def update(self, ctx: EstimateContext, current: LoadEstimate) -> LoadEstimate:
        return current


def blend(old: dict[str, float], new: dict[str, float], weight: float) -> dict[str, float]:
    """The new reading counts for `weight`, the previous shares for the rest."""
    return {a: (1 - weight) * old.get(a, 0.0) + weight * new.get(a, 0.0) for a in old.keys() | new.keys()}


def combine_readings(readings: Sequence[LoadEstimate], disagree_at: float = 10.0) -> LoadEstimate:
    """Averages independent readings of the same prompt. A group is kept when more than half of
    the readings named it; `reason` notes which agents' shares spread by `disagree_at` points or
    more, and which groups were not named by every reading."""
    names = set().union(*(r.shares.keys() for r in readings))
    avg = {a: fmean(r.shares.get(a, 0.0) for r in readings) for a in names}
    spread = {a: max(r.shares.get(a, 0.0) for r in readings) - min(r.shares.get(a, 0.0) for r in readings) for a in names}
    disagree = sorted((a for a, s in spread.items() if s >= disagree_at), key=lambda a: -spread[a])
    counts = Counter(g for r in readings for g in r.groups)
    groups = [g for g, c in counts.items() if c > len(readings) / 2]
    split = sorted(g for g in counts if g not in groups)
    reason = f"averaged over {len(readings)} readings"
    if disagree:
        reason += "; shares disagreed by >= " + f"{disagree_at:.0f} points on " + ", ".join(f"{a} ({spread[a]:.0f})" for a in disagree)
    if split:
        reason += "; group(s) named by only some readings: " + ", ".join("+".join(g) for g in split)
    return LoadEstimate(avg, groups, reason)


def disagreement(readings: Sequence[LoadEstimate], names: Sequence[str]) -> dict[str, Any]:  # How much independent readings differ: per agent the lowest and highest share, the spread between them and the standard deviation, the largest spread of any agent, and how many readings named each group; empty with fewer than two readings
    if len(readings) < 2:
        return {"share_stats": {}, "max_spread": None, "group_votes": {}}
    stats = {}
    for a in names:
        xs = [r.shares.get(a, 0.0) for r in readings]
        stats[a] = {"min": min(xs), "max": max(xs), "spread": max(xs) - min(xs), "stdev": stdev(xs)}
    votes = Counter("+".join(g) for r in readings for g in r.groups)
    return {"share_stats": stats, "max_spread": max(s["spread"] for s in stats.values()), "group_votes": dict(votes)}


def _to_json(est: LoadEstimate) -> dict[str, Any]:
    return {"shares": est.shares, "groups": [list(g) for g in est.groups], "reason": est.reason}


def _from_json(data: dict[str, Any]) -> LoadEstimate:
    return LoadEstimate(data["shares"], [tuple(g) for g in data["groups"]], data["reason"])


# --- the LLM estimator --------------------------------------------------------------------------

INSTRUCTIONS = """You are helping to choose which model each agent of a multi-agent pipeline should use.
The search starts with every agent on the cheapest model and upgrades one agent at a time,
in the order of your estimate. Every upgrade is measured on the training queries, so your
estimate only decides the order in which upgrades are tried.

Estimate, for the current configuration, how much each agent limits the final accuracy: the
share of the remaining failures that upgrading that agent to a stronger model would fix.
The shares must add up to 100. Also name any coupled groups: agents whose upgrades only help
when they are made together (for example, a stronger planner only helps if the agent that
follows the plan is also strong enough to use it).

Answer with one JSON object and nothing else:
{"shares": {"<agent>": <number>, ...}, "groups": [["<agent>", "<agent>"], ...], "reason": "<one or two sentences>"}"""


class LLMLoadEstimator:
    """Asks an LLM for the load estimate.

    llm: any function that takes a prompt and returns the reply text, for example
         `adapters.anthropic_llm()`.
    n_traces: failed traces of the current configuration shown per call.
    weight: how much a new reading counts against the previous shares on updates.
    read_start_traces: show the starting configuration's failed traces in the first call. Off,
         the first estimate comes from the description alone (the original design).
    max_chars: each output in a trace is cut to this many characters.
    cache: stores each usable reading, keyed by the pipeline and the current configuration, so a later run with the same pipeline reuses it. Keep the search's cache here to survive restarts.
    reuse: False asks the LLM again and overwrites the stored reading.
    n_initial: independent LLM calls to average for the first reading (see `combine_readings`).
         Each call is shown its own `n_traces` failed traces, as different from the other calls'
         as the number of failures allows.
         The combined reading is what the search uses, and it is cached with the raw readings;
         `initial_readings` keeps the raw ones for inspection (None after a reading reused from
         the cache, or when `n_initial` is 1).
    on_estimate: called with a dict after every estimate (initial, update, or recheck when stuck):
         the configuration, the individual readings, how much they disagree (see `disagreement`),
         the result the search uses and, for updates, the previous estimate. Use it to log them."""

    def __init__(self, llm: Callable[[str], str], *, n_traces: int = 20, weight: float = 0.3,
                 read_start_traces: bool = True, max_chars: int = 1500, seed: int = 0,
                 cache: CallCache | None = None, reuse: bool = True, n_initial: int = 1,
                 on_estimate: Callable[[dict[str, Any]], None] | None = None):
        self.llm = llm
        self.n_traces = n_traces
        self.weight = weight
        self.read_start_traces = read_start_traces
        self.max_chars = max_chars
        self.rng = random.Random(seed)
        self.cache = cache
        self.reuse = reuse
        self.n_initial = n_initial
        self.on_estimate = on_estimate
        self.reused = 0                   # readings taken from the cache instead of the LLM
        self.prompts: list[str] = []      # every prompt sent and reply received, for inspection
        self.replies: list[str] = []
        self.initial_readings: list[LoadEstimate] | None = None

    def initial(self, ctx: EstimateContext) -> LoadEstimate:
        parts = [INSTRUCTIONS, "## The pipeline", ctx.pipeline.describe()]
        if self.read_start_traces:               # one prompt per reading, each with its own failed traces
            prompts = ["\n\n".join(parts + self._current(ctx, sample)) for sample in self._samples(ctx.failed, self.n_initial)]
        else:
            prompts = ["\n\n".join(parts)] * self.n_initial
        reading, readings, reused = self._reading(prompts, ctx, record=True)
        if reading is None:
            names = ctx.pipeline.names
            reading = LoadEstimate({a: 100 / len(names) for a in names}, [], "no usable reply: equal shares")
        self._report("initial", ctx, readings, reused, reading, self.n_initial)
        return reading

    def update(self, ctx: EstimateContext, current: LoadEstimate) -> LoadEstimate:
        parts = [INSTRUCTIONS, "## The pipeline", ctx.pipeline.describe(),
                 "## Your previous estimate", json.dumps({"shares": {a: round(s, 1) for a, s in current.shares.items()},
                                                          "groups": [list(g) for g in current.groups]}),
                 "## Log of tests so far", self._log(ctx)]
        rejected = _rejected_here(ctx)
        if rejected:
            parts += ["## Rejected in this configuration", f"{', '.join(rejected)}. Every upgrade tried so far from this configuration fell short, so consider whether any of these agents could help only when upgraded together."]
        parts += self._current(ctx)
        reading, readings, reused = self._reading(["\n\n".join(parts)], ctx)
        result = current if reading is None else LoadEstimate(blend(current.shares, reading.shares, self.weight), current.groups, reading.reason)  # groups are locked in at `initial`; this reading's groups are not adopted
        self._report("recheck" if rejected else "update", ctx, readings, reused, result, 1, current)
        return result

    def _report(self, kind: str, ctx: EstimateContext, readings: Sequence[LoadEstimate], reused: bool, result: LoadEstimate, asked: int, previous: LoadEstimate | None = None) -> None:  # Hands one estimate to `on_estimate`; `asked` and `usable` count the LLM readings requested now and those that could be parsed, both None when the estimate came from the cache
        if self.on_estimate is None:
            return
        names = ctx.pipeline.names
        info = {"kind": kind, "config": dict(zip(names, ctx.config)), "accuracy": 1 - len(ctx.failed) / max(1, len(ctx.traces)), "rejected": _rejected_here(ctx),
                "reused": reused, "asked": None if reused else asked, "usable": None if reused else len(readings),
                "readings": [_to_json(r) for r in readings], **disagreement(readings, names), "result": _to_json(result)}
        if previous is not None:
            info["previous"] = _to_json(previous)
        self.on_estimate(info)

    # --- prompt parts ---
    def _samples(self, failed: Sequence, n: int) -> list[list]:  # `n_traces` random failed traces for each of `n` readings, spread so the readings share as few as possible: none while there are enough failures for all of them, else every failure is dealt out equally often (within one). With at most `n_traces` failures every reading gets them all
        pool = self.rng.sample(failed, min(len(failed), n * self.n_traces))
        size = min(self.n_traces, len(pool))
        return [[pool[(k * size + i) % len(pool)] for i in range(size)] for k in range(n)]

    def _current(self, ctx: EstimateContext, sample: Sequence | None = None) -> list[str]:  # The current configuration and `sample` of its failed traces, a new random one by default
        p = ctx.pipeline
        acc = 1 - len(ctx.failed) / max(1, len(ctx.traces))
        cfg = ", ".join(f"{a}={m}" for a, m in zip(p.names, ctx.config))
        failed = ctx.failed
        if sample is None:
            sample = self._samples(failed, 1)[0]
        out = ["## Current configuration", f"{cfg}. Accuracy on the training queries: {100 * acc:.1f}%.",
               f"## {len(sample)} of its {len(failed)} failed queries"]
        for k, t in enumerate(sample, 1):
            lines = [f"### Failed query {k}", f"Query: {self._cut(t.query.input)}"]
            if t.query.expected is not None:
                lines.append(f"Expected answer: {self._cut(t.query.expected)}")
            for a in p.names:
                lines.append(f"{a} ({ctx.config[p.index(a)]}): {self._cut(t.outputs[a])}")
            out.append("\n".join(lines))
        return out

    def _log(self, ctx: EstimateContext) -> str:
        if not ctx.tests:
            return "(no tests yet)"
        return "\n".join(f"- in {', '.join(t.context)}: {t.describe()}" for t in ctx.tests)

    def _cut(self, x) -> str:
        s = x if isinstance(x, str) else json.dumps(x, default=str, ensure_ascii=False)
        return s if len(s) <= self.max_chars else s[: self.max_chars] + " [...]"

    @property
    def llm_calls(self) -> int:  # Calls really made to the LLM: retries count, reused readings do not
        return len(self.prompts)

    def _reading(self, prompts: Sequence[str], ctx: EstimateContext, record: bool = False) -> tuple[LoadEstimate | None, list[LoadEstimate], bool]:  # (reading, the individual readings it was made from, whether it came from the cache): a stored reading for this pipeline and configuration, or one new one from the LLM per prompt, averaged together; a reply that cannot be parsed is not stored, and if none parse there is no reading at all. `record` keeps the raw readings on `self.initial_readings` (only `initial()` passes it, so a later `update()` call never overwrites it)
        n = len(prompts)
        key = _estimate_key(ctx.pipeline, ctx.config, _rejected_here(ctx))
        if len(set(prompts)) > 1:                # readings of different traces are not interchangeable with stored readings of one sample
            key += f":spread{n}"
        if self.cache is not None and self.reuse:
            stored = self.cache.get_estimate(key)
            if stored is not None:
                self.reused += 1
                if record:
                    self.initial_readings = None
                data = json.loads(stored)
                return _from_json(data), [_from_json(r) for r in data.get("readings", [])], True  # readings stored before they were kept have none
        readings = [r for r in (self._ask(prompt, ctx.pipeline) for prompt in prompts) if r is not None]
        if record:
            self.initial_readings = readings if n > 1 else None
        if not readings:
            return None, [], False
        reading = readings[0] if len(readings) == 1 else combine_readings(readings)
        if self.cache is not None:
            self.cache.put_estimate(key, json.dumps({**_to_json(reading), "readings": [_to_json(r) for r in readings]}))
        return reading, readings, False

    def _ask(self, prompt: str, pipeline: Pipeline) -> LoadEstimate | None:
        for attempt in range(2):
            text = self.llm(prompt if attempt == 0 else prompt + "\n\nReply with the JSON object only.")
            self.prompts.append(prompt)
            self.replies.append(text)
            est = parse_estimate(text, pipeline.names)
            if est is not None:
                return est
        warnings.warn("the load estimate reply could not be parsed; keeping the previous estimate")
        return None


def _rejected_here(ctx: EstimateContext) -> list[str]:  # The upgrades tested from the current configuration: an accepted one would have moved the search on, so all of these were rejected
    return sorted(t.label for t in ctx.tests if t.context == ctx.config)


def _estimate_key(pipeline: Pipeline, config: Config, rejected: Sequence[str] = ()) -> str:  # Changes when the pipeline's version, agents, wiring, descriptions or model pool change, or with the upgrades rejected so far; the queries are left out on purpose, and a reading with no rejections keeps its old key
    parts = [pipeline.version, pipeline.describe(), list(config)]
    payload = json.dumps(parts + [list(rejected)] if rejected else parts, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def parse_estimate(text: str, names: Sequence[str]) -> LoadEstimate | None:
    """Reads {"shares": ..., "groups": ..., "reason": ...} from a reply. Unknown agents are
    dropped, missing ones get 0, and the shares are scaled to add up to 100."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        raw = {str(a): float(v) for a, v in data.get("shares", {}).items()}
    except (ValueError, TypeError, AttributeError):
        return None
    shares = {a: max(0.0, raw.get(a, 0.0)) for a in names}
    total = sum(shares.values())
    if total <= 0:
        return None
    shares = {a: 100 * s / total for a, s in shares.items()}
    groups = []
    for g in data.get("groups", []) or []:
        g = tuple(a for a in names if a in set(map(str, g)))      # pipeline order, known agents only
        if len(g) >= 2 and g not in groups:
            groups.append(g)
    return LoadEstimate(shares, groups, str(data.get("reason", "")))
