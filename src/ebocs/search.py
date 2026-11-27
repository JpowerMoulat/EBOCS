"""The Ebocs search.

1. Start cheap: run the starting configuration (default: every agent on its cheapest model) on
   all queries. It is the first staircase point, and its traces fill the cache.
2. Estimate the load (shares per agent, coupled groups). With `pilot_queries`, try each other model
   on the agent with the highest share, to learn how far it runs above its list price. Costs then
   come from measurements and this multiple instead of list prices, and set each agent's model order.
3. Propose the upgrade with the highest share per unit of extra price, among agents that can
   still move up and are not parked. A coupled group whose members were all rejected on their
   own is proposed as one joint upgrade.
4. Test it on the queries in a fixed order. After a quarter and half of them, reject if even the
   high end of the gain is below the minimum gain. After all of them, accept if the gain reaches
   the minimum gain, else reject; a rejected gain whose low end is above zero is kept as a small
   step.
5. On accept: the upgraded configuration becomes the current one and the next staircase point,
   the load is re-estimated, and every parked agent gets another chance. On reject: park it.
6. When no upgrade is left and at least two agents were rejected alone, re-estimate the shares
   once with those rejections in view (coupled groups are locked in at step 2 and not re-estimated),
   and go to 3. Otherwise take the small step with the best gain per unit of extra price (it ran on
   all queries already, so it costs nothing) and go to 5.
7. With a search budget, a stuck search keeps going, because stopping early would say nothing about
   optimality: it tries larger jumps up a single agent's own model order from the current
   configuration, skipping one model at a time (2 steps up, then 3, and so on), never sideways or
   down, since the climb already started at the cheapest model. Within a jump size, the agent with
   the highest share per unit of extra price goes first. They are tested and accepted as in step 4,
   and an accept returns to step 3. The search stops when the budget is spent, or when every such
   jump has been tried from the current configuration, because nothing is left to spend it on.
   Without a budget it stops at step 6 when no small step is left. A target accuracy, if set, also
   stops it."""
from __future__ import annotations

import itertools
import random
from dataclasses import asdict, dataclass, replace
from statistics import fmean
from typing import Callable, Iterator, Mapping, Sequence

from ._version import VERSION
from .bounds import ACCEPT, REJECT_CLEAR, SMALL_STEP, checkpoints, decide, gain_and_bound, is_small_step
from .cache import CallCache
from .costs import CostBook
from .estimate import EstimateContext, LoadEstimate, LoadEstimator
from .pipeline import Config, Pipeline, Query
from .records import SearchResult, StaircasePoint, TestRecord, pareto
from .runner import Progress, Runner, Trace


@dataclass
class Settings:
    min_gain: float = 0.03                 # 3 points of accuracy
    z: float = 2.0                         # width of the bound
    checkpoints: tuple[float, ...] = (0.25, 0.5, 1.0)
    use_cache: bool = True
    use_bounds: bool = True                # early rejection and small steps
    dynamic: bool = True                   # re-estimate the load after every accepted upgrade
    small_steps: bool = True
    coupled_groups: bool = True
    recheck_groups: bool = True            # re-estimate once when every upgrade of a configuration was rejected; needs dynamic and coupled_groups
    pilot_queries: int = 0                 # calls per model to learn real costs before climbing; 0 uses list prices throughout
    start: Mapping[str, str] | None = None  # starting models per agent; others start cheapest
    max_config_price: float | None = None  # never propose a configuration whose list price is above this
    target_accuracy: float | None = None   # stop once a staircase point reaches this
    max_search_price: float | None = None  # keep searching, with wider moves when stuck, until this is spent (agent calls, plus search's `other_spend` if given); no new test starts after that
    order_seed: int = 0                    # shuffles the fixed query order used by every test
    max_workers: int = 1                   # parallel agent calls within a test

    @classmethod
    def original(cls, **kw) -> "Settings":
        """The design before the rework: no cache, no bounds, one load estimate."""
        return cls(**{**dict(use_cache=False, use_bounds=False, dynamic=False), **kw})


def search(pipeline: Pipeline, queries: Sequence[Query], estimator: LoadEstimator,
           settings: Settings | None = None, *, cache: CallCache | None = None,
           log: Callable[[str], None] | None = None, progress: Callable[[Progress], None] | None = None,
           other_spend: Callable[[], float] | None = None) -> SearchResult:
    """Runs Ebocs and returns the staircase, the log of tests and the final estimate.
    Pass `cache=CallCache("calls.sqlite")` to keep paid calls between runs, `log=print` to
    follow the search, and `progress` to be told after every query of the running phase.
    `other_spend` returns what has been spent outside the agent calls, such as on the load
    estimator's LLM; it counts toward `max_search_price` with them. `SearchResult.price` stays
    the agent calls alone."""
    s = settings or Settings()
    say = log or (lambda msg: None)
    p = pipeline
    names = p.names
    queries = list(queries)
    if len({q.id for q in queries}) != len(queries):
        raise ValueError("query ids must be unique")
    N = len(queries)
    runner = Runner(p, cache, use_cache=s.use_cache, max_workers=s.max_workers)
    order = list(queries)
    random.Random(s.order_seed).shuffle(order)          # the same query order for every test
    cps = checkpoints(N, s.checkpoints)
    price = lambda m: p.model(m).price
    spent = lambda: runner.price + (other_spend() if other_spend else 0.0)   # what counts toward max_search_price

    def point(cfg: Config, trs: list[Trace], via: str) -> StaircasePoint:
        return StaircasePoint(cfg, fmean(t.correct for t in trs), p.list_price(cfg),
                              fmean(t.cost for t in trs), fmean(t.latency for t in trs), via)

    # step 1: start cheap
    cur = p.make_config(s.start or {})
    traces = runner.run_many(queries, cur, runner.reporter(progress, "start", 0, N))
    res = {t.query.id: t.correct for t in traces}
    staircase = [point(cur, traces, "start")]
    tests: list[TestRecord] = []
    measured = {cur: staircase[0]}                      # configurations that ran on all queries
    say(f"start: {p.format_config(cur)}, accuracy {100 * staircase[0].accuracy:.1f}%")

    # step 2: the first load estimate
    ctx = lambda: EstimateContext(p, cur, traces, tests, staircase)
    say("estimating the load ...")
    est: LoadEstimate = estimator.initial(ctx())
    llm_calls = 1
    say(f"load estimate: {_fmt_shares(est)}")

    # the pilot: one agent per model, reading the starting configuration's outputs
    book = CostBook(p, p.as_dict(cur), cache) if s.pilot_queries > 0 else None
    ranks = {a: p.candidates(a) for a in names}
    if book:
        book.add_traces(traces)
        by_id = {t.query.id: t for t in traces}
        pilot_traces = [by_id[q.id] for q in order[:s.pilot_queries]]
        for m in sorted(p.models, key=price):
            refs = [a for a in names if m in ranks[a][ranks[a].index(book.start[a]) + 1:]]
            if not refs or book.has_multiple(m):
                continue
            if s.max_search_price is not None and spent() >= s.max_search_price:
                break
            ref = max(refs, key=lambda a: est.shares.get(a, 0.0))
            label = f"pilot: {ref} on {m}"
            for cost in runner.price_agent(pilot_traces, ref, m, runner.reporter(progress, label, 0, len(pilot_traces))):
                book.add(ref, m, cost)
            say(f"{label}: {book.measured(ref, m):.6g} per call, {book.multiple(m):.1f}x what its list price predicts")
        book.save()
        ranks = {a: book.rank(a) for a in names}
        for a in names:
            if ranks[a] != p.candidates(a):
                say(f"model order for {a}: {', '.join(ranks[a])}")

    def next_of(cfg: Config, agent: str) -> str | None:
        models = ranks[agent]
        k = models.index(cfg[p.index(agent)])
        return models[k + 1] if k + 1 < len(models) else None

    def upgrade(cfg: Config, agents: Sequence[str]) -> Config:
        return p.make_config({a: next_of(cfg, a) for a in agents}, base=cfg)

    def extra_of(cfg: Config, agents: Sequence[str], new: Config | None = None) -> float:
        new = new or upgrade(cfg, agents)
        if book:
            extra = sum(book.expected(a, new[p.index(a)]) - book.expected(a, cfg[p.index(a)]) for a in agents)
        else:
            extra = p.list_price(new) - p.list_price(cfg)
        return extra if extra > 0 else 1e-9

    def wider_moves(cfg: Config) -> Iterator[tuple[float, tuple[str, ...], Config]]:  # Larger jumps up a single agent's own model order from the current configuration: every agent's model 2 steps up first, then 3 steps, and so on; no sideways or downward moves, since the climb already started at the cheapest model. Priority is the same share-per-extra-cost used for ordinary upgrades
        for jump in itertools.count(2):
            moves = []
            for a in names:
                k = ranks[a].index(cfg[p.index(a)])
                if k + jump < len(ranks[a]):
                    model = ranks[a][k + jump]
                    new = p.make_config({a: model}, base=cfg)
                    moves.append((est.shares.get(a, 0.0) / extra_of(cfg, (a,), new), (a,), new))
            if not moves:
                return
            moves.sort(key=lambda move: move[0], reverse=True)
            yield from moves

    parked: dict[str, dict] = {}      # label ("C" or "B+C") -> kind, value, test, traces
    rechecked = False                 # the groups were already re-read for the current configuration
    tried = {cur}                     # configurations tested from the current one
    wider: Iterator[tuple[float, tuple[str, ...], Config]] | None = None   # the wider moves left from the current one, once the search is stuck there

    def accept(new: Config, new_traces: list[Trace], via: str) -> None:
        nonlocal cur, traces, res, est, llm_calls, parked, rechecked, tried, wider
        cur, traces = new, new_traces
        res = {t.query.id: t.correct for t in traces}
        staircase.append(point(cur, traces, via))
        measured[cur] = staircase[-1]
        say(f"  staircase point {len(staircase) - 1}: {p.format_config(cur)}, "
            f"accuracy {100 * staircase[-1].accuracy:.1f}%, price {staircase[-1].list_price:g}")
        if s.dynamic:                                   # step 5: update the load estimate ...
            say("  updating the load estimate ...")
            est = estimator.update(ctx(), est)
            llm_calls += 1
            say(f"  load estimate: {_fmt_shares(est)}")
        parked = {}                                     # ... and give every parked agent another chance
        rechecked = False
        tried = {cur}
        wider = None

    stop = "no upgrade or small step left"
    while True:
        if s.target_accuracy is not None and staircase[-1].accuracy >= s.target_accuracy:
            stop = "target accuracy reached"
            break
        if s.max_search_price is not None and spent() >= s.max_search_price:
            stop = "search budget spent"
            break

        # step 3: propose the upgrade with the highest share per unit of extra price
        cands = []                                      # (priority, tie-break, agents)
        for i, a in enumerate(names):
            if a not in parked and next_of(cur, a) is not None:
                cands.append((est.shares.get(a, 0.0) / extra_of(cur, (a,)), i, (a,)))
        if s.coupled_groups:
            for g in est.groups:
                movable = tuple(a for a in g if next_of(cur, a) is not None)
                label = "+".join(movable)
                if len(movable) >= 2 and label not in parked and all(a in parked for a in movable):
                    share = sum(est.shares.get(a, 0.0) for a in movable)
                    cands.append((share / extra_of(cur, movable), -1, movable))
        if s.max_config_price is not None:
            config_price = book.config_price if book else p.list_price
            cands = [c for c in cands if config_price(upgrade(cur, c[2])) <= s.max_config_price]

        if not cands:
            # step 6: read the groups again with the rejections in view; a newly named group is proposed in step 3
            if s.dynamic and s.coupled_groups and s.recheck_groups and not rechecked and sum(a in parked for a in names) >= 2:
                rechecked = True
                say("  no upgrade left: updating the load estimate with the rejections ...")
                est = estimator.update(ctx(), est)
                llm_calls += 1
                say(f"  load estimate: {_fmt_shares(est)}")
                continue
            # then take the small step with the best gain per unit of extra price
            smalls = [(v["value"], label) for label, v in parked.items()
                      if v["value"] is not None and v["test"].context == cur]
            if s.small_steps and s.use_bounds and smalls:
                value, label = max(smalls)
                t, t_traces = parked[label]["test"], parked[label]["traces"]
                tests.append(replace(t, decision=SMALL_STEP, calls=0, price=0.0, priority=value,
                                     shares=dict(est.shares)))
                say(f"small step: {tests[-1].describe()}")
                accept(t.config, t_traces, SMALL_STEP)
                continue
            # step 7: only a spent budget ends the search, so try wider moves
            if s.max_search_price is None:
                break
            if wider is None:
                say("  no upgrade left: trying wider moves ...")
                wider = wider_moves(cur)
            config_price = (book.config_price if book else p.list_price) if s.max_config_price is not None else None
            move = next((m for m in wider if m[2] not in tried and (config_price is None or config_price(m[2]) <= s.max_config_price)), None)
            if move is None:
                stop = "every configuration tried from the best one"
                break
            prio, agents, new = move
        else:
            prio, _, agents = max(cands)
            new = upgrade(cur, agents)
        extra = extra_of(cur, agents, new)
        tried.add(new)

        # step 4: run it on the same queries, compare query by query, stop early if it clearly falls short
        calls0, price0 = runner.calls, runner.price
        fixed = broken = n = 0
        new_traces: list[Trace] = []
        decision = None
        label = f"test {len(tests) + 1}: " + ", ".join(f"{a} {cur[p.index(a)]} -> {new[p.index(a)]}" for a in agents)
        for cp in cps:
            for t in runner.run_many(order[n:cp], new, runner.reporter(progress, label, n, N)):
                new_traces.append(t)
                old = res[t.query.id]
                fixed += t.correct and not old
                broken += old and not t.correct
            n = cp
            decision = decide(fixed, broken, n, N, s.min_gain, s.z, s.use_bounds)
            if decision:
                break
        if decision == ACCEPT and n < N:                # finish the new staircase point on all queries
            new_traces += runner.run_many(order[n:], new, runner.reporter(progress, label, n, N))
        gain, bound = gain_and_bound(fixed, broken, n, s.z)
        idx = [p.index(a) for a in agents]
        tests.append(TestRecord(agents, tuple(cur[i] for i in idx), tuple(new[i] for i in idx), cur, new,
                                n, fixed, broken, gain, bound, decision, runner.calls - calls0,
                                runner.price - price0, prio, dict(est.shares)))
        say(tests[-1].describe())
        if book:
            book.add_traces(new_traces)
            book.save()

        if decision == ACCEPT:
            accept(new, new_traces, ACCEPT)
        else:
            if n == N:                                  # a rejected upgrade can still be the best trade-off at some budget
                measured.setdefault(new, point(new, new_traces, "rejected"))
            small = is_small_step(fixed, broken, n, N, s.z)
            parked["+".join(agents)] = dict(kind="clear" if decision == REJECT_CLEAR else "borderline",
                                            value=gain / extra if small else None, test=tests[-1],
                                            traces=new_traces if small else None)

    say(f"stopped: {stop}")
    llm_calls = getattr(estimator, "llm_calls", llm_calls)      # an estimator that counts its real LLM calls knows better than one per estimate
    order_used = {a: list(ranks[a]) for a in names} if book else {}
    costs_used = {a: {m: book.expected(a, m) for m in p.candidates(a)} for a in names} if book else {}
    models_used = sorted(((m.name, m.price) for m in p.models.values()), key=lambda nm: nm[1])
    return SearchResult(staircase, tests, dict(est.shares), list(est.groups), runner.calls, runner.price,
                        runner.hits, llm_calls, stop, list(names), [q.id for q in queries], runner.invalid, order_used, costs_used,
                        list(measured.values()), pareto(measured.values()), asdict(s), models_used, VERSION)


def _fmt_shares(est: LoadEstimate) -> str:  # Shares and groups only: the estimator's reason can run to several sentences, which floods the screen above the progress bar; it stays in the run log and the result
    out = ", ".join(f"{a} {v:.0f}" for a, v in sorted(est.shares.items(), key=lambda kv: -kv[1]))
    if est.groups:
        out += "; groups " + ", ".join("+".join(g) for g in est.groups)
    return out
