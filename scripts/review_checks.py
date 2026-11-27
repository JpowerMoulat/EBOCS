# The simulated checks behind Ebocs's REVIEW.md: no API calls, only fake pipelines and the toys. Run with the name of a section, or none for all of them.
import hashlib
import json
import random
import sys
import time
import warnings
from statistics import fmean

from ebocs import Agent, CallResult, FixedEstimate, LLMLoadEstimator, Model, Pipeline, Query, Settings, search, toy
from ebocs.evaluation import exhaustive, gap
from ebocs.runner import Runner


def unit(*key):  # A repeatable random number in [0, 1) from any key
    return int(hashlib.sha256(repr(key).encode()).hexdigest()[:12], 16) / 16 ** 12


def false_accepts():  # How often the accept rule fires when an upgrade has no effect at all, by queries and by how often the two configurations disagree
    rng = random.Random(1)
    print("queries  disagree 5%  disagree 10%  disagree 20%  disagree 30%")
    for n in (30, 50, 100, 120, 200, 500, 1000):
        cells = []
        for d in (0.05, 0.1, 0.2, 0.3):
            hits = 0
            for _ in range(20000):
                changed = sum(rng.random() < d for _ in range(n)) if n <= 200 else max(0, round(rng.gauss(n * d, (n * d * (1 - d)) ** 0.5)))
                fixed = sum(rng.random() < 0.5 for _ in range(changed)) if changed < 100 else round(rng.gauss(changed / 2, (changed / 4) ** 0.5))
                hits += (2 * fixed - changed) / n >= 0.03
            cells.append(f"{100 * hits / 20000:11.1f}%")
        print(f"{n:7d} " + " ".join(cells))


def null_pipeline(agents=3, models=5, flip=0.1):  # Every configuration is equally good: each agent's model changes only which queries come out right, not how many
    pool = [Model(f"m{i}", 2.0 ** i) for i in range(models)]
    names = [f"a{i}" for i in range(agents)]

    def call(agent, model, query, inputs):
        return model.name if agent.name != names[-1] else "|".join([inputs[a] for a in names[:-1]] + [model.name])

    def score(query, output):
        base = unit("base", query.id) < 0.5
        return base != (unit("flip", query.id, output) < flip)
    return Pipeline([Agent(a, inputs=tuple(names[:-1]) if a == names[-1] else ()) for a in names], pool, call, score)


def selection_bias():  # With no real differences, what does a search that spends its budget report, compared with the truth of 50%?
    print("queries  budget share  tests  accepted  frontier points  top training accuracy  same points on 2000 new queries")
    for n in (30, 120, 500):
        for share in (0.0, 0.1, 0.5):
            rows = []
            for seed in range(10):
                p = null_pipeline()
                train = [Query(f"s{seed}-{i}") for i in range(n)]
                full = 125 * n * 3 * 16
                st = Settings(order_seed=seed, max_search_price=share * full) if share else Settings(order_seed=seed)
                r = search(p, train, FixedEstimate({a: 100 / 3 for a in p.names}), st)
                truth = fmean(trace.correct for trace in Runner(p).run_many([Query(f"t{seed}-{i}") for i in range(2000)], r.frontier[-1].config))  # the simulation's true accuracy of the top point, for the analysis only
                rows.append((len(r.tests), sum(t.decision.startswith("accept") for t in r.tests), len(r.frontier), r.frontier[-1].accuracy, truth))
            print(f"{n:7d} {share:13.0%} {fmean(x[0] for x in rows):6.0f} {fmean(x[1] for x in rows):9.1f} {fmean(x[2] for x in rows):16.1f} {100 * fmean(x[3] for x in rows):21.1f}% {100 * fmean(x[4] for x in rows):20.1f}%")


def toy_budget():  # On the toy with real differences: gap to the true frontier on training and on new queries, for no budget and for shares of what exhaustive search costs
    seeds = range(30)
    print("mode            price share  tests  frontier  gap train  gap new queries  training optimism")
    rows = {}
    for seed in seeds:
        t = toy.toy4(seed)
        table, ex = exhaustive(t.pipeline, t.queries)
        new = toy.toy4(seed, 500)
        test_table, _ = exhaustive(new.pipeline, new.queries[100:])
        for label, share in (("climb", None), ("5%", 0.05), ("10%", 0.1), ("25%", 0.25), ("50%", 0.5), ("100%", 1.0)):
            st = Settings(order_seed=1000 + seed, recheck_groups=False, max_search_price=None if share is None else share * ex.price)
            r = search(t.pipeline, t.queries, toy.SimulatedBlameEstimator(toy.P4, t.culprit, seed=seed), st)
            rows.setdefault(label, []).append((r.price / ex.price, len(r.tests), len(r.frontier), gap(r, table, toy.B4), gap(r, test_table, toy.B4), fmean(p.accuracy - test_table[p.config][1] for p in r.frontier)))
    for label, xs in rows.items():
        print(f"{label:15s} {fmean(x[0] for x in xs):11.0%} {fmean(x[1] for x in xs):6.1f} {fmean(x[2] for x in xs):9.1f} {100 * fmean(x[3] for x in xs):10.2f} {100 * fmean(x[4] for x in xs):16.2f} {100 * fmean(x[5] for x in xs):18.2f}")


def toy_estimators():  # How much the order from the load estimate is worth: right prior, reversed prior, equal shares; with no budget and with 25% of exhaustive
    print("estimator      budget  price share  tests  gap train  gap new queries")
    rows = {}
    for seed in range(30):
        t = toy.toy4(seed)
        table, ex = exhaustive(t.pipeline, t.queries)
        new = toy.toy4(seed, 500)
        test_table, _ = exhaustive(new.pipeline, new.queries[100:])
        makers = {"right prior": lambda: toy.SimulatedBlameEstimator(toy.P4, t.culprit, seed=seed), "reversed prior": lambda: toy.SimulatedBlameEstimator(toy.P4_REV, t.culprit, seed=seed), "equal, fixed": lambda: FixedEstimate({a: 25 for a in t.pipeline.names})}
        for name, make in makers.items():
            for label, share in (("none", None), ("10%", 0.1), ("25%", 0.25)):
                st = Settings(order_seed=1000 + seed, recheck_groups=False, max_search_price=None if share is None else share * ex.price)
                r = search(t.pipeline, t.queries, make(), st)
                rows.setdefault((name, label), []).append((r.price / ex.price, len(r.tests), gap(r, table, toy.B4), gap(r, test_table, toy.B4)))
    for (name, label), xs in rows.items():
        print(f"{name:14s} {label:6s} {fmean(x[0] for x in xs):11.0%} {fmean(x[1] for x in xs):6.1f} {100 * fmean(x[2] for x in xs):10.2f} {100 * fmean(x[3] for x in xs):16.2f}")


def two_models(call):
    return Pipeline([Agent("A"), Agent("B", inputs=("A",))], [Model("S", 1), Model("L", 4)], call, lambda q, out: out == "ok")


def early_rejection():  # A cheaper configuration exactly as accurate as the current one: does it reach the frontier?
    print("queries  cheaper equal configuration on the frontier  test stopped after")
    for n in (100, 300, 380, 400, 1000):
        def call(agent, model, query, inputs):  # B on L fixes half; A's model changes nothing, so A on S is as good as A on L
            return model.name if agent.name == "A" else ("ok" if model.name == "L" and int(query.id) % 2 == 0 else "wrong")
        p = two_models(call)
        r = search(p, [Query(str(i)) for i in range(n)], FixedEstimate({"A": 50, "B": 50}), Settings(start={"A": "L", "B": "S"}, max_search_price=1e12))
        test = [t for t in r.tests if t.config == ("S", "L")]
        print(f"{n:7d} {str(('S', 'L') in [q.config for q in r.frontier]):44s} {test[0].n if test else 'not tested'}")


def edge_cases():  # Replies and settings that could stop or hang a search
    def call(agent, model, query, inputs):
        return model.name if agent.name == "A" else "wrong"
    p = two_models(call)
    qs = [Query(str(i)) for i in range(20)]
    for label, reply in (("groups is a number", '{"shares": {"A": 1, "B": 1}, "groups": 5}'), ("a group is a number", '{"shares": {"A": 1, "B": 1}, "groups": [1]}'), ("a group is text", '{"shares": {"A": 1, "B": 1}, "groups": ["AB"]}')):
        try:
            search(p, qs, LLMLoadEstimator(lambda prompt: reply))
            print(f"reply where {label}: handled")
        except Exception as e:
            print(f"reply where {label}: search crashed with {type(e).__name__}: {e}")

    def refuse(prompt):
        raise RuntimeError("the model declined to give a load estimate")
    try:
        search(p, qs, LLMLoadEstimator(refuse))
    except Exception as e:
        print(f"estimator raises, as adapters.anthropic_llm does on a refusal: search crashed with {type(e).__name__}")

    def always_right(agent, model, query, inputs):
        return model.name if agent.name == "A" else "ok"
    calls = []
    p = two_models(lambda agent, model, query, inputs: (calls.append(model.name), always_right(agent, model, query, inputs))[1])
    r = search(p, qs, FixedEstimate({"A": 50, "B": 50}), Settings(max_search_price=1e12))
    print(f"already 100% accurate with a budget: {len(r.tests)} tests, spent {r.price:g}, against {sum(1 for c in calls if c == 'S')} calls on the cheap model; frontier {[q.config for q in r.frontier]}")

    import signal
    def timed_out(*a):
        raise TimeoutError
    signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(10)
    try:
        p = two_models(call)
        search(p, qs, FixedEstimate({"A": 50, "B": 50}), Settings(min_gain=0.0, max_search_price=1e12))
        print("min_gain=0 with a budget: finished")
    except TimeoutError:
        print("min_gain=0 with a budget: still looping after 10 seconds, spending nothing")
    finally:
        signal.alarm(0)


def scaling():  # Time spent choosing moves on large pipelines, where every call is free and instant
    for agents, models in ((8, 3), (12, 5), (20, 5)):
        pool = [Model(f"m{i}", 2.0 ** i) for i in range(models)]
        names = [f"a{i}" for i in range(agents)]
        p = Pipeline([Agent(a) for a in names], pool, lambda agent, model, query, inputs: "wrong", lambda q, out: out == "ok", output_agent=names[-1])
        stamps = []

        def log(message):
            stamps.append((time.perf_counter(), message))
        t0 = time.perf_counter()
        import signal

        def timed_out(*a):
            raise TimeoutError
        signal.signal(signal.SIGALRM, timed_out)
        signal.alarm(60)
        try:
            search(p, [Query(str(i)) for i in range(4)], FixedEstimate({a: 100 / agents for a in names}), Settings(max_search_price=1e15), log=log)
            note = "finished"
        except (TimeoutError, MemoryError) as e:
            note = f"stopped at 60 seconds"
        finally:
            signal.alarm(0)
        tests = [s for s in stamps if " queries, fixed" in s[1]]
        widest = max((s[1].split(":")[0].count("->") for s in tests), default=0)
        longest = max((b[0] - a[0] for a, b in zip(stamps, stamps[1:])), default=0)
        print(f"{agents} agents, {models} models: {len(tests)} tests, widest move {widest} agents, longest pause between log lines {longest:.1f}s, {note}")


SECTIONS = dict(false_accepts=false_accepts, selection_bias=selection_bias, toy_budget=toy_budget, toy_estimators=toy_estimators, early_rejection=early_rejection, edge_cases=edge_cases, scaling=scaling)

if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for name in sys.argv[1:] or SECTIONS:
        print(f"\n== {name} ==", flush=True)
        SECTIONS[name]()
