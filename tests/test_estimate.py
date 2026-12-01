import json
import re
from collections import Counter

import pytest

from ebocs import Agent, CallCache, LLMLoadEstimator, Model, Pipeline, Query, Settings, search
from ebocs.estimate import LoadEstimate, blend, combine_readings, parse_estimate
from ebocs import toy


def test_parse_estimate():
    text = 'Sure.\n{"shares": {"A": 2, "B": 6, "X": 5}, "groups": [["C", "B"], ["A"]], "reason": "B plans"}'
    est = parse_estimate(text, ["A", "B", "C"])
    assert est.shares == {"A": 25.0, "B": 75.0, "C": 0.0}
    assert est.groups == [("B", "C")]                    # pipeline order; one-agent groups dropped
    assert parse_estimate("no json here", ["A"]) is None
    assert parse_estimate('{"shares": {"A": 0}}', ["A"]) is None


def test_blend():
    assert blend({"A": 100, "B": 0}, {"A": 0, "B": 100}, 0.3) == {"A": 70.0, "B": 30.0}


def test_llm_estimator_runs_a_search_with_a_fake_llm():
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        return json.dumps({"shares": {"A": 15, "B": 30, "C": 45, "D": 10}, "groups": [], "reason": "C computes"})

    t = toy.toy4(17)
    # recheck_groups off: this test counts one reading per accepted upgrade, not the group recheck (covered in test_search.py)
    r = search(t.pipeline, t.queries, LLMLoadEstimator(fake_llm, n_traces=5), Settings(order_seed=1017, recheck_groups=False))
    assert r.llm_calls == len(prompts) == 1 + sum(p.via != "start" for p in r.staircase)
    assert "Failed query 5" in prompts[0] and "Failed query 6" not in prompts[0]
    assert "## Log of tests so far" in prompts[1] and "fixed" in prompts[1]
    assert r.final.accuracy > r.staircase[0].accuracy


def test_combine_readings_averages_shares_and_flags_disagreement():
    readings = [LoadEstimate({"A": 10, "B": 90}), LoadEstimate({"A": 30, "B": 70}), LoadEstimate({"A": 20, "B": 80})]
    est = combine_readings(readings)
    assert est.shares == {"A": 20.0, "B": 80.0}             # the mean of 10/30/20 and 90/70/80
    assert "A (20)" in est.reason and "B (20)" in est.reason  # spread of 20 points on both, over the 10-point default


def test_combine_readings_keeps_a_group_named_by_a_majority():
    readings = [LoadEstimate({"A": 50, "B": 50}, [("A", "B")]), LoadEstimate({"A": 50, "B": 50}, [("A", "B")]),
                LoadEstimate({"A": 50, "B": 50}, [])]
    est = combine_readings(readings)
    assert est.groups == [("A", "B")] and "named by only some" not in est.reason
    readings[1] = LoadEstimate({"A": 50, "B": 50}, [])      # now only one of three names it
    est = combine_readings(readings)
    assert est.groups == [] and "A+B" in est.reason


def test_n_initial_averages_several_llm_calls_and_records_them():
    replies = iter([json.dumps({"shares": {"A": 10, "B": 30, "C": 50, "D": 10}, "groups": [], "reason": ""}),
                     json.dumps({"shares": {"A": 20, "B": 30, "C": 40, "D": 10}, "groups": [], "reason": ""}),
                     json.dumps({"shares": {"A": 30, "B": 30, "C": 30, "D": 10}, "groups": [], "reason": ""})]
                    + [json.dumps({"shares": {"A": 25, "B": 25, "C": 25, "D": 25}, "groups": [], "reason": ""})] * 10)
    t = toy.toy4(17)
    est = LLMLoadEstimator(lambda prompt: next(replies), n_initial=3)
    r = search(t.pipeline, t.queries, est, Settings(order_seed=1017, recheck_groups=False))
    assert est.initial_readings is not None and len(est.initial_readings) == 3
    assert [reading.shares["A"] for reading in est.initial_readings] == [10.0, 20.0, 30.0]
    assert r.llm_calls >= 3                                 # the 3 initial calls, plus later updates


def test_n_initial_one_leaves_initial_readings_unset():
    replies = iter([json.dumps({"shares": {"A": 25, "B": 25, "C": 25, "D": 25}, "groups": [], "reason": ""})] * 10)
    t = toy.toy4(17)
    est = LLMLoadEstimator(lambda prompt: next(replies))
    search(t.pipeline, t.queries, est, Settings(order_seed=1017, recheck_groups=False))
    assert est.initial_readings is None


def traces_shown(n_failed, n_initial=3, n_traces=20):  # Runs the first estimate on `n_failed` failures; returns, per LLM call, the ids of the failed queries it was shown
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        return json.dumps({"shares": {"A": 100}, "groups": [], "reason": ""})

    p = Pipeline([Agent("A")], [Model("S", 1)], lambda *a: "wrong", lambda q, out: False)
    search(p, [Query(f"q{i}", f"<q{i}>") for i in range(n_failed)], LLMLoadEstimator(fake_llm, n_initial=n_initial, n_traces=n_traces), Settings())
    return [re.findall(r"<(q\d+)>", prompt) for prompt in prompts[:n_initial]]


def test_each_first_reading_gets_its_own_failures_when_there_are_enough():
    shown = traces_shown(100)
    assert [len(s) for s in shown] == [20, 20, 20]
    assert len(set(shown[0] + shown[1] + shown[2])) == 60


@pytest.mark.parametrize("n_failed", [21, 30, 45, 59])
def test_fewer_failures_are_spread_evenly_over_the_first_readings(n_failed):
    shown = traces_shown(n_failed)
    assert all(len(s) == len(set(s)) == 20 for s in shown)           # no reading sees a failure twice
    assert len({frozenset(s) for s in shown}) == 3                    # every reading gets different input
    times = Counter(q for s in shown for q in s)
    assert len(times) == n_failed and max(times.values()) - min(times.values()) <= 1


def test_with_few_failures_every_first_reading_sees_them_all():
    shown = traces_shown(12)
    assert [sorted(s) for s in shown] == [sorted(f"q{i}" for i in range(12))] * 3


def test_a_stored_reading_of_one_sample_is_not_reused_for_spread_readings():
    calls = []

    def fake_llm(prompt):
        calls.append(prompt)
        return json.dumps({"shares": {"A": 100}, "groups": [], "reason": ""})

    p = Pipeline([Agent("A")], [Model("S", 1)], lambda *a: "wrong", lambda q, out: False)
    queries, cache = [Query(f"q{i}", f"<q{i}>") for i in range(50)], CallCache()
    search(p, queries, LLMLoadEstimator(fake_llm, cache=cache), Settings(), cache=cache)
    search(p, queries, LLMLoadEstimator(fake_llm, cache=cache, n_initial=3), Settings(), cache=cache)
    assert len(calls) == 4                                            # one single reading, then three new ones
    search(p, queries, LLMLoadEstimator(fake_llm, cache=cache, n_initial=3), Settings(), cache=cache)
    assert len(calls) == 4                                            # and those three are stored


def three_readings_then_equal():  # Three first readings that disagree on A and C and split on the group A+B, then equal shares for every update
    first = [({"A": 10, "B": 30, "C": 50, "D": 10}, [["A", "B"]]), ({"A": 20, "B": 30, "C": 40, "D": 10}, [["A", "B"]]), ({"A": 30, "B": 30, "C": 30, "D": 10}, [])]
    return iter([json.dumps({"shares": s, "groups": g, "reason": ""}) for s, g in first] + [json.dumps({"shares": {"A": 25, "B": 25, "C": 25, "D": 25}, "groups": [], "reason": ""})] * 50)


def test_on_estimate_reports_every_reading_and_how_much_they_disagree():
    replies, seen = three_readings_then_equal(), []
    t = toy.toy4(17)
    search(t.pipeline, t.queries, LLMLoadEstimator(lambda prompt: next(replies), n_initial=3, on_estimate=seen.append), Settings(order_seed=1017))
    first = seen[0]
    assert first["kind"] == "initial" and first["asked"] == first["usable"] == 3 and not first["reused"]
    assert [r["shares"]["A"] for r in first["readings"]] == [10.0, 20.0, 30.0]
    assert first["share_stats"]["A"]["spread"] == 20.0 and first["share_stats"]["B"]["spread"] == 0.0 and first["max_spread"] == 20.0
    assert first["group_votes"] == {"A+B": 2} and first["result"]["shares"]["A"] == 20.0 and first["result"]["groups"] == [["A", "B"]]
    later = seen[1:]
    assert later and all(e["kind"] in ("update", "recheck") and len(e["readings"]) == 1 and "previous" in e and e["share_stats"] == {} for e in later)
    assert all((e["kind"] == "recheck") == bool(e["rejected"]) for e in later)
    json.dumps(seen)                                        # plain data, ready for a log


def test_a_reused_estimate_still_reports_its_readings():
    cache, replies, first, second = CallCache(), three_readings_then_equal(), [], []
    t = toy.toy4(17)
    search(t.pipeline, t.queries, LLMLoadEstimator(lambda prompt: next(replies), cache=cache, n_initial=3, on_estimate=first.append), Settings(order_seed=1017), cache=cache)

    def unused(prompt):
        raise AssertionError("the stored estimates should be reused")
    search(t.pipeline, t.queries, LLMLoadEstimator(unused, cache=cache, n_initial=3, on_estimate=second.append), Settings(order_seed=1017), cache=cache)
    assert second[0]["reused"] and second[0]["asked"] is None and second[0]["usable"] is None
    assert second[0]["readings"] == first[0]["readings"] and second[0]["max_spread"] == first[0]["max_spread"] == 20.0
    assert len(second) == len(first)


def test_unparsable_reply_keeps_the_previous_estimate():
    replies = iter([json.dumps({"shares": {"A": 1, "B": 1, "C": 1, "D": 1}})] + ["sorry"] * 100)
    t = toy.toy4(17)
    est = LLMLoadEstimator(lambda prompt: next(replies))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = search(t.pipeline, t.queries, est, Settings(order_seed=1017))
    assert all(abs(s - 25) < 1e-9 for s in r.shares.values())
