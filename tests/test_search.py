import pytest

import json

from ebocs import Agent, CallCache, FixedEstimate, LLMLoadEstimator, Model, Pipeline, Query, Settings, search
from ebocs import toy
from ebocs.evaluation import exhaustive, frontier, gap

MODELS = [Model("S", 1), Model("L", 2)]


def coupled_pipeline():
    """Y is right only when both X and Y use L: neither upgrade helps on its own."""
    def call(agent, model, query, inputs):
        if agent.name == "X":
            return model.name
        return "ok" if inputs["X"] == "L" and model.name == "L" else "wrong"
    p = Pipeline.chain([Agent("X"), Agent("Y")], MODELS, call, lambda q, out: out == "ok")
    return p, [Query(str(i)) for i in range(200)]


def test_coupled_group_is_tried_once_its_members_fail_alone():
    p, qs = coupled_pipeline()
    r = search(p, qs, FixedEstimate({"X": 50, "Y": 50}, groups=[("X", "Y")]))
    assert [t.label for t in r.tests] == ["Y", "X", "X+Y"]
    assert [t.decision for t in r.tests] == ["reject (clear)", "reject (clear)", "accept"]
    assert r.final.config == ("L", "L") and r.final.accuracy == 1.0


def reply(*groups):  # A load estimate reply with equal shares for X and Y
    return json.dumps({"shares": {"X": 50, "Y": 50}, "groups": [list(g) for g in groups], "reason": ""})


def test_groups_stay_locked_after_the_initial_reading():
    p, qs = coupled_pipeline()
    # 1: initial reading, no groups. 2: the recheck once X and Y are both rejected alone would
    # name the group, but groups are locked after the initial reading, so it is not adopted.
    replies, prompts = iter([reply(), reply(("X", "Y"))]), []

    def llm(prompt):
        prompts.append(prompt)
        return next(replies)
    r = search(p, qs, LLMLoadEstimator(llm, cache=CallCache()), cache=CallCache())
    assert [t.label for t in r.tests] == ["Y", "X"]
    assert r.groups == [] and r.final.config == ("S", "S") and r.llm_calls == 2
    assert "Rejected in this configuration" not in prompts[0]
    assert "Rejected in this configuration\n\nX, Y." in prompts[1]


def test_the_groups_are_read_again_only_once_per_configuration():
    p, qs = coupled_pipeline()
    calls = []

    def llm(prompt):
        calls.append(prompt)
        return reply()
    r = search(p, qs, LLMLoadEstimator(llm))
    assert [t.label for t in r.tests] == ["Y", "X"] and len(calls) == 2 and r.final.config == ("S", "S")


def test_a_later_run_reuses_the_reading_taken_after_the_rejections():
    p, qs = coupled_pipeline()
    cache = CallCache()
    replies = iter([reply(), reply(("X", "Y"))])
    first = search(p, qs, LLMLoadEstimator(lambda prompt: next(replies), cache=cache), cache=cache)
    def unused(prompt):
        raise AssertionError("the stored readings should be reused")
    second = search(p, qs, LLMLoadEstimator(unused, cache=cache), cache=cache)
    assert [t.label for t in second.tests] == [t.label for t in first.tests] == ["Y", "X"]


def test_the_groups_are_not_read_again_when_switched_off_or_with_one_rejected_agent():
    p, qs = coupled_pipeline()
    calls = []

    def llm(prompt):
        calls.append(prompt)
        return reply()
    search(p, qs, LLMLoadEstimator(llm), Settings(recheck_groups=False))
    assert len(calls) == 1
    calls.clear()
    one = Pipeline([Agent("X")], MODELS, lambda agent, model, query, inputs: "wrong", lambda q, out: out == "ok")
    search(one, qs, LLMLoadEstimator(lambda prompt: calls.append(prompt) or json.dumps({"shares": {"X": 100}, "groups": [], "reason": ""})))
    assert len(calls) == 1


def test_an_update_keeps_the_initial_groups():
    def call(agent, model, query, inputs):
        return "ok" if agent.name == "Z" and model.name == "L" else "wrong"
    p = Pipeline.chain([Agent("X"), Agent("Y"), Agent("Z")], MODELS, call, lambda q, out: out == "ok")
    replies = iter([json.dumps({"shares": {"X": 10, "Y": 10, "Z": 80}, "groups": [["X", "Y"]], "reason": ""})] + [json.dumps({"shares": {"X": 50, "Y": 50, "Z": 0}, "groups": [], "reason": ""})] * 5)
    r = search(p, [Query(str(i)) for i in range(40)], LLMLoadEstimator(lambda prompt: next(replies)))
    assert r.groups == [("X", "Y")]       # the later readings' empty groups are not adopted


def test_without_groups_the_search_stays_cheap():
    p, qs = coupled_pipeline()
    r = search(p, qs, FixedEstimate({"X": 50, "Y": 50}))
    assert r.final.config == ("S", "S")


def test_budget_and_target():
    t = toy.toy4(17)
    est = lambda: toy.SimulatedBlameEstimator(toy.P4, t.culprit, seed=17)
    r = search(t.pipeline, t.queries, est(), Settings(order_seed=1017, max_config_price=18))
    assert all(p.list_price <= 18 for p in r.staircase)
    assert all(t.pipeline.list_price(test.config) <= 18 for test in r.tests)
    r = search(t.pipeline, t.queries, est(), Settings(order_seed=1017, target_accuracy=0.7))
    assert r.final.accuracy >= 0.7 and r.stop_reason == "target accuracy reached"
    assert r.staircase[-2].accuracy < 0.7


def test_start_models():
    t = toy.toy4(17)
    r = search(t.pipeline, t.queries, FixedEstimate(toy.P4), Settings(start={"C": "M"}))
    assert r.staircase[0].config == ("S", "S", "M", "S")


def test_staircase_points_are_on_or_below_the_true_frontier():
    t = toy.toy4(3)
    table, runner = exhaustive(t.pipeline, t.queries)
    assert len(table) == 81
    r = search(t.pipeline, t.queries, toy.SimulatedBlameEstimator(toy.P4, t.culprit, seed=3))
    for pt in r.staircase:
        assert table[pt.config][1] == pt.accuracy
    assert gap(r, table, toy.B4) >= 0
    best = frontier(table)
    assert table[best[-1]][1] == max(a for _, a in table.values())


def test_duplicate_query_ids_are_refused():
    p, _ = coupled_pipeline()
    with pytest.raises(ValueError):
        search(p, [Query("1"), Query("1")], FixedEstimate({"X": 1, "Y": 1}))
