import json

import pytest

from ebocs import Agent, CallCache, Model, Pipeline, Query, Runner, Settings, FixedEstimate, search

MODELS = [Model("S", 1), Model("L", 3)]


def is_json(agent, output):  # only X has to answer in JSON
    if agent.name != "X":
        return True
    try:
        json.loads(output)
        return True
    except ValueError:
        return False


def flaky(replies, **kw):  # X answers from `replies` in turn; Y passes X's answer on
    calls = []
    replies = iter(replies)

    def call(agent, model, query, inputs):
        calls.append(agent.name)
        return next(replies) if agent.name == "X" else f"Y saw {inputs['X']}"
    p = Pipeline.chain([Agent("X"), Agent("Y")], MODELS, call, lambda q, out: "1" in out, **kw)
    return p, calls


def test_a_broken_output_is_retried_and_only_the_good_one_stored():
    p, calls = flaky(["not json", '{"a": 1}'], valid=is_json)
    r = Runner(p)
    t = r.run(Query("1"), ("S", "S"))
    assert calls == ["X", "X", "Y"] and r.calls == 3 and r.invalid == 0
    assert t.outputs["X"] == '{"a": 1}' and t.correct
    assert t.cost == 1 + 1 + 1                              # the broken attempt is paid for too
    r.run(Query("1"), ("S", "S"))
    assert r.calls == 3                                     # the good output is replayed


def test_an_output_broken_every_time_is_used_once_and_not_stored():
    p, calls = flaky(["oops", "oops", "still broken", '{"a": 1}'], valid=is_json)
    r = Runner(p)
    t = r.run(Query("1"), ("S", "S"))
    assert r.invalid == 1 and t.outputs["X"] == "oops" and not t.correct
    t = r.run(Query("1"), ("S", "S"))                       # tried again, never replayed
    assert r.invalid == 1 and t.outputs["X"] == '{"a": 1}' and t.correct


def test_max_attempts():
    p, calls = flaky(["a", "b", "c", "d"], valid=is_json, max_attempts=3)
    r = Runner(p)
    r.run(Query("1"), ("S", "S"))
    assert calls.count("X") == 3 and r.invalid == 1
    with pytest.raises(ValueError):
        flaky([], valid=is_json, max_attempts=0)


def test_without_a_check_every_output_is_stored():
    p, calls = flaky(["", "x"])
    r = Runner(p)
    r.run(Query("1"), ("S", "S"))
    r.run(Query("1"), ("S", "S"))
    assert calls == ["X", "Y"]                              # the empty output was stored and replayed


def test_the_search_reports_broken_outputs():
    def call(agent, model, query, inputs):
        return "" if model.name == "S" and query.id == "0" else "ok"
    p = Pipeline.chain([Agent("X")], MODELS, call, lambda q, out: out == "ok", valid=lambda a, out: out != "")
    r = search(p, [Query(str(i)) for i in range(20)], FixedEstimate({"X": 100}), Settings(), cache=CallCache())
    assert r.invalid_outputs >= 1 and "Broken outputs" in r.summary()
    assert r.query_ids == [str(i) for i in range(20)]
