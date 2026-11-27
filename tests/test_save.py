import json

from ebocs import VERSION, Agent, FixedEstimate, Model, Pipeline, Query, Settings, search


def pipeline():
    def call(agent, model, query, inputs):
        return "ok" if model.name == "L" else "wrong"
    return Pipeline([Agent("A")], [Model("S", 1), Model("L", 4)], call, lambda q, out: out == "ok")


def test_the_result_carries_its_own_settings_models_and_version():
    p = pipeline()
    s = Settings(order_seed=7, min_gain=0.05)
    r = search(p, [Query(str(i)) for i in range(20)], FixedEstimate({"A": 100}), s)
    assert r.settings["order_seed"] == 7 and r.settings["min_gain"] == 0.05
    assert r.models == [("S", 1), ("L", 4)]
    assert r.version == VERSION


def test_the_result_round_trips_through_json_with_the_new_fields():
    p = pipeline()
    r = search(p, [Query(str(i)) for i in range(20)], FixedEstimate({"A": 100}), Settings(order_seed=3))
    back = json.loads(json.dumps(r.to_dict()))
    assert back["settings"]["order_seed"] == 3 and back["models"] == [["S", 1], ["L", 4]] and back["version"] == VERSION
