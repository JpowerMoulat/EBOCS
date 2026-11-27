from ebocs import Agent, CallCache, CallResult, FixedEstimate, Model, Pipeline, Query, Settings, search
from ebocs.costs import CostBook

MODELS = [Model("S", 1), Model("M", 2), Model("T", 3)]
COST = {"S": 1.0, "M": 20.0, "T": 3.0}      # M lists below T but really costs far more


def pipeline(costs=COST, size=None, right=lambda model: model != "S", version="1"):  # Two agents; B is the output. Returns the pipeline and the list of calls made
    size = size or {"A": 1.0, "B": 1.0}
    calls = []

    def call(agent, model, query, inputs):
        calls.append((agent.name, model.name))
        return CallResult("ok" if right(model.name) else "wrong", cost=costs[model.name] * size[agent.name])
    p = Pipeline([Agent("A"), Agent("B", inputs=("A",))], MODELS, call, lambda q, out: out == "ok", version=version)
    return p, calls


def queries(n=40, prefix="q"):
    return [Query(f"{prefix}{i}") for i in range(n)]


def shares(a=20, b=80):
    return FixedEstimate({"A": a, "B": b})


def test_off_by_default_keeps_the_list_price_order():
    p, calls = pipeline()
    r = search(p, queries(), shares())
    assert r.tests[0].to_models == ("M",) and r.model_order == {} and r.expected_costs == {}


def test_the_pilot_calls_only_the_highest_share_agent_on_each_other_model():
    p, calls = pipeline()
    search(p, queries(), shares(), Settings(pilot_queries=5))
    assert calls[80:90] == [("B", "M")] * 5 + [("B", "T")] * 5


def test_a_model_that_really_costs_more_moves_later_for_every_agent():
    p, _ = pipeline()
    r = search(p, queries(), shares(), Settings(pilot_queries=5))
    assert r.tests[0].to_models == ("T",)
    assert r.model_order == {"A": ["S", "T", "M"], "B": ["S", "T", "M"]}
    assert r.expected_costs["A"]["M"] == 20.0                # A's cost on S x the multiple seen on B


def test_close_costs_keep_the_list_price_order():
    p, _ = pipeline(costs={"S": 1.0, "M": 3.3, "T": 3.0})   # M is under 1.2 times T
    r = search(p, queries(), shares(), Settings(pilot_queries=5))
    assert r.model_order["B"] == ["S", "M", "T"]


def test_upgrades_are_ranked_by_real_extra_cost():
    p, _ = pipeline(size={"A": 1.0, "B": 10.0})             # B's share is higher, but A is 10 times cheaper to upgrade
    r = search(p, queries(), shares(40, 60), Settings(pilot_queries=5))
    assert r.tests[0].agents == ("A",)
    p, _ = pipeline(size={"A": 1.0, "B": 10.0})
    assert search(p, queries(), shares(40, 60)).tests[0].agents == ("B",)   # list prices are the same for both


def test_a_test_reuses_the_pilot_calls():
    p, _ = pipeline(right=lambda model: model == "T")
    r = search(p, queries(), shares(0, 100), Settings(pilot_queries=5))
    first = r.tests[0]
    assert first.agents == ("B",) and first.to_models == ("T",) and first.calls == 35


def test_a_later_run_skips_the_pilot_but_a_new_model_or_version_does_not():
    cache = CallCache()
    p, _ = pipeline()
    search(p, queries(), shares(), Settings(pilot_queries=5), cache=cache)
    p, calls = pipeline()
    r = search(p, queries(prefix="new"), shares(), Settings(pilot_queries=5), cache=cache)
    assert all(m == "S" for _, m in calls[:80]) and calls[80][1] != "M" and r.tests[0].to_models == ("T",)
    assert len(r.tests) and r.model_order["B"] == ["S", "T", "M"]
    p, calls = pipeline(version="2")
    search(p, queries(), shares(), Settings(pilot_queries=5), cache=cache)
    assert calls[80:90] == [("B", "M")] * 5 + [("B", "T")] * 5


def test_costs_survive_a_restart(tmp_path):
    path = str(tmp_path / "calls.sqlite")
    cache = CallCache(path)
    p, _ = pipeline()
    search(p, queries(), shares(), Settings(pilot_queries=5), cache=cache)
    cache.close()
    p, _ = pipeline()
    assert CostBook(p, {"A": "S", "B": "S"}, CallCache(path)).measured("B", "T") == 3.0


def test_max_config_price_ignores_estimates_but_applies_to_measured_costs():
    p, _ = pipeline(costs={"S": 1.0, "M": 20.0, "T": 5.0})
    r = search(p, queries(), shares(), Settings(pilot_queries=5, max_config_price=9))
    # A on T counts at its list price, 3 + B's measured 5 = 8; its estimate of 5 would make it 10 and rule it out
    assert any(t.agents == ("A",) and t.to_models == ("T",) for t in r.tests)
    assert not any(t.agents == ("B",) and t.to_models == ("M",) for t in r.tests)  # B on M is measured at 20


def test_the_search_budget_stops_the_pilot():
    p, calls = pipeline()
    search(p, queries(), shares(), Settings(pilot_queries=5, max_search_price=1))
    assert len(calls) == 80                                 # the starting run spent it all


def test_a_free_pipeline_keeps_the_list_price_order():
    p, _ = pipeline(costs={"S": 0.0, "M": 0.0, "T": 0.0})
    r = search(p, queries(), shares(), Settings(pilot_queries=5))
    assert r.model_order["A"] == ["S", "M", "T"]


def test_trace_splits_the_cost_by_agent():
    from ebocs import Runner
    p, _ = pipeline(size={"A": 1.0, "B": 2.0})
    t = Runner(p).run(Query("q"), ("S", "T"))
    assert t.agent_costs == {"A": 1.0, "B": 6.0} and t.cost == 7.0
