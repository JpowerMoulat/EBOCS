from ebocs import Agent, FixedEstimate, Model, Pipeline, Query, Settings, search
from ebocs import toy

MODELS = [Model("S", 1), Model("M", 2), Model("L", 3)]
BIG = 1e9


def pipeline(right):  # Two agents; `right(a_model, b_model)` says whether the final answer is right
    def call(agent, model, query, inputs):
        return model.name if agent.name == "A" else ("ok" if right(inputs["A"], model.name) else "wrong")
    return Pipeline([Agent("A"), Agent("B", inputs=("A",))], MODELS, call, lambda q, out: out == "ok")


def queries(n=40):
    return [Query(str(i)) for i in range(n)]


def shares():
    return FixedEstimate({"A": 50, "B": 50})


def test_a_budget_gets_past_a_model_that_does_not_help():
    p = pipeline(lambda a, b: b == "L")                     # M is no better for B, only L is
    assert search(p, queries(), shares()).final.config == ("S", "S")     # without a budget it stays stuck
    r = search(p, queries(), shares(), Settings(max_search_price=BIG))
    assert r.final.config == ("S", "L") and r.final.accuracy == 1.0


def test_a_pair_nobody_named_is_no_longer_found_by_widening():
    # M,M only helps if A and B move together; widening now moves only one agent at a time, up
    # its own model order, so a jointly-needed configuration like this is never tried
    p = pipeline(lambda a, b: a == "M" and b == "M")
    assert search(p, queries(), shares()).final.accuracy == 0.0
    r = search(p, queries(), shares(), Settings(max_search_price=BIG))
    assert r.final.accuracy == 0.0 and ("M", "M") not in {t.config for t in r.tests}


def test_larger_jumps_come_after_smaller_ones_highest_share_first():
    models = [Model("S", 1), Model("M", 2), Model("L", 3), Model("XL", 4)]
    def call(agent, model, query, inputs):
        return "wrong"
    p = Pipeline([Agent("A"), Agent("B", inputs=("A",))], models, call, lambda q, out: out == "ok")
    r = search(p, queries(), FixedEstimate({"A": 70, "B": 30}), Settings(max_search_price=BIG))
    jumps = [(t.agents, t.to_models) for t in r.tests[2:]]    # the first 2 tests are the ordinary next-model proposals
    assert jumps == [(("A",), ("L",)), (("B",), ("L",)), (("A",), ("XL",)), (("B",), ("XL",))]
    assert r.stop_reason == "every configuration tried from the best one"


def test_it_ends_only_when_every_configuration_was_tried_if_the_budget_lasts():
    p = pipeline(lambda a, b: False)
    r = search(p, queries(), shares(), Settings(max_search_price=BIG))
    assert r.stop_reason == "every configuration tried from the best one"
    assert len({t.config for t in r.tests}) == 4            # S->M and S->L (the only jump) for each of A and B


def test_it_stops_when_the_budget_is_spent_and_the_stuck_search_spends_it():
    p = pipeline(lambda a, b: False)
    r = search(p, queries(), shares(), Settings(max_search_price=300))
    assert r.stop_reason == "search budget spent" and r.price >= 300
    assert search(p, queries(), shares()).price < 300       # stopping when stuck would have left money unspent


def test_max_config_price_still_applies_to_wider_moves():
    p = pipeline(lambda a, b: False)
    r = search(p, queries(), shares(), Settings(max_search_price=BIG, max_config_price=4))
    assert all(p.list_price(t.config) <= 4 for t in r.tests)


def test_a_target_accuracy_still_stops_it():
    p = pipeline(lambda a, b: True)
    r = search(p, queries(), shares(), Settings(max_search_price=BIG, target_accuracy=0.9))
    assert r.stop_reason == "target accuracy reached"


def test_a_wider_move_with_a_small_real_gain_becomes_a_small_step():
    # L fixes 8 of 400 queries: under the minimum gain, but it breaks none
    def call(agent, model, query, inputs):
        return model.name if agent.name == "A" else ("ok" if model.name == "L" and int(query.id) < 8 else "wrong")
    p = Pipeline([Agent("A"), Agent("B", inputs=("A",))], MODELS, call, lambda q, out: out == "ok")
    r = search(p, queries(400), shares(), Settings(max_search_price=BIG))
    assert r.final.config[1] == "L"


def test_a_large_pipeline_builds_only_the_jump_sizes_it_reaches():
    t = toy.chain8(1, 40)                                   # every jump size for 8 agents would still be a lot of moves
    r = search(t.pipeline, t.queries, FixedEstimate({a: 12.5 for a in t.pipeline.names}), Settings(max_search_price=2000, order_seed=1))
    assert r.stop_reason == "search budget spent"


def test_the_next_model_is_never_deferred_by_cost():
    models = [Model("S", 1), Model("M", 2), Model("L", 100)]
    def call(agent, model, query, inputs):
        return model.name if agent.name == "A" else ("ok" if inputs["A"] == "M" and model.name == "L" else "wrong")
    p = Pipeline([Agent("A"), Agent("B", inputs=("A",))], models, call, lambda q, out: out == "ok")
    r = search(p, queries(), shares(), Settings(max_search_price=BIG, start={"A": "M", "B": "M"}))
    assert r.tests[0].config == ("M", "L") and r.final.config == ("M", "L")  # 50 times the cost, but it is B's next model, tried via the ordinary step 3 proposal


def test_other_spend_counts_toward_the_budget():
    # what was spent outside the agent calls, such as on the load estimator, uses up the same budget
    p = pipeline(lambda a, b: b == "L")
    free = search(p, queries(), shares(), Settings(max_search_price=BIG), other_spend=lambda: 0.0)
    assert free.final.config == ("S", "L")                          # nothing else spent: as without other_spend
    spent = search(p, queries(), shares(), Settings(max_search_price=BIG), other_spend=lambda: BIG)
    assert spent.stop_reason == "search budget spent" and spent.tests == []    # the budget is gone before the first test
    assert spent.price > 0 and spent.price < BIG                              # price still counts the agent calls alone
