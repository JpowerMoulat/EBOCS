from ebocs import Agent, FixedEstimate, Model, Pipeline, Query, Settings, search
from ebocs.evaluation import exhaustive, gap
from ebocs.records import StaircasePoint, pareto
from ebocs import toy

MODELS = [Model("S", 1), Model("L", 4)]


def pt(cost, accuracy):
    return StaircasePoint((str(cost),), accuracy, cost, cost, 0.0)


def test_pareto_keeps_what_nothing_beats_on_both_cost_and_accuracy():
    points = [pt(3, 0.7), pt(1, 0.5), pt(2, 0.5), pt(4, 0.6), pt(5, 0.9)]
    assert [(p.mean_cost, p.accuracy) for p in pareto(points)] == [(1, 0.5), (3, 0.7), (5, 0.9)]


def pipeline(right):  # `right(index, models)`: whether query `index` comes out right
    def call(agent, model, query, inputs):
        return model.name if agent.name == "A" else ("ok" if right(int(query.id), inputs["A"], model.name) else "wrong")
    return Pipeline([Agent("A"), Agent("B", inputs=("A",))], MODELS, call, lambda q, out: out == "ok")


def queries(n=100):
    return [Query(str(i)) for i in range(n)]


def test_a_rejected_configuration_measured_on_all_queries_joins_the_frontier():
    # L on B gains 2 points with no bound clear of zero, and 2 is under the minimum gain
    p = pipeline(lambda i, a, b: i < (50 + 2 if b == "L" else 50))
    r = search(p, queries(), FixedEstimate({"A": 0, "B": 100}), Settings(small_steps=False))
    assert [t.decision for t in r.tests if t.agents == ("B",)][0].startswith("reject") and r.staircase[-1].config == ("S", "S")
    assert [q.config for q in r.frontier] == [("S", "S"), ("S", "L")] and r.frontier[1].via == "rejected"
    assert r.best_within(2).config == ("S", "S") and r.best_within(10).config == ("S", "L") and r.best_within(0.5) is None


def test_a_test_stopped_early_is_left_out():
    p = pipeline(lambda i, a, b: i < 50 and b == "S")       # L breaks everything, so it stops at the first checkpoint
    r = search(p, queries(), FixedEstimate({"A": 0, "B": 100}))
    assert ("S", "L") not in [q.config for q in r.measured] and r.tests[0].n < 100


def test_an_equally_accurate_cheaper_configuration_replaces_a_dearer_one():
    p = pipeline(lambda i, a, b: i < 50 or b == "L")
    r = search(p, queries(), FixedEstimate({"A": 100, "B": 0}), Settings(max_search_price=1e9))
    assert all(("L", "L") != q.config for q in r.frontier)  # A on L adds cost and no accuracy
    assert [q.config for q in r.frontier] == [("S", "S"), ("S", "L")]


def test_the_frontier_is_never_further_from_the_truth_than_the_path():
    t = toy.toy4(17)
    table, _ = exhaustive(t.pipeline, t.queries)
    r = search(t.pipeline, t.queries, toy.SimulatedBlameEstimator(toy.P4, t.culprit, seed=17), Settings(order_seed=1017, recheck_groups=False))
    path = gap(type(r)(**{**r.__dict__, "frontier": r.staircase}), table, toy.B4)
    assert gap(r, table, toy.B4) <= path
