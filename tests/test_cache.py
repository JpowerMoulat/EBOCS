from ebocs import Agent, CallCache, Model, Pipeline, Query, Runner

MODELS = [Model("small", 1), Model("large", 10)]


def make(calls):
    def call(agent, model, query, inputs):
        calls.append((agent.name, model.name))
        if agent.name == "X":
            return "same"                                   # every model gives the same answer
        return f"{agent.name}({model.name},{inputs})"
    return Pipeline.chain([Agent("X"), Agent("Y"), Agent("Z")], MODELS, call, lambda q, out: True)


def test_early_cutoff_reuses_downstream_agents():
    calls = []
    p = make(calls)
    r = Runner(p)
    q = Query("1", "question")
    r.run(q, ("small", "small", "small"))
    assert r.calls == 3
    r.run(q, ("large", "small", "small"))                   # X's output is unchanged: Y and Z reused
    assert r.calls == 4 and r.hits == 2
    r.run(q, ("large", "large", "small"))                   # Y changes, so Z must run again
    assert r.calls == 6
    t = r.run(q, ("small", "large", "small"))               # everything stored already
    assert r.calls == 6
    assert t.cost == 1 + 10 + 1                             # a query's cost counts cached calls too


def test_no_cache_runs_everything():
    r = Runner(make([]), use_cache=False)
    q = Query("1", "question")
    for _ in range(3):
        r.run(q, ("small", "small", "small"))
    assert r.calls == 9


def test_sqlite_cache_survives_a_restart(tmp_path):
    path = str(tmp_path / "calls.sqlite")
    calls = []
    p = make(calls)
    c = CallCache(path)
    Runner(p, c).run(Query("1", "question"), ("small", "small", "small"))
    c.close()
    r = Runner(p, CallCache(path))
    r.run(Query("1", "question"), ("small", "small", "small"))
    assert r.calls == 0 and len(calls) == 3


def test_version_and_query_text_are_part_of_the_key():
    calls = []
    p = make(calls)
    c = CallCache()
    Runner(p, c).run(Query("1", "question"), ("small",) * 3)
    r = Runner(p, c)
    r.run(Query("1", "edited question"), ("small",) * 3)
    assert r.calls == 3
    p.version = "2"
    r.run(Query("1", "question"), ("small",) * 3)
    assert r.calls == 6


def test_latency_follows_the_slowest_path():
    from ebocs import CallResult

    def call(agent, model, query, inputs):
        return CallResult(agent.name, latency={"A": 1.0, "B": 5.0, "C": 2.0, "D": 1.0}[agent.name])
    agents = [Agent("A"), Agent("B", inputs=("A",)), Agent("C", inputs=("A",)), Agent("D", inputs=("B", "C"))]
    p = Pipeline(agents, MODELS, call, lambda q, out: True)
    t = Runner(p).run(Query("1"), ("small",) * 4)
    assert t.latency == 1 + 5 + 1                           # A, then B (slower than C), then D
