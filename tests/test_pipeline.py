import pytest

from ebocs import Agent, Model, Pipeline

MODELS = [Model("cheap", 1), Model("mid", 3), Model("big", 9)]
call = lambda *a: ""
score = lambda q, out: True


def test_agents_must_read_earlier_agents():
    with pytest.raises(ValueError):
        Pipeline([Agent("A", inputs=("B",)), Agent("B")], MODELS, call, score)


def test_models_sorted_by_price_and_per_agent_lists():
    p = Pipeline([Agent("A"), Agent("B", inputs=("A",), models=("mid", "big"))], MODELS, call, score)
    assert p.candidates("A") == ("cheap", "mid", "big")
    assert p.cheapest() == ("cheap", "mid")
    assert p.next_model(("cheap", "mid"), "B") == "big"
    assert p.next_model(("cheap", "big"), "B") is None
    assert p.list_price(("mid", "big")) == 12
    with pytest.raises(ValueError):
        p.make_config({"B": "cheap"})


def test_describe_mentions_every_agent_and_model():
    p = Pipeline.chain([Agent("Plan", "Plans."), Agent("Solve", "Solves.")], MODELS, call, score)
    text = p.describe()
    assert "Plan: Plans. Reads: the query." in text and "Solve: Solves. Reads: Plan." in text
    assert "big: 9" in text
