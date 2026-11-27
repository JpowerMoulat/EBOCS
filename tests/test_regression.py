"""The package must reproduce the simulation behind the doc exactly: the same staircase, the
same tests with the same counts and decisions, and the same number of agent calls.
fixtures/sim_reference.json is written by make_reference.py from the original simulation code."""
import json
import os

import pytest

from ebocs import Settings, search
from ebocs import toy

with open(os.path.join(os.path.dirname(__file__), "fixtures", "sim_reference.json")) as f:
    REFERENCE = json.load(f)

PRIORS = dict(P4=toy.P4, P4_REV=toy.P4_REV, G8=toy.G8, G8_REV=toy.G8_REV)


def settings_for(variant, seed):
    order = 1000 + seed                     # the simulation's query order
    return {
        "final": Settings(order_seed=order, recheck_groups=False),      # the simulation had no second reading
        "original": Settings.original(order_seed=order),
        "cache_only": Settings(use_bounds=False, dynamic=False, order_seed=order),
        "static": Settings(dynamic=False, order_seed=order),
    }[variant]


def run_case(c):
    t = toy.toy4(c["seed"], c["n"]) if c["kind"] == "toy4" else toy.chain8(c["seed"], c["n"])
    est = toy.SimulatedBlameEstimator(PRIORS[c["prior"]], t.culprit, seed=c["seed"],
                                      read_start_traces=c["variant"] == "final")
    return search(t.pipeline, t.queries, est, settings_for(c["variant"], c["seed"]))


@pytest.mark.parametrize("ref", REFERENCE, ids=lambda r: "{kind}-{n}-s{seed}-{prior}-{variant}".format(**r["case"]))
def test_matches_simulation(ref):
    r = run_case(ref["case"])
    assert [[list(p.config), p.list_price, p.accuracy] for p in r.staircase] == ref["staircase"]
    got = [[t.label, t.to_models[0], t.n, t.fixed, t.broken, t.decision, t.calls] for t in r.tests]
    assert got == ref["tests"]
    assert (r.calls, r.price, r.llm_calls) == (ref["calls"], ref["price"], ref["llm_calls"])


def test_worked_example():
    """Instance 17 from the doc's worked example."""
    t = toy.toy4(17)
    r = search(t.pipeline, t.queries, toy.SimulatedBlameEstimator(toy.P4, t.culprit, seed=17),
               Settings(order_seed=1017, recheck_groups=False))
    assert ["".join(p.config) for p in r.staircase] == ["SSSS", "SSMS", "SSLS", "SMLS", "MMLS"]
    assert [p.list_price for p in r.staircase] == [4, 7, 18, 21, 24]
    assert [round(100 * p.accuracy) for p in r.staircase] == [51, 65, 75, 78, 84]
    assert (r.calls, len(r.tests)) == (1676, 10)
    o = search(t.pipeline, t.queries, toy.SimulatedBlameEstimator(toy.P4, t.culprit, seed=17, read_start_traces=False),
               Settings.original(order_seed=1017))
    assert (o.calls, len(o.tests)) == (4000, 9)
