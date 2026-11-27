import json
import warnings

from ebocs import CallCache, LLMLoadEstimator, Settings, search
from ebocs import toy

REPLY = json.dumps({"shares": {"A": 15, "B": 30, "C": 45, "D": 10}, "groups": [["B", "C"]], "reason": "C computes"})


def run(t, cache, replies=None, **kw):  # One search with a counting fake LLM; returns the result, the estimator and the prompts it was sent
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return next(replies) if replies else REPLY
    est = LLMLoadEstimator(llm, cache=cache, **kw)
    return search(t.pipeline, t.queries, est, Settings(order_seed=1017), cache=cache), est, prompts


def test_a_second_run_reuses_every_estimate_and_finds_the_same_staircase():
    t = toy.toy4(17)
    cache = CallCache()
    first, _, prompts = run(t, cache)
    second, est, again = run(t, cache)
    assert prompts and again == [] and second.llm_calls == 0 and est.reused == first.llm_calls
    assert [p.config for p in second.staircase] == [p.config for p in first.staircase]
    assert second.shares == first.shares and second.groups == first.groups


def test_other_queries_reuse_it_but_a_changed_or_new_pipeline_asks_again():
    cache = CallCache()
    run(toy.toy4(17), cache)
    _, est, prompts = run(toy.toy4(17, 60), cache)
    assert est.reused >= 1 and est.reused + len(prompts) >= 1
    changed = toy.toy4(17)
    changed.pipeline.version = "new-prompts"
    _, est, prompts = run(changed, cache)
    assert est.reused == 0 and prompts
    _, est, prompts = run(toy.toy4(18), cache)              # another pipeline: its version differs
    assert est.reused == 0 and prompts


def test_it_survives_a_restart(tmp_path):
    path = str(tmp_path / "calls.sqlite")
    t = toy.toy4(17, 12)                                    # small: every stored call is a disk write
    cache = CallCache(path)
    run(t, cache)
    cache.close()
    _, est, prompts = run(t, CallCache(path))
    assert prompts == [] and est.reused >= 1


def test_reuse_off_asks_again():
    t = toy.toy4(17)
    cache = CallCache()
    run(t, cache)
    _, est, prompts = run(t, cache, reuse=False)
    assert prompts and est.reused == 0


def test_an_unusable_reply_is_not_stored():
    t = toy.toy4(17)
    cache = CallCache()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run(t, cache, replies=iter(["sorry"] * 500))
    _, est, prompts = run(t, cache)
    assert est.reused == 0 and prompts
