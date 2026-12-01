# Ebocs

Ebocs stands for Estimation-Based Optimization of Compound Systems.

Chooses a model for every agent of a multi-agent LLM pipeline. It climbs from the cheapest
configuration, testing one upgrade at a time in the order an LLM's load estimate suggests, and
returns the Pareto frontier of cost and accuracy over everything it measured on all training queries.

This is the reworked design from the doc "Ebocs"
(https://claude.ai/artifact/WAuAFegtYntBN8YGwRMLyC): call cache with early cutoff, paired
confidence bounds that stop hopeless tests early and keep small gains for last, and a load
estimate updated after every accepted upgrade. With the toy pipelines it reproduces the
simulation behind the doc exactly (same staircases, same tests, same call counts; see
`tests/test_regression.py`).

Python 3.10 or newer. The algorithm itself uses only the standard library.

## Install and try it

```bash
cd Ebocs
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ,anthropic to use Claude for the load estimate
pytest                              # 176 tests, about 15 seconds
python examples/run_toy.py          # the doc's worked example: 4 agents, 100 queries, instance 17
python examples/run_toy.py --pipeline chain8 --queries 400 --estimate reversed --verbose
```

`run_toy.py` runs the reworked algorithm, the original design and exhaustive search on the same
toy, and prints each staircase, the calls each needed and the gap to the true frontier.

## Use it on your own pipeline

Start from `examples/my_pipeline_template.py`. The search needs four things:

```python
from ebocs import Agent, CallCache, LLMLoadEstimator, Model, Pipeline, Query, Settings, search
from ebocs.adapters import anthropic_llm

pipeline = Pipeline(
    agents=[Agent("plan", "Writes the steps."), Agent("solve", "Follows the plan.", inputs=("plan",))],
    models=[Model("small", 1), Model("medium", 4), Model("large", 15)],
    call=run_agent,          # run_agent(agent, model, query, inputs) -> output text
    score=is_correct,        # is_correct(query, final_output) -> bool
)
queries = [Query("q1", "question text", expected="answer"), ...]
result = search(pipeline, queries, LLMLoadEstimator(anthropic_llm()), Settings(),
                cache=CallCache("calls.sqlite"), log=print)
print(result.summary())
```

- **Agents** run in the listed order. `inputs` names the agents each one reads (none means it
  reads only the query), so branching pipelines work too; `Pipeline.chain(...)` wires a straight
  chain. `Agent(models=(...))` limits one agent to some of the models.
- **Calls** must be repeatable (temperature 0): the cache keeps the first output it sees for each
  query, agent, model and exact input. `normalize=` makes equal answers identical (for example
  re-serialised JSON) so the agents after them are reused. Change `version=` whenever prompts or
  agent code change, so old outputs are not reused.
- **Broken outputs**: `valid=` (agent, output) -> bool says whether an output is usable, for
  example that it parses. A broken output is never stored, so it is not replayed for the rest of
  the search: the agent is called again, up to `max_attempts=` calls in all (default 2), and a
  query's cost counts every attempt. If all attempts are broken, the last output is used for that
  run only. Exceptions raised by your `call` are not caught: retry rate limits there.
- **Cost and latency**: by default a call costs its model's `price` and takes the measured time.
  Return `CallResult(output, cost=..., latency=...)` to report the real ones. Latency per query is
  taken along the slowest path, from the time stored with each call, so it is right for cached
  calls too.
- **Load estimate**: `LLMLoadEstimator(llm)` takes any function from prompt to reply text.
  `adapters.anthropic_llm()` uses Claude Opus 5.5 with server-side fallbacks on, so an overloaded
  model is retried on a fallback model instead of failing the search (needs
  `pip install anthropic` and `ANTHROPIC_API_KEY`). `FixedEstimate({...})` uses your own shares
  and makes no LLM calls. Every prompt and reply is kept in `estimator.prompts` / `.replies`.
  With `LLMLoadEstimator(llm, cache=cache)`, each usable reading is stored per pipeline and
  configuration, with the upgrades rejected so far, and reused by later runs, also with other queries. A new `version=`, or a change to
  the agents, their wiring or descriptions, or the model pool, asks again; so does `reuse=False`.
  `n_initial=3` asks the LLM 3 independent times for the first reading and averages the shares;
  a group is kept if more than half named it. Each of those readings is shown its own failed
  traces: with 60 or more failures the three see 20 different ones each; with between 21 and 59
  each still sees 20, and every failure is shown to the readings equally often (within one); with
  20 or fewer all three see all of them. `estimator.initial_readings` keeps the raw readings
  (`None` once reused from the cache, or with `n_initial=1`), and the combined `reason` notes any
  agent whose shares spread by 10 or more points, and any group not named by every reading.
  Groups are locked in at that first reading: later updates keep re-estimating shares, but the
  groups they name are not adopted, so a pair can only be dropped or added again by starting over
  with a new initial reading (`reuse=False` or a cache miss).
  `on_estimate=callback` is called with a plain dict after every estimate (`kind` "initial",
  "update", or "recheck" when stuck): the configuration, each individual reading, how much they
  disagree (per agent the min, max, spread and standard deviation of its share, the largest
  spread, and how many readings named each group), the result the search uses and, for updates,
  the previous estimate. The cache stores the individual readings too, so a reused estimate
  still reports them (`reused` True; estimates cached before this have none).

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `min_gain` | 0.03 | gain (3 points of accuracy) an upgrade needs to be accepted at once |
| `z` | 2.0 | width of the bound |
| `checkpoints` | (0.25, 0.5, 1.0) | when a running test is checked, as fractions of the queries |
| `use_cache` | True | reuse stored calls |
| `use_bounds` | True | stop tests early when even the high end is below `min_gain`; keep small steps |
| `dynamic` | True | re-estimate the load after every accepted upgrade |
| `small_steps` | True | take small steps when no upgrade is left |
| `coupled_groups` | True | try a coupled group jointly once its members were all rejected alone; the groups themselves come only from the first reading (see Load estimate) |
| `recheck_groups` | True | when every upgrade of a configuration was rejected and at least two agents were among them, re-estimate shares once with those rejections in view; does not change the groups, which stay as the first reading set them |
| `start` | None | starting models, e.g. `{"solve": "medium"}`; others start on their cheapest model |
| `max_config_price` | None | never propose a configuration whose list price per query is above this |
| `target_accuracy` | None | stop once a staircase point reaches this accuracy |
| `max_search_price` | None | keep searching until this is spent, with wider moves when stuck (see below); no new test starts after that |
| `pilot_queries` | 0 | calls per model to learn real costs before climbing; 0 uses list prices throughout (see below) |
| `order_seed` | 0 | shuffles the fixed query order every test uses |
| `max_workers` | 1 | run a test's queries in parallel threads (between checkpoints) |

`Settings.original()` turns off the cache, the bounds and the dynamic estimate, which is the
design before the rework.

## Searching until the budget is spent

The climb has no optimality guarantee, so with `max_search_price` it does not stop when it gets
stuck. Once no upgrade or small step is left, it widens the search: larger jumps up a single
agent's own model order from the current configuration, skipping one model at a time (2 steps up,
then 3, and so on). Since the climb already starts at the cheapest model for every agent, a wider
move only ever goes up, never sideways or down, and only moves one agent at a time. Within a jump
size, the agent with the highest share per unit of extra cost goes first.

Every move is tested and accepted by the usual rule, and
an accept returns to the normal climb from the new configuration, so a move can leave the staircase
cheaper than the point before it.

The search ends when the budget is spent. The only other ways it ends are `target_accuracy`, if you
set it, and having tried every configuration from the current one, when nothing is left to spend the
budget on. A running test finishes, so spending can overshoot by up to one test. Calls in the cache
cost nothing, so a rerun passes through them and spends its budget on new ones. Without
`max_search_price` the search stops as soon as no upgrade or small step is left.

## Real costs instead of list prices

List prices assume every model uses the same tokens, but reasoning can make a model cost many times
what its list price predicts. With `pilot_queries=5`, after the first load estimate, each other
model runs on 5 queries of one agent, the one with the highest share, reading the starting
configuration's outputs; no other agent is called. A model's multiple is its measured cost there
divided by what the list price predicted from the starting model. A combination that has not run
is then estimated as the agent's starting cost × the list price ratio × the multiple, and is
replaced by its measured cost once it runs, while the multiples improve as more agents use a model.

- Upgrades are ranked by share per unit of this extra cost, and `max_config_price` compares real
  costs, counting unmeasured combinations at list price so a high estimate cannot rule one out.
- Each agent's model order is set once, after the pilot, and stays fixed for the search. A model
  moves ahead only if it is more than 1.2 times cheaper; closer costs keep the list-price order.
  Models stay above the starting model. One multiple per model means the order only differs
  between agents when stored costs from earlier runs differ.
- Costs are stored in the cache per pipeline version and reused, so a later run only pilots models
  with no measured cost, for example a newly added one. Prompt or `version=` changes start again.
- `result.model_order` and `result.expected_costs` show what was used.

## What the search returns

To follow a run, use `bar = ProgressBar(max_price=...)` and pass `log=bar.log, progress=bar.update`
to `search`. Any callback works as `progress`: it gets a
`Progress` (label, queries done and total, new calls, price, cache hits) after every query.

`SearchResult.frontier` is what to choose from: the configurations no other measured one beats on
both measured cost and accuracy, cheapest first. It draws on every configuration that ran on all
training queries, including rejected tests, which may be the best trade-off at some budget even
though they gained too little over the configuration they were tested against. Tests stopped early
are left out, as they were not measured on all queries. `measured` holds all of these points, also
the dominated ones. Each point has its configuration, accuracy, list price, measured cost and latency
per query, and how it was reached. `staircase` is the path the search took, and the `tests` log (each with fixed and broken
counts, gain, bound, decision and the new calls it paid for), the final `shares` and `groups`,
and totals: new agent `calls`, their `price`, `cache_hits` and `llm_calls`.
`result.best_within(price)` picks a frontier point for a measured cost per query, `result.save("result.json")` writes it
all out. `invalid_outputs` counts calls that stayed broken after every attempt, and `query_ids`
lists the queries the search ran on.

## Files

| File | What it does |
|---|---|
| `src/ebocs/search.py` | the algorithm, steps 1 to 6 |
| `src/ebocs/bounds.py` | gain, bound and the accept/reject rule |
| `src/ebocs/estimate.py` | load estimate: the LLM prompt and parsing, blending, `FixedEstimate` |
| `src/ebocs/cache.py`, `runner.py` | the call cache (memory or SQLite) and running queries through it |
| `src/ebocs/costs.py` | measured costs per agent and model, and the estimates from them |
| `src/ebocs/pipeline.py` | `Agent`, `Model`, `Query`, `Pipeline` |
| `src/ebocs/progress.py` | the terminal progress bar |
| `src/ebocs/records.py` | measured points, the Pareto frontier, test records, the result |
| `src/ebocs/evaluation.py` | exhaustive search, true frontier, gap |
| `src/ebocs/toy.py` | the simulation's toy pipelines and the simulated LLM (53.5% accurate blame reader) |
| `tests/make_reference.py` | rebuilds `tests/fixtures/sim_reference.json` from the original simulation code |

## Where to change things when iterating

- Order of upgrades: step 3 in `search.py` (share per unit of extra price).
- Accept and reject rule: `decide` and `is_small_step` in `bounds.py`.
- What the LLM reads and returns: `INSTRUCTIONS` and `LLMLoadEstimator._current` / `._log` in
  `estimate.py`.
- A different estimator (for example one that measures instead of asking): any object with
  `initial(ctx)` and `update(ctx, current)` returning a `LoadEstimate`.

The regression test pins the current behaviour to the simulation, so it will fail on purpose
when you change the algorithm. Regenerate the reference from your changed version, or drop it.

## Not yet tested beyond the toy

Coupled groups, starting models, budgets, latency and the real LLM estimator are implemented
and have unit tests, but none of them was part of the simulation, and nothing has run on a real
pipeline yet. How much the cache saves depends on how often an upgraded agent's output is
identical to the old one, which only a real pipeline can show.
