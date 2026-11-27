"""The toy pipelines from the simulation, as Pipelines, and a simulated LLM for the load estimate.

Every agent call is deterministic given (query, agent, model, input), like an LLM at
temperature 0, and costs nothing to run. Structured agents return identical outputs across
models when they are right, free-text agents never do, which is what decides how often the
cache can skip a rerun.

toy4:   A extracts the data, B writes a plan (free text), C computes, D formats the answer.
        B's plan matters much more when C is strong.
chain8: Parse, Plan, Solve, Extract, Critique, Verify, Explain, Format.

Models S, M and L cost 1, 4 and 15 per call."""
from __future__ import annotations

import hashlib
import random
from statistics import NormalDist
from typing import Callable, Sequence

from .estimate import EstimateContext, LoadEstimate
from .pipeline import Agent, Model, Pipeline, Query
from .runner import Trace

_N = NormalDist()
RHO = 0.97     # how strongly difficulty is shared between models (1 = strictly nested successes)
MODELS = [Model("S", 1, "small, cheapest"), Model("M", 4, "medium"), Model("L", 15, "large, strongest")]

# first load estimates used in the simulation: a good one and a reversed one
P4 = {"C": 45, "B": 30, "A": 15, "D": 10}
P4_REV = {"D": 45, "A": 30, "B": 15, "C": 10}
G8 = {"Solve": 30, "Plan": 20, "Critique": 12, "Verify": 12, "Parse": 8, "Extract": 6, "Explain": 6, "Format": 6}
G8_REV = dict(zip(G8, reversed(list(G8.values()))))
# cost budgets the simulation's gap to the true frontier is averaged over
B4 = [7, 10, 13, 18, 21, 24, 30, 35, 46, 60]
B8 = [12, 16, 20, 25, 30, 40, 50, 65, 80, 100, 120]


class _Draws:
    def __init__(self, seed):
        self.seed = str(seed)

    def u(self, *key) -> float:
        h = hashlib.sha256(("|".join(map(str, key)) + "#" + self.seed).encode()).digest()
        return (int.from_bytes(h[:8], "big") + 0.5) / 2**64

    def ok(self, shared_key: tuple, model_key: tuple, p: float) -> bool:
        # Gaussian copula: shared query difficulty plus a model-specific part.
        z = RHO * _N.inv_cdf(self.u(*shared_key)) + (1 - RHO**2) ** 0.5 * _N.inv_cdf(self.u(*model_key))
        return _N.cdf(z) < p


class ToyPipeline:
    """A toy pipeline with its queries and the ground-truth agent to blame for a failed trace."""

    def __init__(self, pipeline: Pipeline, queries: list[Query], culprit: Callable[[Trace], str]):
        self.pipeline = pipeline
        self.queries = queries
        self.culprit = culprit


# --- toy4 ---------------------------------------------------------------------------------------
P_A = {"S": 0.88, "M": 0.94, "L": 0.97}
P_B = {"S": 0.45, "M": 0.70, "L": 0.90}            # chance of a good plan
P_C = {"S": {True: 0.55, False: 0.45},              # C's success given (plan good?)
       "M": {True: 0.70, False: 0.60},
       "L": {True: 0.95, False: 0.62}}
P_D = {"S": 0.93, "M": 0.96, "L": 0.98}


def toy4(seed: int = 0, n_queries: int = 100) -> ToyPipeline:
    d = _Draws(seed)

    def ok(q, agent, model, p):
        return d.ok((q, agent, ""), (q, agent, model, ""), p)

    def call(agent: Agent, model: Model, query: Query, inputs) -> str:
        q, m = query.input, model.name
        inp = inputs[agent.inputs[0]] if agent.inputs else "q"
        if agent.name == "A":
            return "A:ok" if ok(q, "A", m, P_A[m]) else f"A:err:{m}"
        if agent.name == "B":
            good = inp == "A:ok" and ok(q, "B", m, P_B[m])
            return f"B:{m}:{'good' if good else 'bad'}:[{inp}]"      # free text, never identical
        if agent.name == "C":
            good = ":good:" in inp
            c_ok = "[A:ok]" in inp and ok(q, "C", m, P_C[m][good])
            return "C:ok" if c_ok else f"C:err:{m}:[{inp}]"
        d_ok = inp == "C:ok" and ok(q, "D", m, P_D[m])
        return "D:ok" if d_ok else f"D:err:{m}:[{inp}]"

    def culprit(t: Trace) -> str:
        a, b, c = t.outputs["A"], t.outputs["B"], t.outputs["C"]
        if a != "A:ok":
            return "A"
        if c != "C:ok":
            return "B" if ":bad:" in b else "C"
        return "D"

    agents = [Agent("A", "Extracts the data from the question."),
              Agent("B", "Writes a plan for the calculation (free text)."),
              Agent("C", "Carries out the plan and computes the number."),
              Agent("D", "Formats the final answer.")]
    pipe = Pipeline.chain(agents, MODELS, call, lambda q, out: out == "D:ok",
                          description="A question-answering chain: extract, plan, compute, format.",
                          version=f"toy4-{seed}")
    return ToyPipeline(pipe, [Query(str(q), q) for q in range(n_queries)], culprit)


# --- chain8 -------------------------------------------------------------------------------------
# (name, kind, p): kind "S" structured or "F" free text.
# structured p[model] = chance of being right, or (if previous was good, if bad) after a free-text agent
# free text p[model] = chance of a good output
SPECS8 = [
    ("Parse",   "S", {"S": .92, "M": .96, "L": .98}),
    ("Plan",    "F", {"S": .50, "M": .72, "L": .90}),
    ("Solve",   "S", {"S": (.60, .50), "M": (.75, .62), "L": (.95, .65)}),
    ("Extract", "S", {"S": .95, "M": .97, "L": .99}),
    ("Critique", "F", {"S": .45, "M": .70, "L": .90}),
    ("Verify",  "S", {"S": (.97, .88), "M": (.98, .90), "L": (.995, .93)}),
    ("Explain", "F", {"S": .80, "M": .90, "L": .95}),
    ("Format",  "S", {"S": (.97, .90), "M": (.98, .93), "L": (.99, .95)}),
]


def chain(specs: Sequence[tuple], seed: int = 0, n_queries: int = 100) -> ToyPipeline:
    d = _Draws(seed)
    names = [s[0] for s in specs]
    last = len(specs) - 1

    def h(s: str) -> str:
        return hashlib.md5(s.encode()).hexdigest()[:8]

    def status(i: int, inp: str):
        """(data ok?, previous free-text quality or None)"""
        if i == 0:
            return True, None
        if specs[i - 1][1] == "S":
            return inp == f"{i-1}:ok", None
        _, _, flag, st, _ = inp.split(":", 4)
        return st == "ok", flag == "good"

    def call(agent: Agent, model: Model, query: Query, inputs) -> str:
        q, m = query.input, model.name
        i = names.index(agent.name)
        inp = inputs[agent.inputs[0]] if agent.inputs else "q"
        _, kind, p = specs[i]
        data_ok, prev_good = status(i, inp)
        if kind == "F":
            good = data_ok and d.ok((q, i), (q, i, m), p[m])
            return f"{i}:{m}:{'good' if good else 'bad'}:{'ok' if data_ok else 'bad'}:{h(inp)}"
        pp = p[m] if prev_good is None else p[m][0 if prev_good else 1]
        ok = data_ok and d.ok((q, i), (q, i, m), pp)
        return f"{i}:ok" if ok else f"{i}:err:{m}:{h(inp)}"

    def culprit(t: Trace) -> str:
        outs = [t.outputs[a] for a in names]
        for i, out in enumerate(outs):
            if specs[i][1] == "S" and out != f"{i}:ok":
                if i > 0 and specs[i - 1][1] == "F" and ":bad:" in outs[i - 1]:
                    return names[i - 1]
                return names[i]
        return names[-1]

    agents = [Agent(n, "Free-text step." if k == "F" else "Structured step.") for n, k, _ in specs]
    pipe = Pipeline.chain(agents, MODELS, call, lambda q, out: out == f"{last}:ok",
                          version=f"chain{len(specs)}-{seed}")
    return ToyPipeline(pipe, [Query(str(q), q) for q in range(n_queries)], culprit)


def chain8(seed: int = 0, n_queries: int = 100) -> ToyPipeline:
    return chain(SPECS8, seed, n_queries)


# --- simulated LLM ------------------------------------------------------------------------------
class SimulatedBlameEstimator:
    """Stands in for the LLM in experiments. The first estimate is `prior`. Each reading looks at
    up to n_traces failed traces of the current configuration and names the agent to blame in
    each: the right one with probability `accuracy` (53.5%, the best agent-level score in the
    Who&When study), otherwise a random other agent. The new share is a blend of the old share
    and the share of blame.

    read_start_traces=True also blends one reading into the first estimate, as the reworked
    design does; False gives the prior alone (the original design)."""

    def __init__(self, prior: dict[str, float], culprit: Callable[[Trace], str], *, accuracy: float = 0.535,
                 n_traces: int = 20, weight: float = 0.3, read_start_traces: bool = True,
                 groups: Sequence[Sequence[str]] = (), seed: int = 0):
        self.prior = dict(prior)
        self.culprit = culprit
        self.accuracy = accuracy
        self.n_traces = n_traces
        self.weight = weight
        self.read_start_traces = read_start_traces
        self.groups = [tuple(g) for g in groups]
        self.rng = random.Random(seed)

    def initial(self, ctx: EstimateContext) -> LoadEstimate:
        est = LoadEstimate(dict(self.prior), list(self.groups), "prior")
        return self.update(ctx, est) if self.read_start_traces else est

    def update(self, ctx: EstimateContext, current: LoadEstimate) -> LoadEstimate:
        names = ctx.pipeline.names
        failed = ctx.failed
        sample = self.rng.sample(failed, min(self.n_traces, len(failed)))
        if not sample:
            return current
        blame = dict.fromkeys(names, 0)
        for t in sample:
            true = self.culprit(t)
            named = true if self.rng.random() < self.accuracy else self.rng.choice([a for a in names if a != true])
            blame[named] += 1
        w = self.weight
        shares = {a: (1 - w) * current.shares[a] + w * 100 * blame[a] / len(sample) for a in names}
        return LoadEstimate(shares, current.groups, f"blame in {len(sample)} failed traces")
