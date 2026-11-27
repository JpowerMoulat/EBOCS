"""The pipeline Ebocs optimises: its agents, the models they can use, how to call an agent
and how to score a final answer.

A configuration assigns one model to every agent. It is stored as a tuple of model names in the
order of `Pipeline.agents`, so it can be used as a dictionary key."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence, Union

Config = tuple[str, ...]


@dataclass(frozen=True)
class Model:
    """A model an agent can use. `price` is the price of one call in any unit (dollars, or relative
    prices such as 1, 4 and 15). An upgrade moves an agent to the next more expensive model."""
    name: str
    price: float
    description: str = ""          # shown to the LLM that estimates the load


@dataclass(frozen=True)
class Agent:
    """One step of the pipeline.

    inputs: the upstream agents whose outputs this agent reads. An agent with no inputs reads only
            the query. Agents must be listed after every agent they read from.
    models: this agent's candidate models, cheapest first. None means every model in the pool."""
    name: str
    description: str = ""
    inputs: tuple[str, ...] = ()
    models: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Query:
    """A training query. `id` must be unique and stable, because the cache is keyed by it."""
    id: str
    input: Any = None
    expected: Any = None


@dataclass
class CallResult:
    """What an agent call may return instead of a plain string, when the real price or latency of
    the call is known (for example from token counts). Missing values fall back to `Model.price`
    and the measured wall-clock time."""
    output: str
    cost: float | None = None
    latency: float | None = None


AgentCall = Callable[[Agent, Model, Query, Mapping[str, str]], Union[str, CallResult]]
Score = Callable[[Query, str], bool]
Normalize = Callable[[Agent, str], str]
Valid = Callable[[Agent, str], bool]


class Pipeline:
    """Everything Ebocs needs to know about the system it optimises.

    call(agent, model, query, inputs) runs one agent with one model and returns its output. `inputs`
    maps the names in `agent.inputs` to their outputs for this query. Calls should be repeatable
    (temperature 0), because the cache keeps the first output it sees.

    score(query, final_output) says whether the pipeline's answer is right.

    normalize(agent, output), if given, is applied to every output before it is stored and passed
    on, for example to parse and re-serialise JSON so that equal answers compare equal.

    valid(agent, output), if given, says whether an output is usable (for example, that it parses).
    A broken output is never stored, so it is not replayed. The agent is called again, up to
    `max_attempts` calls in all; if every attempt is broken, the last output is used for this run
    only.

    version goes into every cache key: change it when prompts or agent code change."""

    def __init__(self, agents: Sequence[Agent], models: Sequence[Model], call: AgentCall, score: Score, *,
                 output_agent: str | None = None, description: str = "",
                 normalize: Normalize | None = None, valid: Valid | None = None, max_attempts: int = 2,
                 version: str = "1"):
        self.agents = list(agents)
        self.models = {m.name: m for m in models}
        self.call = call
        self.score = score
        self.normalize = normalize
        self.valid = valid
        self.max_attempts = max_attempts
        self.description = description
        self.version = version
        self.names = [a.name for a in self.agents]
        self.output_agent = output_agent or self.names[-1]
        self._index = {name: i for i, name in enumerate(self.names)}
        self._candidates = {}
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if len(self._index) != len(self.agents):
            raise ValueError("agent names must be unique")
        if self.output_agent not in self._index:
            raise ValueError(f"unknown output agent {self.output_agent!r}")
        for i, agent in enumerate(self.agents):
            for src in agent.inputs:
                if self._index.get(src, i) >= i:
                    raise ValueError(f"{agent.name} reads {src!r}, which must be an earlier agent")
            names = agent.models if agent.models is not None else sorted(self.models, key=lambda n: self.models[n].price)
            unknown = [n for n in names if n not in self.models]
            if unknown or not names:
                raise ValueError(f"{agent.name}: unknown or missing models {unknown}")
            self._candidates[agent.name] = tuple(names)

    @classmethod
    def chain(cls, agents: Sequence[Agent], models: Sequence[Model], call: AgentCall, score: Score, **kw) -> "Pipeline":
        """A pipeline where every agent reads the output of the agent before it."""
        wired = [Agent(a.name, a.description, (agents[i - 1].name,) if i else (), a.models) for i, a in enumerate(agents)]
        return cls(wired, models, call, score, **kw)

    # --- models and configurations -------------------------------------------------------------
    def index(self, agent: str) -> int:
        return self._index[agent]

    def candidates(self, agent: str) -> tuple[str, ...]:
        """The agent's models, cheapest first."""
        return self._candidates[agent]

    def model(self, name: str) -> Model:
        return self.models[name]

    def cheapest(self) -> Config:
        return tuple(self._candidates[name][0] for name in self.names)

    def make_config(self, mapping: Mapping[str, str], base: Config | None = None) -> Config:
        """A configuration from {agent: model}; agents not named keep their model in `base`
        (default: the cheapest configuration)."""
        cfg = list(base or self.cheapest())
        for agent, model in mapping.items():
            if model not in self._candidates[agent]:
                raise ValueError(f"{model!r} is not a candidate model for {agent}")
            cfg[self._index[agent]] = model
        return tuple(cfg)

    def as_dict(self, config: Config) -> dict[str, str]:
        return dict(zip(self.names, config))

    def next_model(self, config: Config, agent: str) -> str | None:
        """The model one step up from the agent's current one, or None at the top."""
        cands = self._candidates[agent]
        k = cands.index(config[self._index[agent]])
        return cands[k + 1] if k + 1 < len(cands) else None

    def list_price(self, config: Config) -> float:
        """Sum of the models' list prices: the cost of one query if every agent runs once."""
        return sum(self.models[m].price for m in config)

    def format_config(self, config: Config) -> str:
        return ", ".join(config)

    def describe(self) -> str:
        """Plain-text description of the pipeline for the LLM that estimates the load."""
        lines = []
        if self.description:
            lines += [self.description, ""]
        lines.append("Agents, in the order they run:")
        for a in self.agents:
            src = ", ".join(a.inputs) if a.inputs else "the query"
            lines.append(f"- {a.name}: {a.description or '(no description)'} Reads: {src}.")
        lines.append(f"The final answer is {self.output_agent}'s output.")
        lines += ["", "Models, cheapest first (price per call):"]
        for m in sorted(self.models.values(), key=lambda m: m.price):
            lines.append(f"- {m.name}: {m.price:g}" + (f". {m.description}" if m.description else ""))
        own = [a for a in self.agents if a.models is not None]
        for a in own:
            lines.append(f"{a.name} can only use: {', '.join(a.models)}.")
        return "\n".join(lines)
