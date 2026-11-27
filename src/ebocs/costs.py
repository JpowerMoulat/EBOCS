"""What each agent really costs on each model, measured as the search runs and kept between runs.

A combination that has run has its measured cost. One that has not is estimated from the agent's
cost on its starting model and the model's multiple: how far the model runs above its list price on
the agents that have used it, compared with their starting models."""
from __future__ import annotations

import hashlib
import json
from typing import Mapping, Sequence

from .cache import CallCache
from .pipeline import Pipeline
from .runner import Trace

CLOSE_COSTS = 1.2  # a model only moves ahead of another if it is more than this many times cheaper, because a few queries cannot rank closer costs


class CostBook:
    def __init__(self, pipeline: Pipeline, start: Mapping[str, str], cache: CallCache | None = None):
        self.pipeline = pipeline
        self.start = start        # agent -> the model it started on
        self.cache = cache
        self.key = _costs_key(pipeline)
        stored = cache.get_costs(self.key) if cache is not None else None
        self.seen: dict[tuple[str, str], list[float]] = {(a, m): list(v) for a, models in json.loads(stored or "{}").items() for m, v in models.items()}  # (agent, model) -> [total cost, calls]

    def add(self, agent: str, model: str, cost: float) -> None:
        total = self.seen.setdefault((agent, model), [0.0, 0])
        total[0] += cost
        total[1] += 1

    def add_traces(self, traces: Sequence[Trace]) -> None:
        for t in traces:
            for agent, model in zip(self.pipeline.names, t.config):
                self.add(agent, model, t.agent_costs[agent])

    def save(self) -> None:  # Keeps the costs for later runs of this pipeline version
        if self.cache is None:
            return
        data: dict[str, dict[str, list[float]]] = {}
        for (agent, model), total in self.seen.items():
            data.setdefault(agent, {})[model] = total
        self.cache.put_costs(self.key, json.dumps(data))

    def measured(self, agent: str, model: str) -> float | None:
        total = self.seen.get((agent, model))
        return total[0] / total[1] if total else None

    def _at_list(self, agent: str, model: str) -> float:  # What the agent would cost on the model if the model ran at its list price compared with the agent's starting model
        price = self.pipeline.model
        return self.measured(agent, self.start[agent]) * price(model).price / price(self.start[agent]).price

    def _evidence(self, model: str) -> list[str]:  # The agents with a measured cost on this model and on their starting model
        return [a for a in self.pipeline.names if self.start[a] != model and self.measured(a, model) is not None and self.measured(a, self.start[a]) is not None]

    def has_multiple(self, model: str) -> bool:
        return bool(self._evidence(model))

    def multiple(self, model: str) -> float:  # 1 means the model runs as its list price predicts; 1 too when nothing has been measured
        agents = self._evidence(model)
        expected = sum(self._at_list(a, model) for a in agents)
        return sum(self.measured(a, model) for a in agents) / expected if expected > 0 else 1.0

    def expected(self, agent: str, model: str) -> float:  # The measured cost of one call, or else the estimate
        cost = self.measured(agent, model)
        return cost if cost is not None else self._at_list(agent, model) * self.multiple(model)

    def rank(self, agent: str) -> tuple[str, ...]:  # The agent's models in the order to try them: the starting model and those below it stay in place, and the ones above move only when clearly cheaper
        models = list(self.pipeline.candidates(agent))
        first = models.index(self.start[agent]) + 1
        moved = True
        while moved:
            moved = False
            for i in range(first, len(models) - 1):
                if self.expected(agent, models[i]) > CLOSE_COSTS * self.expected(agent, models[i + 1]):
                    models[i], models[i + 1] = models[i + 1], models[i]
                    moved = True
        return tuple(models)

    def config_price(self, config: Sequence[str]) -> float:  # For max_config_price: unmeasured combinations count at list price, so a high estimate cannot rule a configuration out
        total = 0.0
        for agent, model in zip(self.pipeline.names, config):
            cost = self.measured(agent, model)
            total += cost if cost is not None else self.pipeline.model(model).price
        return total


def _costs_key(pipeline: Pipeline) -> str:  # Changes with the pipeline's version and agents; the model pool is left out on purpose, so adding a model keeps the costs of the others
    payload = json.dumps([pipeline.version, pipeline.names], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()
