"""Template: run Ebocs on your own pipeline. Fill in the three marked places.

The search only needs to be able to run one agent with one model on one query, and to score the
final answer. How the agent works inside (a LangGraph node, a prompt template, tool calls) does
not matter, as long as the same inputs give the same output (temperature 0)."""
import json

from ebocs import Agent, CallCache, CallResult, LLMLoadEstimator, Model, Pipeline, Query, Settings, search
from ebocs.adapters import anthropic_llm

# 1. The model pool, with the price of one call (or return the real cost per call, see below).
MODELS = [
    Model("small", 1, "fast and cheap"),
    Model("medium", 4),
    Model("large", 15, "strongest"),
]

# 2. The agents, in the order they run. `inputs` names the agents whose outputs each one reads;
#    Pipeline.chain wires a straight chain for you. The descriptions are what the LLM reads.
AGENTS = [
    Agent("extract", "Pulls the numbers and units out of the question."),
    Agent("plan", "Writes the steps of the calculation.", inputs=("extract",)),
    Agent("solve", "Follows the plan and computes the result.", inputs=("extract", "plan")),
    Agent("answer", "Writes the final answer in the required format.", inputs=("solve",)),
]


def run_agent(agent: Agent, model: Model, query: Query, inputs: dict[str, str]):
    """3. Run one agent. `inputs` maps agent.inputs to their outputs for this query.
    Return the output as a string, or CallResult(output, cost=..., latency=...) when you know the
    real cost (for example from token counts)."""
    raise NotImplementedError("call your agent here, for example your LangGraph node with this model")


def is_correct(query: Query, final_output: str) -> bool:
    return final_output.strip() == str(query.expected).strip()


def valid(agent: Agent, output: str) -> bool:
    """Optional: say which outputs are broken. They are not stored, and the agent is called again."""
    return output.strip() != ""


def normalize(agent: Agent, output: str) -> str:
    """Optional: make equal answers identical, so the cache can reuse the agents after them."""
    try:
        return json.dumps(json.loads(output), sort_keys=True)
    except ValueError:
        return output.strip()


if __name__ == "__main__":
    pipeline = Pipeline(AGENTS, MODELS, run_agent, is_correct, normalize=normalize, valid=valid,
                        description="Answers maths word problems.", version="prompts-v1")
    queries = [Query(str(i), q["question"], q["answer"])
               for i, q in enumerate(json.load(open("train.json")))]
    cache = CallCache("calls.sqlite")               # paid calls survive between runs
    result = search(
        pipeline, queries,
        LLMLoadEstimator(anthropic_llm()),          # or FixedEstimate({...}) to skip the LLM
        Settings(min_gain=0.03, max_workers=8),
        cache=cache,
        log=print,
    )
    print(result.summary())
    result.save("result.json")
