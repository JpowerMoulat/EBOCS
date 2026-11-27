"""Ebocs: choose a model per agent by climbing a staircase of configurations from the
cheapest one, one measured upgrade at a time, in the order an LLM's load estimate suggests."""
from ._version import VERSION

__version__ = VERSION
from .bounds import checkpoints, decide, gain_and_bound
from .cache import CallCache
from .estimate import EstimateContext, FixedEstimate, LLMLoadEstimator, LoadEstimate, LoadEstimator
from .pipeline import Agent, CallResult, Config, Model, Pipeline, Query
from .progress import ProgressBar
from .records import SearchResult, StaircasePoint, TestRecord
from .runner import Progress, Runner, Trace
from .search import Settings, search

__all__ = [
    "Agent", "CallCache", "CallResult", "Config", "EstimateContext", "FixedEstimate", "LLMLoadEstimator",
    "LoadEstimate", "LoadEstimator", "Model", "Pipeline", "Progress", "ProgressBar", "Query", "Runner", "SearchResult", "Settings",
    "StaircasePoint", "TestRecord", "Trace", "VERSION", "checkpoints", "decide", "gain_and_bound", "search",
]
