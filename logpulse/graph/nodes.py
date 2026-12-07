"""Bind implemented agents, using stubs only when their modules are absent."""
from importlib import import_module

from logpulse.graph import stubs


def _agent(module: str, name: str, fallback):
    try:
        implementation = import_module(f"logpulse.agents.{module}")
    except ModuleNotFoundError as exc:
        if exc.name != f"logpulse.agents.{module}":
            raise
        return fallback
    return getattr(implementation, name)


run_sentinel = _agent("sentinel.agent", "run_sentinel", stubs.stub_run_sentinel)
run_skeptic = _agent("skeptic.agent", "run_skeptic", stubs.stub_run_skeptic)
run_oracle = _agent("oracle.agent", "run_oracle", stubs.stub_run_oracle)
advisor_route = _agent("advisor.router", "decide_after_skeptic", stubs.stub_advisor_route)
route_after_skeptic = _agent("advisor.router", "route_after_skeptic", stubs.stub_route_after_skeptic)
advisor_recommend = stubs.stub_advisor_recommend
