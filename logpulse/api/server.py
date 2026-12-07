"""HTTP endpoints for LogPulse monitoring and saved results."""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import AwareDatetime, BaseModel, Field, field_validator, model_validator

from logpulse.agents.advisor import tools
from logpulse.agents.advisor.router import QuestionRoute, route_question
from logpulse.config import output_path
from logpulse.contracts import (
    Anomaly, CorrelatedIncident, EarlyWarning, Prediction, Recommendation,
    RouteDecision, TrialResult, Verdict,
)
from logpulse.graph.run import run_monitoring
from logpulse.io import load_json, load_models

Dataset = Literal["bgl", "openstack"]
Source = Literal["sample", "full"]

app = FastAPI(title="LogPulse")


class RunRequest(BaseModel):
    source: Source = "sample"
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None

    @model_validator(mode="after")
    def check_window(self) -> RunRequest:
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError("start must precede end")
        return self


class RunSummary(BaseModel):
    anomalies: int
    trials: int
    confirmed: int
    needs_evidence: int
    incidents: int
    predictions: int
    recommendations: int
    route_decisions: int


class AskRequest(BaseModel):
    source: Source = "sample"
    question: str = Field(min_length=1)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value):
        return value.strip() if isinstance(value, str) else value


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/{dataset}/profile")
def profile(dataset: Dataset, source: Source = "full") -> dict:
    try:
        data = load_json(output_path(dataset, source, "profile.json"))
    except FileNotFoundError as exc:
        raise HTTPException(404, "Dataset profile has not been generated.") from exc
    if not isinstance(data, dict):
        raise HTTPException(500, "Dataset profile must be a JSON object.")
    return data


@app.get("/api/{dataset}/anomalies")
def anomalies(dataset: Dataset, source: Source = "sample", component: str | None = None) -> list[Anomaly]:
    return tools.get_anomalies(dataset, source, component)


@app.get("/api/{dataset}/early_warnings")
def early_warnings(dataset: Dataset, source: Source = "sample") -> list[EarlyWarning]:
    return tools.get_early_warnings(dataset, source)


@app.get("/api/{dataset}/trials")
def trials(dataset: Dataset, source: Source = "sample", verdict: Verdict | None = None) -> list[TrialResult]:
    return tools.get_trials(dataset, source, verdict)


@app.get("/api/{dataset}/incidents")
def incidents(dataset: Dataset, source: Source = "sample") -> list[CorrelatedIncident]:
    return tools.get_incidents(dataset, source)


@app.get("/api/{dataset}/predictions")
def predictions(dataset: Dataset, source: Source = "sample") -> list[Prediction]:
    return tools.get_predictions(dataset, source)


@app.get("/api/{dataset}/recommendations")
def recommendations(dataset: Dataset, source: Source = "sample") -> list[Recommendation]:
    return load_models(output_path(dataset, source, "recommendations.json"), Recommendation)


@app.get("/api/{dataset}/route_log")
def route_log(dataset: Dataset, source: Source = "sample") -> list[RouteDecision]:
    return load_models(output_path(dataset, source, "route_log.json"), RouteDecision)


@app.post("/api/{dataset}/run")
def monitor(dataset: Dataset, request: RunRequest) -> RunSummary:
    try:
        state = run_monitoring(dataset, request.source, request.start, request.end)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Required monitoring data has not been generated.") from exc
    # Graph state is initialized with all result collections, even on an empty run.
    return RunSummary(
        anomalies=len(state["anomalies"]),
        trials=len(state["trials"]),
        confirmed=len(state["confirmed"]),
        needs_evidence=len(state["needs_evidence"]),
        incidents=len(state["incidents"]),
        predictions=len(state["predictions"]),
        recommendations=len(state["recommendations"]),
        route_decisions=len(state["route_log"]),
    )


@app.post("/api/{dataset}/ask")
def ask(dataset: Dataset, request: AskRequest) -> QuestionRoute:
    return route_question(request.question)
