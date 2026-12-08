"""Answer operator questions from the selected dataset's saved results."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from logpulse.agents.advisor import tools
from logpulse.agents.advisor.citations import extract_citations, validate_answer
from logpulse.agents.advisor.prompts import QA_SYSTEM
from logpulse.agents.advisor.recommend import minutes_range
from logpulse.agents.advisor.router import route_question
from logpulse.agents.advisor.safety import COMMAND_SYNTAX_PATTERNS, SECRET_PATTERNS, sanitize_recommendation
from logpulse.contracts import AdvisorAnswer, AgentName, EvidenceRef, PipelineState, RouteDecision, Verdict
from logpulse.graph.state import initial_state
from logpulse.llm.client import active_llm_mode, complete_text
from logpulse.llm.redact import redact_text

_COMPONENT = re.compile(r"\b(?:R\d+|nova-[a-z0-9_-]+)\b", re.IGNORECASE)
_DISMISSALS = re.compile(r"\b(?:false alarms?|dismiss\w*|noise)\b", re.IGNORECASE)
_ACTIONS = re.compile(r"\b(?:what next|what should|actions?|recommend\w*|mitigat\w*|fix)\b", re.IGNORECASE)
_NEXT = re.compile(r"\b(?:next|soon|upcoming)\b|\bwhat (?:will|is going to) fail\b|\bwhich\b.*\bfail",
                   re.IGNORECASE)
_INSUFFICIENT = "I don't have enough evidence to answer."
MAX_CITATIONS = 2       # per fact: enough to check the claim, short enough to read aloud
TOP_RISKS = 3           # "what will fail next?" lists this many components


def _num(value: float) -> str:
    """155 not 155.0, 51.5 not 51.4595: enough precision to compare observed with expected."""
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


def plan_question(state: PipelineState) -> dict:
    route = route_question(state["question"] or "")
    return {
        "context": {"agents": route.agents, "reason": route.reason},
        "route_log": [RouteDecision(at_node="advisor_plan", next_node="advisor_gather", reason=route.reason)],
    }


def gather_context(state: PipelineState) -> dict:
    context = state["context"]
    agents = set(context["agents"])
    dataset, source = state["dataset"], state["source"]
    question = state["question"] or ""
    components = {match.lower() for match in _COMPONENT.findall(question)}
    dismissals = bool(_DISMISSALS.search(question))
    include_actions = bool(_ACTIONS.search(question)) or AgentName.ORACLE in agents
    facts: list[str] = []
    known_ids: set[str] = set()

    def matches(*names: str) -> bool:
        return not components or any(name.lower() in components for name in names)

    def add(label: str, text: str, refs: list[EvidenceRef]) -> bool:
        citations: list[str] = []
        for ref in refs:
            token = f"[{ref.event_id}]"
            if (ref.event_id.startswith(f"{dataset}:") and extract_citations(token) == [ref.event_id]
                    and token not in citations):
                citations.append(token)
                known_ids.add(ref.event_id)
                if len(citations) == MAX_CITATIONS:
                    break
        if not citations:
            return False
        fact = redact_text(" ".join(text.split())).rstrip(".!?")
        facts.append(f"{label}: {fact} {' '.join(dict.fromkeys(citations))}.")
        return True

    predictions = tools.get_predictions(dataset, source) if include_actions else []
    incidents = tools.get_incidents(dataset, source) if include_actions else []
    anomalies = tools.get_anomalies(dataset, source) if agents else []
    trials = tools.get_trials(dataset, source) if agents & {AgentName.SKEPTIC, AgentName.ORACLE} else []
    if AgentName.ORACLE in agents:
        health = {row.prediction_id: row for row in tools.get_health(dataset, source) if row.prediction_id}
        wants_list = not components and bool(_NEXT.search(question))
        shown_risks: set[str] = set()
        for item in sorted(predictions, key=lambda row: -row.risk_score):
            if not matches(item.component) or item.component in shown_risks:
                continue
            detail = f"{item.component} has an estimated risk of {item.risk_score:.0%} ({item.risk_level.value})"
            if item.ttf_lower_minutes is not None and item.ttf_upper_minutes is not None:
                detail += (f", with an estimated time to failure of "
                           f"{minutes_range(item.ttf_lower_minutes, item.ttf_upper_minutes)} minutes")
            tile = health.get(item.prediction_id)
            if tile and tile.component == item.component:
                detail += f", and is marked {tile.status.replace('_', ' ')}"
            if add("Risk", detail, item.evidence):
                shown_risks.add(item.component)
                if not wants_list or len(shown_risks) == TOP_RISKS:
                    break

        candidates = []
        for incident in incidents:
            root = next((root for root in sorted(incident.root_causes, key=lambda row: -row.score)
                         if matches(root.component, *incident.components) and root.evidence), None)
            if root:
                candidates.append((incident, root))
        if candidates:
            # strongest root cause first; among equals, the most recent incident
            incident, root = max(candidates, key=lambda pair: (pair[1].score, pair[0].start))
            size = len(incident.components)
            named = next((name for name in incident.components
                          if name.lower() in components and name.lower() != root.component.lower()), None)
            if named and root.component.lower() not in components:
                why = (f"{named} is one of {size} components in an incident whose likely cause, "
                       f"as ranked by Oracle, is {root.component} (score {root.score:.2f})")
            else:
                why = f"Oracle ranked {root.component} as a likely cause (score {root.score:.2f})"
                if size > 1:
                    why += f" of an incident spanning {size} components"
            add("Why", why, root.evidence)
            traced = list(dict.fromkeys((edge.source, edge.target) for edge in incident.edges
                                        if edge.method == "request_trace"))[:3]
            if traced:
                by_component = {cause.component: cause.evidence for cause in incident.root_causes}
                refs = [ref for pair in traced for name in pair for ref in by_component.get(name, [])[:1]]
                path = "; ".join(f"{src} to {dst}" for src, dst in traced)
                add("How it spread", f"requests were traced from {path}", refs or root.evidence)

    if AgentName.SKEPTIC in agents:
        by_id = {item.anomaly_id: item for item in anomalies}
        verdicts_shown: set[str] = set()
        for trial in trials:
            item = by_id.get(trial.anomaly_id)
            names = ([item.component] if item else []) + [ref.component for ref in trial.evidence]
            if not matches(*names) or (dismissals and trial.verdict != Verdict.DISMISSED):
                continue
            description = f"{item.component} {item.detector.value.replace('_', ' ')}" if item else trial.anomaly_id
            verdict = f"Skeptic marked {description} as {trial.verdict.value.replace('_', ' ').lower()}"
            if verdict in verdicts_shown:       # one line per distinct verdict, not one per window
                continue
            if add("Verdict", verdict, trial.evidence or (item.evidence if item else [])):
                verdicts_shown.add(verdict)
                if len(verdicts_shown) == 3:
                    break

    if agents & {AgentName.SENTINEL, AgentName.ORACLE} and not dismissals:
        trial_by_id = {trial.anomaly_id: trial.verdict for trial in trials}
        ordered = sorted(anomalies, key=lambda item: (trial_by_id.get(item.anomaly_id) != Verdict.CONFIRMED,
                                                       -item.score))
        for item in ordered:
            if AgentName.SENTINEL not in agents and trial_by_id.get(item.anomaly_id) != Verdict.CONFIRMED:
                continue
            if matches(item.component) and add(
                "Why", f"Sentinel flagged {item.component} for {item.detector.value.replace('_', ' ')} "
                f"(observed {_num(item.observed)}, expected {_num(item.expected)})", item.evidence,
            ):
                break

    recommendations = []
    if include_actions:
        targets = {item.prediction_id: [item.component] for item in predictions}
        targets.update({item.incident_id: item.components for item in incidents})
        titles: set[str] = set()
        for item in tools.get_recommendations(dataset, source):
            safe = sanitize_recommendation(item)
            names = targets.get(safe.target_id, [ref.component for ref in safe.evidence])
            if not matches(*names) or not safe.steps or safe.title in titles:
                continue
            step = safe.steps[0].strip().rstrip(".")
            action = step if safe.blocked else f"{safe.title}: {step[:1].lower()}{step[1:]}"
            if add("What next", action, safe.evidence):
                titles.add(safe.title)
                recommendations.append(safe)
                if len(recommendations) == 2:
                    break

    return {"context": {**context, "facts": facts, "known_ids": sorted(known_ids),
                        "recommendations": recommendations}}


def compose_answer(state: PipelineState) -> dict:
    context = state["context"]
    facts = context["facts"]
    known_ids = set(context["known_ids"])
    answer, cited, removed = "", [], 0
    source = "deterministic"
    if facts:
        prompt = f"Question: {state['question']}\nFacts:\n" + "\n".join(facts)
        generated = complete_text(prompt, system=QA_SYSTEM)
        if generated:
            answer, cited, removed = validate_answer(generated, known_ids)
            if any(pattern.search(answer) for pattern in (*COMMAND_SYNTAX_PATTERNS, *SECRET_PATTERNS)):
                cited = []
            if cited:
                source = "recorded" if active_llm_mode() == "recorded" else "live"
        if not cited:
            answer, cited, _ = validate_answer("\n".join(facts), known_ids)
            source = "deterministic"
    return {"answer": AdvisorAnswer(
        question=state["question"] or "", answer=redact_text(answer) if cited else _INSUFFICIENT,
        agents_consulted=context["agents"], cited_event_ids=cited,
        recommendations=context["recommendations"], unsupported_claims_removed=removed,
        answer_source=source,
    )}


def answer_question(question: str, dataset: str, source: str) -> AdvisorAnswer:
    from logpulse.graph.builder import build_qa_graph

    now = datetime.now(timezone.utc)
    state = initial_state(dataset, source, now - timedelta(minutes=1), now, mode="qa", question=question)
    return build_qa_graph().invoke(state)["answer"]
