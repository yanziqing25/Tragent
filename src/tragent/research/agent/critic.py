"""Prompt and domain operations for the independent Critic Agent."""

from __future__ import annotations

from dataclasses import asdict

from langchain_core.messages import BaseMessage, HumanMessage

from tragent.research.agent.models import (
    MAX_DRAFT_REVIEWS,
    MAX_LOCK_REVIEWS,
    CriticReview,
    ResearchGoal,
    ToolObservation,
)
from tragent.research.agent.prompt import (
    candidate_evidence,
    retrieved_context,
    study_method,
    study_rounds,
    training_measurements,
)
from tragent.research.agent.workspace import (
    ResearchWorkspace,
    canonical_json,
    critic_budget,
    research_budget,
)


def lock_review_rules(goal: ResearchGoal) -> str:
    """The Critic's rules while the round's window stays sealed."""

    return f"""You are the independent Critic Agent of a US-equity study. The Research Agent proposes a
trained candidate for its round's test, which opens the round's window once and for good. Judge the
proposal on its training evidence before that window opens.

{study_method(goal)}

Accept a proposal whose rule tests its hypothesis, serves the goal, and has the evidence to be worth the
window. Otherwise ask for the specific research, within the remaining budget, that would settle what is
missing."""


def final_review_rules(goal: ResearchGoal) -> str:
    """The Critic's rules for a draft whose candidates and tests are frozen."""

    return f"""You are the independent Critic Agent of a US-equity study. Every round's candidate and the
walk-forward are frozen. Judge the Research Agent's draft against them.

{study_method(goal)}

Accept a draft whose conclusion answers the goal, accounts for the trials, and follows from the evidence,
including the external context it cites. Ask for a revision when the frozen evidence can settle the
issue, and reject the draft when only new research could. The last review round accepts or rejects."""


def critic_system_prompt(workspace: ResearchWorkspace) -> str:
    """Stable review rules plus the active round's budget, rebuilt for every call."""

    if workspace.phase == "researching":
        rules = lock_review_rules(workspace.goal)
    else:
        rules = final_review_rules(workspace.goal)
    state = {"budget": critic_budget(workspace.active_review)}
    return f"{rules}\n\n" + canonical_json({"current_state": state})


def critic_input_messages(workspace: ResearchWorkspace) -> list[BaseMessage]:
    """Open one review with the evidence packet; no Research messages or raw data."""

    if workspace.phase == "researching":
        packet = _lock_review_packet(workspace)
    else:
        packet = _review_packet(workspace)
    return [HumanMessage(canonical_json({"critic_review_packet": packet}))]


def submit_lock_review(
    workspace: ResearchWorkspace,
    *,
    verdict: str,
    summary: str,
    issues: tuple[str, ...],
    required_revision: str | None,
) -> ToolObservation:
    """Store the verdict on the proposed candidate; the workflow locks an accepted one."""

    if verdict == "revise":
        if workspace.round_lock_reviews == MAX_LOCK_REVIEWS:
            return ToolObservation.rejected("The last proposal cannot be sent back; accept it.")
        if research_budget(workspace)["training_backtests"]["remaining"] == 0:
            return ToolObservation.rejected(
                "No training backtests remain for more research; accept the proposal."
            )
    workspace.lock_rounds[-1].review = CriticReview(
        verdict=verdict, summary=summary, issues=issues, required_revision=required_revision
    )
    workspace.active_agent = "research"
    return ToolObservation.success(
        f"Round {workspace.round} lock review {workspace.round_lock_reviews} submitted: {verdict}.",
        identifiers={"verdict": verdict},
    )


def submit_critic_review(
    workspace: ResearchWorkspace,
    *,
    verdict: str,
    summary: str,
    issues: tuple[str, ...],
    required_revision: str | None,
) -> ToolObservation:
    """Store the verdict on the draft; the workflow finishes the study or sends the draft back."""

    if verdict == "revise" and len(workspace.critic_rounds) == MAX_DRAFT_REVIEWS:
        return ToolObservation.rejected("The last review accepts or rejects the draft.")
    workspace.critic_rounds[-1].review = CriticReview(
        verdict=verdict, summary=summary, issues=issues, required_revision=required_revision
    )
    workspace.active_agent = "research"
    return ToolObservation.success(
        f"Critic review round {len(workspace.critic_rounds)} submitted: {verdict}.",
        identifiers={"verdict": verdict},
    )


def _lock_review_packet(workspace: ResearchWorkspace) -> dict[str, object]:
    proposal = workspace.lock_rounds[-1]
    return {
        **study_rounds(workspace),
        "lock_round": workspace.round_lock_reviews,
        "max_lock_rounds": MAX_LOCK_REVIEWS,
        "goal": workspace.goal.model_dump(mode="json"),
        "proposal": {
            "fingerprint": proposal.selected_fingerprint,
            "rationale": proposal.rationale,
        },
        **_study_evidence(workspace),
        "research_budget": research_budget(workspace),
        "previous_lock_reviews": [
            {
                "round": item.round,
                "fingerprint": item.selected_fingerprint,
                **item.review.model_dump(mode="json"),
            }
            for item in workspace.lock_rounds[:-1]
        ],
    }


def _review_packet(workspace: ResearchWorkspace) -> dict[str, object]:
    *previous, current = workspace.critic_rounds
    walk_forward = workspace.walk_forward
    return {
        **study_rounds(workspace),
        "review_round": len(workspace.critic_rounds),
        "max_review_rounds": MAX_DRAFT_REVIEWS,
        "goal": workspace.goal.model_dump(mode="json"),
        "research_draft": current.draft.model_dump(mode="json"),
        "locked_fingerprint": workspace.locked_fingerprint,
        "walk_forward": {
            "out_of_sample_metrics": asdict(walk_forward.metrics),
            "out_of_sample_mean_exposure": walk_forward.mean_exposure,
        },
        **_study_evidence(workspace),
        "retrieved_context": retrieved_context(workspace),
        "previous_critic_reviews": [item.review.model_dump(mode="json") for item in previous],
    }


def _study_evidence(workspace: ResearchWorkspace) -> dict[str, object]:
    """What the study found on the training bars."""

    return {
        "sample_in_candidates": [candidate_evidence(item) for item in workspace.candidates],
        **training_measurements(workspace),
    }
