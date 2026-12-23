"""External evidence and the Research draft submitted for independent review."""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import chain

from tragent.research.agent.models import ResearchDraft, ResearchOutcome, ToolObservation
from tragent.research.agent.workspace import CriticRound, ResearchWorkspace

# Retrieved evidence IDs are the first 24 hex digits of a SHA-256 digest.
_EVIDENCE_ID = re.compile(r"\b[0-9a-f]{24}\b")


def search_market_context(workspace: ResearchWorkspace, **queries: str) -> ToolObservation:
    """Search every source open to the user by the query for its kind."""

    goal = workspace.goal
    found = workspace.context.retriever.search(goal.symbol, goal.end_date, queries)
    # A source that failed is a gap in the evidence, not the end of the study.
    coverage = ", ".join(
        f"{source} {'failed' if results is None else len(results)}"
        for source, results in found.items()
    )
    return ToolObservation.success(
        f"Found by source: {coverage}.",
        evidence=tuple(chain.from_iterable(results or () for results in found.values())),
    )


def submit_research_draft(
    workspace: ResearchWorkspace,
    *,
    outcome: ResearchOutcome,
    conclusion: str,
    limitations: Sequence[str],
    market_context_summary: str,
) -> ToolObservation:
    """Submit one frozen Research draft for independent Critic review."""

    locked = workspace.locked_fingerprint
    if outcome == "selected":
        test = workspace.walk_forward.metrics
        if test.total_return <= test.asset_buy_and_hold_return:
            return ToolObservation.rejected(
                "The walk-forward did not beat holding the symbol over its bars."
            )
        limit = workspace.goal.max_drawdown_limit
        training = workspace.candidate(locked).training.metrics
        if limit is not None and min(training.max_drawdown, test.max_drawdown) < -limit:
            return ToolObservation.rejected(
                "The locked candidate's training or the walk-forward exceeds the drawdown limit."
            )
    # The draft cites exactly the evidence its summary names, so the Critic reviews what it reads.
    cited = tuple(dict.fromkeys(_EVIDENCE_ID.findall(market_context_summary)))
    unknown = set(cited) - workspace.retrieved_evidence.keys()
    if unknown:
        return ToolObservation.rejected(
            "The market-context summary names evidence that was not retrieved: "
            + ", ".join(sorted(unknown))
        )
    workspace.critic_rounds.append(
        CriticRound(
            draft=ResearchDraft(
                outcome=outcome,
                selected_fingerprint=locked,
                conclusion=conclusion,
                limitations=tuple(limitations),
                market_context_summary=market_context_summary,
                cited_evidence_ids=cited,
            )
        )
    )
    workspace.active_agent = "critic"
    return ToolObservation.success(
        "The frozen Research draft was submitted for independent Critic review.",
        identifiers={"outcome": outcome, "fingerprint": locked},
    )
