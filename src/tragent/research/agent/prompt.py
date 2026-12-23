"""Stable rules and compact context construction for the Research Agent."""

from __future__ import annotations

from dataclasses import asdict

from langchain_core.messages import BaseMessage, HumanMessage

from tragent.quant import rules
from tragent.quant.models import INTRADAY_RSI_STRATEGIES
from tragent.research.agent.models import ResearchGoal
from tragent.research.agent.workspace import (
    CandidateRecord,
    ResearchWorkspace,
    canonical_json,
    research_budget,
)

_EXECUTION = """A signal on a completed bar sets the whole account's target weight at the next open, and
only the goal's direction is ever traded. A rule holds a side from its entry condition until its exit
condition or the other side's entry, and enters again only once the entry condition has cleared. Every
exit includes a stop on the open position, so a losing trade ends even when no signal does. A long
earns the dividends, and a short pays them and, for each night held, its share of the yearly borrow
fee."""

_DAILY_ROUNDS = """The study trains on the first two fifths of its bars. Each of its three rounds locks
one candidate on training evidence alone, tests it on the next fifth, and adds that window to the
training bars, on which every candidate so far is then measured again. The walk-forward trades every
round's locked candidate on its window, in one account."""

_MINUTE_ROUND = """The study reads the bars of regular sessions. It trains on its training sessions, locks
one candidate, and tests it on the sessions that follow, its walk-forward, in a fresh account. A rule
may hold overnight; a signal on a session's last bar fills at that bar's close instead of the next
open. Results compare with holding the symbol over the same minutes, and have no annualized
figures."""

_EVENTS = """Every backtest holds nothing over the events the goal avoids: from five minutes before
the last close ahead of an earnings release until the release, and from 1:55 p.m. ET on a Fed
decision day to its close. After such an event a rule enters again only on a fresh entry."""

_FIXED_POLICIES = """The fixed 1m policies trade RSI(14) computed anew each session: a long enters as RSI
falls below 30, and a short, its mirror, as RSI rises above 70. They start after 60 bars, wait five
minutes after an exit, open nothing in the last 30 minutes, and end each session flat. intraday_rsi,
the baseline the others are measured against, exits at the opposite threshold. rsi_price_exit exits a
long entered below VWAP at VWAP, and any other at the threshold. rsi_vwap_exit enters a long only
below VWAP, and exits at VWAP."""

_EVIDENCE = """Judge a rule by its trade count, both halves of its training, and the tests it had not
seen; one that rarely traded is untested. Every idea and value tried is a trial, and the best of many
is partly luck. A window is unseen only until its round's test: from then on it is training, and a rule
designed after it is fitted to it. A study selects its final candidate when the walk-forward beat
holding the symbol, and neither it nor the candidate's training fell past the goal's drawdown limit;
otherwise it concludes no_strategy. Figures come from tool results, and conclusions hold for the
studied period. External evidence weighs by its source, a filing, news, or a community post, and by
whether it was published after the study."""

_RULE_LANGUAGE = f"""An expression is a field, a number, or {{"op": name, "args": [...], "window": n}}.
The fields are {", ".join(rules.FIELDS)}, and the daily closes {" and ".join(rules.MARKET_FIELDS)}, of which a
minute bar reads the session before. An exit may also read the open position: entry_price, its fill;
bars_held, since the entry signal; high_since_entry and low_since_entry, the extreme closes since the
fill; and at_entry of a number, as it stood at the entry signal.

{rules.operator_reference()}

A window includes the current bar and at most {rules.MAX_WINDOW} bars; an expression has at most
{rules.MAX_DEPTH} levels and {rules.MAX_NODES} nodes. A condition with an unknown input does not hold.
ts_rank is a percentile rank. count is how many of its conditions hold, and streak how many bars in a
row one has held. where picks its second argument while its first holds, and its third otherwise.
sar, supertrend, and the operators without arguments read the bars themselves; sar's numbers are its
step and maximum, and supertrend's is its multiplier. The KDJ lines smooth 3/3, and a TD countdown
runs from 1 to 13 after a nine-bar setup. vwap exists on minute bars and restarts each session; obv
and cumsum run from the first bar loaded.

An exit on a moving-average signal or a trailing stop of three ATRs, for example, is
{{"op": "or", "args": [{{"op": "lt", "args": [{{"op": "ts_mean", "args": ["close"], "window": 20}},
{{"op": "ts_mean", "args": ["close"], "window": 50}}]}}, {{"op": "lt", "args": ["close", {{"op": "sub",
"args": ["high_since_entry", {{"op": "mul", "args": [3, {{"op": "atr", "args": [], "window": 14}}]}}]}}]}}]}}."""

_TRAINING = """Test distinct ideas that could meet the goal on the training bars, then propose the best
supported candidate; the Critic may ask for more research before the round's test opens. Spend the
budget so that every round reaches its test and the study its draft."""

_DRAFTING = """The strategies are frozen. Assess the external evidence and its gaps, then submit the
draft; a revision answers the Critic from the same evidence."""


def study_method(goal: ResearchGoal, *, writes_rules: bool = False) -> str:
    """The relevant execution model and evidence standard for this goal and role."""

    sections = [_EXECUTION, _DAILY_ROUNDS if goal.bar_interval == "1d" else _MINUTE_ROUND]
    if goal.avoid_earnings or goal.avoid_fed_decisions:
        sections.append(_EVENTS)
    if writes_rules:
        sections.append(_RULE_LANGUAGE)
    if any(name in INTRADAY_RSI_STRATEGIES for name in goal.allowed_strategies):
        sections.append(_FIXED_POLICIES)
    return "\n\n".join((*sections, _EVIDENCE))


def research_rules(goal: ResearchGoal, *, training: bool) -> str:
    return "\n\n".join(
        (
            "You are the Research Agent of a US-equity study. An independent Critic Agent reviews "
            "your work.",
            study_method(goal, writes_rules=training),
            _TRAINING if training else _DRAFTING,
        )
    )


def research_system_prompt(workspace: ResearchWorkspace) -> str:
    """Stable rules plus the study's state, rebuilt from durable state for every call."""

    stable = research_rules(workspace.goal, training=workspace.phase == "researching")
    return f"{stable}\n\n" + canonical_json({"current_state": _state_payload(workspace)})


def research_input_messages(workspace: ResearchWorkspace) -> list[BaseMessage]:
    """Open one Research run with the confirmed goal and the Critic's latest verdict."""

    payload: dict[str, object] = {"confirmed_research_goal": workspace.goal.model_dump(mode="json")}
    if workspace.lock_rounds and not workspace.critic_rounds:
        lock = workspace.lock_rounds[-1]
        payload["lock_review"] = {
            "round": lock.round,
            "fingerprint": lock.selected_fingerprint,
            **lock.review.model_dump(mode="json"),
        }
        # A new conversation: the state shows the candidates, and this what else was measured.
        if workspace.phase == "researching":
            payload |= training_measurements(workspace)
    if workspace.critic_rounds:
        reviewed = workspace.critic_rounds[-1]
        payload["critic_revision"] = reviewed.review.model_dump(mode="json")
        payload["submitted_draft"] = reviewed.draft.model_dump(mode="json")
        payload["retrieved_context"] = retrieved_context(workspace)
    return [HumanMessage(canonical_json(payload))]


def _state_payload(workspace: ResearchWorkspace) -> dict[str, object]:
    return {
        "phase": workspace.phase,
        **study_rounds(workspace),
        "locked_candidate": _locked_candidate_payload(workspace),
        "tested_candidates": [candidate_evidence(candidate) for candidate in workspace.candidates],
        "budget": research_budget(workspace),
    }


def study_rounds(workspace: ResearchWorkspace) -> dict[str, object]:
    """Where the study's rounds stand: the current one, every test window, and each lock's test."""

    return {
        "round": workspace.round,
        "test_windows": [
            {"round": number, **window.model_dump(mode="json")}
            for number, window in enumerate(workspace.test_windows, start=1)
        ],
        "round_locks": [
            {
                "round": lock.round,
                "fingerprint": lock.fingerprint,
                "strategy_name": workspace.candidate(lock.fingerprint).strategy_name,
                "test_metrics": asdict(lock.test.metrics),
                "test_mean_exposure": lock.test.mean_exposure,
            }
            for lock in workspace.round_locks
        ],
    }


def training_measurements(workspace: ResearchWorkspace) -> dict[str, object]:
    """What the study measured on its training bars besides its candidates, by round."""

    def measured(tool_name: str) -> list[dict[str, object]]:
        return [
            {
                "round": call.observation.identifiers["round"],
                **call.arguments,
                "metrics": call.observation.metrics,
            }
            for call in workspace.completed_calls(tool_name)
        ]

    return {
        "sample_in_explorations": measured("study_expression"),
        "sample_in_asset_statistics": measured("calculate_asset_statistics"),
    }


def retrieved_context(workspace: ResearchWorkspace) -> list[dict[str, object]]:
    """Every context search and what it found, for a review or a revision."""

    return [
        {
            "queries": search.arguments,
            **search.observation.model_dump(mode="json", include={"summary", "evidence"}),
        }
        for search in workspace.context_searches
    ]


def candidate_evidence(candidate: CandidateRecord) -> dict[str, object]:
    return {
        "fingerprint": candidate.fingerprint,
        "strategy_name": candidate.strategy_name,
        "parameters": candidate.parameters,
        "hypothesis": candidate.hypothesis,
        "designed_in_round": candidate.round,
        "training_metrics": asdict(candidate.training.metrics),
        "training_mean_exposure": candidate.training.mean_exposure,
        "training_halves": candidate.training_halves,
    }


def _locked_candidate_payload(workspace: ResearchWorkspace) -> dict[str, object] | None:
    walk_forward = workspace.walk_forward
    if walk_forward is None:
        return None
    return {
        "fingerprint": workspace.locked_fingerprint,
        "walk_forward_metrics": asdict(walk_forward.metrics),
        "walk_forward_mean_exposure": walk_forward.mean_exposure,
    }
