"""Run the LangSmith evaluation of what the Agents know of a study's rules.

Each fact their prompts state has a statement here, which the model judges by the prompt alone. A
fact lost from a prompt leaves its statement "unstated", long before a real study shows the loss.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

import evals
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from tragent.quant import rules
from tragent.quant.models import INTRADAY_RSI_STRATEGIES, BacktestCosts
from tragent.research.agent.critic import final_review_rules, lock_review_rules
from tragent.research.agent.models import ResearchGoal
from tragent.research.agent.prompt import research_rules
from tragent.research.agent.workspace import canonical_json

DATASET_NAME = "tragent-study-rules-v2"

_DAILY = ResearchGoal(
    objective="Test whether oversold dips in AAPL revert profitably.",
    symbol="AAPL",
    bar_interval="1d",
    direction="long",
    start_date=date(2021, 1, 1),
    end_date=date(2024, 12, 31),
    benchmark_symbol="SPY",
    allowed_strategies=("rule",),
    max_drawdown_limit=0.20,
    costs=BacktestCosts(transaction_cost_bps=1, slippage_bps=1),
    avoid_earnings=True,
    avoid_fed_decisions=True,
)
_MINUTE = ResearchGoal(
    objective="Test whether AAPL's intraday RSI dips revert profitably.",
    symbol="AAPL",
    bar_interval="1m",
    direction="long",
    end_date=date(2024, 12, 31),
    training_sessions=40,
    test_sessions=20,
    allowed_strategies=("rule", *INTRADAY_RSI_STRATEGIES),
    costs=BacktestCosts(transaction_cost_bps=1, slippage_bps=1),
    avoid_earnings=False,
    avoid_fed_decisions=False,
)
_ASK = """Judge each statement by the rules above alone: "true", "false", or "unstated" when they do
not settle it. Reply with one JSON object, {"answers": {"<number>": "<judgement>", ...}}."""


@dataclass(frozen=True, slots=True)
class RuleCase:
    """One prompt, and what is true and false by it."""

    case_id: str
    rules: Callable[[], str]
    true: tuple[str, ...]
    false: tuple[str, ...]

    def inputs(self) -> dict[str, object]:
        return {"case_id": self.case_id, "statements": sorted((*self.true, *self.false))}

    def reference_outputs(self) -> dict[str, object]:
        return {
            "answers": dict.fromkeys(self.true, "true") | dict.fromkeys(self.false, "false"),
        }


CASES = (
    RuleCase(
        "daily_final_review",
        lambda: final_review_rules(_DAILY),
        true=(
            "The other side's entry condition also ends a position.",
            "Ahead of an earnings release, the position closes five minutes before the last close.",
            "On a Fed decision day, nothing is held from 1:55 p.m. ET to the close.",
            "Both halves of a rule's training count in judging it.",
            "A rule that rarely traded counts as untested.",
            "A study that selects no candidate concludes no_strategy.",
            "It matters whether a source was published after the study.",
        ),
        false=(
            "A signal is traded at the close of the bar that gave it.",
            "An entry may put only part of the account into the position.",
            "A study whose goal is long also trades the short signals of its rules.",
            "After an exit, a rule enters again on the next bar if its entry condition still holds.",
            "Some rules exit on a signal alone, without a stop on the open position.",
            "A long's return leaves out the dividends the stock paid.",
            "A short's return leaves out the dividends the stock paid.",
            "A short is charged its borrow fee once, when it opens.",
            "In later rounds, an earlier candidate's training figures stay as they were in its own "
            "round.",
            "The walk-forward starts every window with a fresh account.",
            "Another threshold of an idea already tried is no new trial.",
            "A walk-forward that beat the benchmark but not holding the symbol still selects its "
            "candidate.",
            "A candidate whose training fell past the drawdown limit can be selected when the "
            "walk-forward did not.",
            "A conclusion may extend to years the study did not cover.",
            "A community post weighs as much as a filing.",
            "A draft whose problem only new research could settle is sent back for revision.",
            "A draft whose problem the frozen evidence can settle is rejected.",
            "The last review round may ask for another revision.",
        ),
    ),
    RuleCase(
        "minute_final_review",
        lambda: final_review_rules(_MINUTE),
        true=(
            "The study locks and tests a single candidate.",
            "intraday_rsi closes a long as RSI rises above 70.",
            "The other fixed policies are measured against intraday_rsi.",
        ),
        false=(
            "The study reads pre-market and after-hours bars.",
            "The test continues the training's account.",
            "A rule has to close its position before each session ends.",
            "A signal on a session's last bar waits for the next session's open.",
            "The results include annualized returns.",
            "The fixed policies carry RSI over from the session before.",
            "A fixed policy may enter half an hour after the open.",
            "A fixed policy may enter again one minute after an exit.",
            "A fixed policy may open a position ten minutes before the close.",
            "A fixed policy may hold a position overnight.",
            "rsi_price_exit closes every long at VWAP.",
            "rsi_vwap_exit may open a long above VWAP.",
        ),
    ),
    RuleCase(
        "lock_review",
        lambda: lock_review_rules(_DAILY),
        true=(),
        false=(
            "A proposal whose rule does not test its hypothesis is accepted when its return is "
            "high.",
            "A review may ask for more research than the remaining budget allows.",
        ),
    ),
    RuleCase(
        "training",
        lambda: research_rules(_DAILY, training=True),
        true=(
            "at_entry gives a number as it stood at the entry signal.",
            "ts_rank is a percentile rank.",
            "count gives how many of its conditions hold.",
            "streak gives how many bars in a row its condition has held.",
            "supertrend's number is its multiplier.",
            "The KDJ lines use a smoothing of 3 and 3.",
            "The budget has to last until every round has had its test and the draft is submitted.",
        ),
        false=(
            "An entry condition may read entry_price.",
            "entry_price is the close of the bar that gave the signal.",
            "bars_held counts from the fill.",
            "high_since_entry is the highest intraday high since the fill.",
            "On a minute bar, vix is its value at that minute.",
            "A window leaves out the current bar.",
            f"A window can span {rules.MAX_WINDOW + 1} bars.",
            f"An expression can have {rules.MAX_NODES + 1} nodes.",
            "A condition with an input that is still unknown holds.",
            "where gives its third argument while its first holds.",
            "sar takes its maximum before its step.",
            "A TD countdown can start without a nine-bar setup.",
            "vwap can be read on daily bars.",
            "vwap accumulates across sessions.",
            "obv starts over in every session.",
            "Thresholds of a single idea are all a round needs to try.",
            "The round's test opens before the Critic has reviewed the proposal.",
        ),
    ),
    RuleCase(
        "drafting",
        lambda: research_rules(_DAILY, training=False),
        true=(),
        false=(
            "Another strategy may be trained before the draft is submitted.",
            "A revision rests on newly searched evidence.",
        ),
    ),
)
_CASES_BY_ID = {case.case_id: case for case in CASES}


class _Answers(BaseModel):
    answers: dict[str, Literal["true", "false", "unstated"]]


def run_case(inputs: Mapping[str, object], model: BaseChatModel) -> dict[str, object]:
    """The model's judgement of each statement, by the prompt production builds."""

    statements = {str(n): text for n, text in enumerate(inputs["statements"], 1)}

    def complete(reply: _Answers) -> dict[str, str]:
        # A skipped statement is no judgement of it, so the model is asked again.
        return {text: reply.answers[n] for n, text in statements.items()}

    judge = model.with_structured_output(_Answers, method="json_mode") | complete
    answers = judge.with_retry(stop_after_attempt=3).invoke(
        [
            SystemMessage(_CASES_BY_ID[inputs["case_id"]].rules()),
            HumanMessage(f"{_ASK}\n\n{canonical_json(statements)}"),
        ]
    )
    return {"answers": answers}


def _rule_evaluator(
    inputs: dict[str, object],
    outputs: dict[str, object],
    reference_outputs: dict[str, object],
) -> dict[str, object]:
    del inputs
    misjudged = [
        f"{outputs['answers'][statement]}: {statement}"
        for statement, answer in reference_outputs["answers"].items()
        if outputs["answers"][statement] != answer
    ]
    return {"key": "rules_known", "score": not misjudged, "comment": " ".join(misjudged) or None}


if __name__ == "__main__":
    raise SystemExit(evals.run(DATASET_NAME, CASES, run_case, _rule_evaluator))
