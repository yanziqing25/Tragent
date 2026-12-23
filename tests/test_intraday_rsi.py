"""Execution, causality and study contracts of minute bars and the fixed intraday policies."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import make_goal, moving_average_rule

from tragent.quant import strategies
from tragent.quant.backtest import run_training, run_window_test
from tragent.quant.models import (
    INTRADAY_RSI_STRATEGIES,
    AlignedMarketData,
    BacktestCosts,
    IntradayRsiConfig,
    MarketData,
    build_strategy_config,
    strategy_name,
    strategy_parameters,
)
from tragent.quant.strategies import intraday_rsi_targets
from tragent.research.agent.finalization import finish_stopped
from tragent.research.agent.models import AgentBudget
from tragent.research.agent.strategy_study import get_market_data, run_training_backtest
from tragent.research.agent.strategy_study import test_locked_candidate as lock_round
from tragent.research.agent.workspace import ResearchGraphContext, ResearchWorkspace
from tragent.research.reporting import load_report


def session(day="2024-01-02", *, oscillating=False):
    index = pd.date_range(f"{day} 14:30:00+00:00", periods=390, freq="1min")
    close = 100 + 3 * np.sin(np.arange(390) / 7) if oscillating else np.full(390, 100.0)
    return pd.DataFrame(
        {"open": close, "high": close + 0.1, "low": close - 0.1, "close": close, "volume": 1000.0},
        index=index,
    )


def aligned():
    days = ("2024-01-02", "2024-01-03", "2024-01-04")
    bars = pd.concat([session(day, oscillating=True) for day in days])
    return AlignedMarketData(MarketData("AAPL", bars), training_sessions=2)


def evaluated(data, config, costs):
    """The policy's training and its one test."""
    study = {"round": 1, "costs": costs, "direction": "long"}
    return run_training(data, config, **study), run_window_test(data, config, **study)


def mock_rsi(monkeypatch, values):
    def calculate(close, _config):
        result = pd.Series(50.0, index=close.index)
        for index, value in values.items():
            result.iloc[index] = value
        return result

    monkeypatch.setattr(strategies, "calculate_rsi", calculate)


def session_targets(bars, config, direction="long"):
    return intraday_rsi_targets(bars, config, direction)


@pytest.mark.parametrize("policy", INTRADAY_RSI_STRATEGIES)
def test_configs_are_fixed_and_round_trip(policy):
    config = build_strategy_config(policy, {})
    assert config == IntradayRsiConfig(policy)
    assert strategy_name(config) == policy
    assert strategy_parameters(config) == {}


def test_exit_type_is_locked_at_entry_and_below_filter_skips_above(monkeypatch):
    mock_rsi(monkeypatch, {59: 20, 75: 80})
    below = session()
    below.iloc[59, below.columns.get_loc("close")] = 99
    for policy in ("rsi_price_exit", "rsi_vwap_exit"):
        targets = session_targets(below, IntradayRsiConfig(policy))
        assert targets.iloc[59] == 1
        assert targets.iloc[60] == 0  # recovers to VWAP, next-open sell
    above = session()
    above.iloc[59:, above.columns.get_loc("close")] = 101
    price = session_targets(above, IntradayRsiConfig("rsi_price_exit"))
    baseline = session_targets(above, IntradayRsiConfig("intraday_rsi"))
    pd.testing.assert_series_equal(price, baseline)
    assert price.iloc[59:75].eq(1).all()  # being above VWAP cannot override RSI exit
    assert price.iloc[75] == 0
    assert not session_targets(above, IntradayRsiConfig("rsi_vwap_exit")).any()


def test_entry_clock_cooldown_and_final_minute_liquidation(monkeypatch):
    mock_rsi(monkeypatch, {58: 20, 60: 20, 61: 80, 63: 20, 66: 20})
    targets = session_targets(session(), IntradayRsiConfig("intraday_rsi"))
    assert not targets.iloc[:60].any()  # early crossing does not create a delayed entry
    assert targets.iloc[60] == 1  # buy on minute 62 open
    assert targets.iloc[61:66].eq(0).all()  # sell at 62, cooldown rejects signal 63
    assert targets.iloc[66:388].eq(1).all()  # buy at 67
    assert targets.iloc[388:].eq(0).all()  # sell at the final minute open, flat overnight
    mock_rsi(monkeypatch, {359: 20})
    assert not session_targets(session(), IntradayRsiConfig("intraday_rsi")).any()


def test_a_short_mirrors_the_long_entry_and_exit(monkeypatch):
    mock_rsi(monkeypatch, {59: 80, 75: 20})
    flat = session()
    short = session_targets(flat, IntradayRsiConfig("intraday_rsi"), "short")
    assert short.iloc[59:75].eq(-1).all()  # short on minute 61 open
    assert short.iloc[75:].eq(0).all()  # cover as RSI crosses below 30
    assert not session_targets(flat, IntradayRsiConfig("intraday_rsi")).iloc[:75].any()
    above = session()
    above.iloc[59, above.columns.get_loc("close")] = 101
    for policy in ("rsi_price_exit", "rsi_vwap_exit"):
        targets = session_targets(above, IntradayRsiConfig(policy), "both")
        assert targets.iloc[59] == -1
        assert targets.iloc[60] == 0  # falls back to VWAP, next-open cover


def test_undefined_vwap_is_not_below_vwap(monkeypatch):
    mock_rsi(monkeypatch, {59: 20, 75: 80})
    bars = session().assign(volume=0.0)
    assert not session_targets(bars, IntradayRsiConfig("rsi_vwap_exit")).any()
    pd.testing.assert_series_equal(
        session_targets(bars, IntradayRsiConfig("rsi_price_exit")),
        session_targets(bars, IntradayRsiConfig("intraday_rsi")),
    )


@pytest.mark.parametrize("policy", INTRADAY_RSI_STRATEGIES)
def test_future_prices_and_volumes_do_not_change_past_targets(policy):
    bars = session(oscillating=True)
    changed = bars.copy()
    changed.iloc[200:, :4] *= 1.8
    changed.iloc[200:, 4] *= 20
    config = IntradayRsiConfig(policy)
    pd.testing.assert_series_equal(
        session_targets(bars, config).iloc[:200],
        session_targets(changed, config).iloc[:200],
    )


@pytest.mark.parametrize("policy", INTRADAY_RSI_STRATEGIES)
def test_daily_reset_next_open_ledger_exposure_and_costs(policy):
    data, config = aligned(), IntradayRsiConfig(policy)
    training, test = evaluated(data, config, BacktestCosts(0, 1))
    assert training.metrics.trade_count > 0
    for segment in (training, test):
        assert segment.metrics.annualized_return is None
        assert segment.positions.max() == 1
        bars = data.asset.bars.loc[segment.equity_curve.index]
        cash, shares, exposure = 10000.0, 0.0, []
        trades = {trade.date: trade for trade in segment.trades}
        for timestamp, row in bars.iterrows():
            if timestamp in trades:
                trade = trades[timestamp]
                assert trade.price == row.open
                if trade.action == "buy":
                    assert shares == 0  # no pyramiding
                    assert trade.net_cash == pytest.approx(-cash)  # the whole account
                    assert trade.trading_cost == pytest.approx(cash * 0.0001)
                    shares = cash * 0.9999 / row.open
                else:
                    assert trade.quantity == pytest.approx(shares)
                    assert trade.trading_cost == pytest.approx(shares * row.open * 0.0001)
                    shares = 0
                cash += trade.net_cash
            equity = cash + shares * row.close
            assert segment.equity_curve.loc[timestamp] == pytest.approx(equity / 10000)
            exposure.append(shares * row.close / equity)
        assert segment.mean_exposure == pytest.approx(np.mean(exposure))
        for _, positions in segment.positions.groupby(segment.positions.index.date):
            assert positions.iloc[:60].eq(0).all()
            assert positions.iloc[-1] == 0
        assert shares == 0
    # Identical days start fresh despite earlier bars and a train/test boundary.
    positions = training.positions
    np.testing.assert_array_equal(positions.iloc[:390], positions.iloc[390:])
    np.testing.assert_array_equal(positions.iloc[:390], test.positions)
    _, higher_cost = evaluated(data, config, BacktestCosts(0, 2))
    assert higher_cost.metrics.total_return < test.metrics.total_return
    changed = data.asset.bars.copy()
    changed.iloc[780:, :4] *= 2
    modified = replace(data, asset=replace(data.asset, bars=changed))
    unchanged, _ = evaluated(modified, config, BacktestCosts(0, 1))
    pd.testing.assert_series_equal(training.equity_curve, unchanged.equity_curve)


def test_session_end_sell_uses_open_even_when_close_changes(monkeypatch):
    mock_rsi(monkeypatch, {59: 20})
    data = aligned()
    data.asset.bars.iloc[389::390, data.asset.bars.columns.get_loc("close")] = 70
    _, test = evaluated(data, IntradayRsiConfig("intraday_rsi"), BacktestCosts(5, 5))
    buy, sell = test.trades
    assert buy.date == data.asset.bars.index[840]
    assert sell.date == data.asset.bars.index[-1]
    assert sell.price == data.asset.bars.open.iloc[-1]
    assert sell.price != 70


class Bars:
    """The minute bars and the VIX and 10-year yield closes a minute study reads."""

    def __init__(self):
        self.macro_downloads = 0

    def get_minute_bars(self, *_scope):
        return aligned().asset.bars

    def get_daily_bars(self, symbol, start, end):
        self.macro_downloads += 1
        level = 20.0 if symbol == "^VIX" else 4.0
        return pd.DataFrame({"close": level}, index=pd.bdate_range(start, end))


def loaded_study(**goal):
    values = {
        "bar_interval": "1m",
        "start_date": None,
        "training_sessions": 2,
        "test_sessions": 1,
        "end_date": date(2024, 1, 4),
        "benchmark_symbol": None,
        "allowed_strategies": ("rule", *INTRADAY_RSI_STRATEGIES),
        "costs": BacktestCosts(0, 1),
    }
    bars = Bars()
    study = ResearchWorkspace(goal=make_goal(**values | goal), budget=AgentBudget()).bind(
        ResearchGraphContext(
            provider=bars, minute_bars=bars, artifacts="research/t", retriever=None
        )
    )
    observation = get_market_data(study)
    assert observation.summary == (
        "Loaded 1170 regular-session minute bars over 3 sessions, from 2024-01-02 to 2024-01-04."
    )
    return study


def test_a_minute_study_locks_once_and_reports_rules_beside_the_fixed_policies():
    study = loaded_study()
    crossover = moving_average_rule(10, 30)
    calm = {"op": "and", "args": [crossover.long_entry, {"op": "lt", "args": ["vix", 30]}]}

    early = run_training_backtest(study, strategy_name="rsi_price_exit")
    assert early.status == "rejected" and "intraday_rsi" in early.summary
    rule = run_training_backtest(
        study,
        strategy_name="rule",
        rule=replace(crossover, long_entry=calm),
        hypothesis="Calm trends persist.",
    )
    assert rule.status == "success", rule.summary
    # The rule reads the VIX, so its closes join the frozen snapshot.
    assert "vix" in study.aligned_data.asset.bars
    assert study.context.provider.macro_downloads == 2
    for policy in INTRADAY_RSI_STRATEGIES:
        assert run_training_backtest(study, strategy_name=policy).status == "success"

    locked = lock_round(study, selected_fingerprint=study.candidates[-1].fingerprint)
    assert (locked.status, study.phase) == ("success", "locked")
    assert locked.metrics["annualized_return"] is None
    finish_stopped(study, "budget_exhausted", "tool_budget_exhausted")

    report = load_report("research/t")
    assert (report.bar_interval, report.benchmark_symbol) == ("1m", None)
    assert [item.strategy_name for item in report.candidates] == ["rule", *INTRADAY_RSI_STRATEGIES]
    assert len(report.walk_forward.rounds) == 1
    assert all(reference.benchmark_equity is None for reference in report.references)
    written, *fixed = report.candidates
    assert written.rule.long_entry == calm and written.hypothesis == "Calm trends persist."
    for candidate in fixed:
        assert candidate.rule is None and candidate.hypothesis is None
        assert all(0 < segment.mean_exposure < 1 for segment in candidate.segments)


def test_a_two_sided_study_trades_both_sides():
    study = loaded_study(direction="both", allowed_strategies=("rule",))
    crossover = moving_average_rule(5, 20)
    losing = {"op": "gt", "args": ["close", {"op": "mul", "args": ["entry_price", 1.5]}]}

    observation = run_training_backtest(
        study,
        strategy_name="rule",
        rule=replace(
            crossover,
            short_entry=crossover.long_exit["args"][0],
            short_exit={"op": "or", "args": [crossover.long_entry, losing]},
        ),
        hypothesis="Trends persist either way.",
    )
    assert observation.status == "success", observation.summary
    finish_stopped(study, "budget_exhausted", "tool_budget_exhausted")

    report = load_report("research/t")
    assert report.direction == "both"
    actions = {trade.action for trade in report.candidates[0].segments[0].trades}
    assert actions == {"buy", "sell", "short", "cover"}


def test_a_fixed_policy_outside_the_goal_is_refused():
    study = loaded_study(allowed_strategies=("rule",))

    refused = run_training_backtest(study, strategy_name="intraday_rsi")

    assert refused.status == "rejected" and "not allowed" in refused.summary
