import pytest
from conftest import moving_average_parameters, moving_average_rule

from tragent.quant.models import (
    BacktestCosts,
    IntradayRsiConfig,
    build_strategy_config,
    strategy_name,
    strategy_parameters,
)


def test_strategy_configs_have_stable_names_and_parameters() -> None:
    rule = moving_average_rule(5, 20)
    policy = IntradayRsiConfig(policy="rsi_vwap_exit")

    assert strategy_name(rule) == "rule"
    assert strategy_name(policy) == "rsi_vwap_exit"
    assert strategy_parameters(policy) == {}
    assert strategy_parameters(rule)["name"] == "MA 5/20"
    assert build_strategy_config("rule", moving_average_parameters(5, 20)) == rule
    assert build_strategy_config("rsi_vwap_exit", {}) == policy


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("moving_average", {"short_window": 5, "long_window": 20}),
        ("rule", {"name": "x", "long_entry": {"op": "gt", "args": ["close", 1]}}),
    ],
)
def test_strategy_configs_reject_invalid_parameters(name: str, parameters: dict) -> None:
    with pytest.raises(ValueError):
        build_strategy_config(name, parameters)


def test_backtest_costs_add_up() -> None:
    assert BacktestCosts(5.0, 5.0).cost_rate == pytest.approx(0.001)


@pytest.mark.parametrize(
    "costs",
    [
        {"transaction_cost_bps": -1},
        {"slippage_bps": float("inf")},
        {"transaction_cost_bps": 5_000},
    ],
)
def test_backtest_costs_reject_invalid_values(costs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        BacktestCosts(**costs)
