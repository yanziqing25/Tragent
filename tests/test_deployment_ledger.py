"""A deployment's own shares and cash."""

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from tragent.trading import deployment_ledger
from tragent.trading.deployment_ledger import Book


def test_sizing_compounds_the_ledger_rounds_toward_no_position_and_fits_the_cash() -> None:
    # 50 held at 200 plus 5,000 cash is 15,000.
    book = Book(50.0, 5_000.0)

    assert deployment_ledger.size(book, 0.5, 200.0, 0.0) == 37
    assert deployment_ledger.size(book, 1.0, 200.0, 0.0) == 75
    # Costs leave a buy short of the whole equity, so it is scaled down.
    assert deployment_ledger.size(Book(0.0, 10_000.0), 1.0, 100.0, 0.001) == 99
    # A short rounds toward no position.
    assert deployment_ledger.size(book, -0.7, 200.0, 0.0) == -52


class _Shares:
    """A deployment's share changes in memory, on which ``actions`` are booked."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *fills: tuple[date, float]) -> None:
        self.fills = fills
        # (ex-date, shares, cash) of each dividend or split.
        self.booked: list[tuple[date, float, float]] = []
        monkeypatch.setattr(deployment_ledger, "_share_entries", self._entries)
        monkeypatch.setattr(
            deployment_ledger,
            "_save_adjustments",
            lambda _pool, _id, rows: self.booked.extend(rows),
        )

    def _entries(self, _pool, _id) -> list[tuple[date, float, bool]]:
        return [(day, shares, False) for day, shares in self.fills] + [
            (day, shares, True) for day, shares, _cash in self.booked
        ]

    def book(self, actions: dict[str, tuple[float, float]]) -> None:
        frame = pd.DataFrame.from_dict(actions, orient="index", columns=["dividend", "split"])
        frame.index = pd.to_datetime(frame.index)
        provider = SimpleNamespace(get_corporate_actions=lambda *_args: frame)
        deployment_ledger.book_actions(
            None, provider, 7, "AAPL", date(2026, 10, 1), date(2026, 10, 30)
        )


def test_dividends_and_splits_are_booked_on_the_shares_held_before_the_ex_date(monkeypatch) -> None:
    # Bought 49 before the dividend, and 10 at the open of its ex-date, which earns none of it.
    held = _Shares(monkeypatch, (date(2026, 10, 26), 49.0), (date(2026, 10, 28), 10.0))

    for _morning in range(2):
        held.book({"2026-10-28": (0.5, 0.0), "2026-10-29": (0.0, 2.0)})

    assert held.booked == [(date(2026, 10, 28), 0.0, 24.5), (date(2026, 10, 29), 59.0, 0.0)]


def test_a_short_pays_the_dividend_and_splits_toward_no_position(monkeypatch) -> None:
    held = _Shares(monkeypatch, (date(2026, 10, 26), -10.0))

    held.book({"2026-10-28": (0.5, 0.0), "2026-10-29": (0.0, 1.25)})

    # 12.5 shares short after the split round to 12.
    assert held.booked == [(date(2026, 10, 28), 0.0, -5.0), (date(2026, 10, 29), -2.0, 0.0)]
