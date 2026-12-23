"""The real-time minute bars of the symbols that minute deployments trade."""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd
from ib_async import BarData, BarDataList

from tragent.db import AsyncDatabasePool, DatabasePool
from tragent.quant.bar_cache import CachedMinuteBars, CachedProvider
from tragent.quant.market_data import minute_frame, request_minutes
from tragent.quant.sessions import EASTERN, XNYS, us_session
from tragent.trading.broker import metrics
from tragent.trading.broker.account import BrokerAccount
from tragent.trading.broker.ibkr_account import IbkrAccount
from tragent.trading.deployment_runs import no_realtime, trade_minute
from tragent.trading.deployment_targets import MinuteHistory, minute_history, minute_weights
from tragent.trading.deployments import Deployment, minute_deployments

logger = logging.getLogger(__name__)

# A real-time feed's latest bar is the minute in progress. One this far behind has no real-time
# data behind it, as when the user has no subscription.
_LATE = timedelta(minutes=3)
# A Gateway that could not serve a symbol's feed is asked for it again after this.
_RETRY_AFTER = timedelta(minutes=2)


@dataclass(slots=True)
class _Feed:
    account: IbkrAccount
    session: date
    bars: BarDataList
    history: MinuteHistory
    # Pausing changes who trades, but the history already loaded still covers a resume.
    loaded_ids: set[int]
    deployments: list[Deployment]
    # The latest bar decided on.
    decided: datetime | None = None


class MinuteFeeds:
    """One feed of each symbol while the market is open, which every user's deployments of the
    symbol trade on.

    Any user's Gateway with real-time data serves it, a deployer's own first. A feed that IBKR
    ends, that runs late, or that loses its Gateway is subscribed again, on the first Gateway whose
    bars are current; one whose bars are not is passed over for a while.
    """

    def __init__(
        self,
        accounts: Mapping[int, BrokerAccount],
        pool: AsyncDatabasePool,
        cache_pool: DatabasePool,
        tasks: asyncio.TaskGroup,
    ) -> None:
        self._accounts = accounts
        self._pool = pool
        self._cache_pool = cache_pool
        self._tasks = tasks
        self._feeds: dict[str, _Feed] = {}
        # When each account that could not serve a symbol's feed is asked for it again.
        self._retries: dict[tuple[int, str], datetime] = {}
        # Symbols whose deployments were told that no Gateway has their real-time bars.
        self._unserved: set[str] = set()

    async def follow(self, now: datetime) -> None:
        """Keep the feeds up with the deployments and the market's hours."""

        gateways = [a for a in self._accounts.values() if isinstance(a, IbkrAccount)]
        if us_session(now) != "regular":
            self._close(gateways)
            return
        session = now.astimezone(EASTERN).date()
        wanted: defaultdict[str, list[Deployment]] = defaultdict(list)
        for deployment in await minute_deployments(self._pool):
            wanted[deployment.policy.symbol].append(deployment)
        for symbol, feed in list(self._feeds.items()):
            if (
                symbol in wanted
                and feed.account.online
                and not feed.bars.updateEvent.done()
                and not _late(feed.bars, now, session)
                and {d.id for d in wanted[symbol]} <= feed.loaded_ids
            ):
                feed.deployments = wanted[symbol]
            else:
                # Its deployments are gone, its Gateway is, its bars stopped, or a new deployment
                # may need more history than the feed loaded.
                self._drop(symbol)
        # Once the broker starts, no Gateway can serve a feed before the first is connected.
        if all(gateway.connecting for gateway in gateways):
            return
        for symbol, group in wanted.items():
            if symbol not in self._feeds:
                await self._subscribe(symbol, group, gateways, session, now)
            if (
                symbol not in self._feeds
                and symbol not in self._unserved
                and now >= XNYS.session_open(session) + _LATE
            ):
                self._unserved.add(symbol)
                for deployment in group:
                    await no_realtime(self._pool, deployment.id, session)

    def _close(self, gateways: list[IbkrAccount]) -> None:
        """Decide on the session's last bars and end the feeds until the next open."""

        for symbol, feed in list(self._feeds.items()):
            last_minute = XNYS.session_close(feed.session) - pd.Timedelta(minutes=1)
            if feed.bars and feed.bars[-1].date == last_minute:
                self._decide(feed, feed.bars, after_close=True)
            self._drop(symbol)
        self._retries.clear()
        self._unserved.clear()
        for gateway in gateways:
            gateway.health.bars_unanswered = False

    async def _subscribe(
        self,
        symbol: str,
        group: list[Deployment],
        gateways: list[IbkrAccount],
        session: date,
        now: datetime,
    ) -> None:
        # A deployer's orders go through their own Gateway, so its bars fail together with them.
        owners = {deployment.broker_account_id for deployment in group}
        candidates = sorted(
            (
                gateway
                for gateway in gateways
                if gateway.online and self._retries.get((gateway.account.id, symbol), now) <= now
            ),
            key=lambda gateway: gateway.account.id not in owners,
        )
        if not candidates:
            return
        history = await self._load_history(candidates[0], symbol, group, session)
        for gateway in candidates:
            bars = await gateway.stream_minutes(symbol)
            if not bars or _late(bars, now, session):
                if bars:
                    gateway.ib.cancelHistoricalData(bars)
                self._retries[gateway.account.id, symbol] = now + _RETRY_AFTER
                continue
            feed = _Feed(gateway, session, bars, history, {d.id for d in group}, group)
            # A new bar means the one before it is complete.
            bars.updateEvent += lambda bars, has_new_bar: (
                has_new_bar and self._decide(feed, bars[:-1], after_close=False)
            )
            self._feeds[symbol] = feed
            logger.info("Account %s serves the minute bars of %s", gateway.account.id, symbol)
            return

    async def _load_history(
        self,
        gateway: IbkrAccount,
        symbol: str,
        group: list[Deployment],
        session: date,
    ) -> MinuteHistory:
        loop = asyncio.get_running_loop()

        def download(symbol: str, sessions: pd.DatetimeIndex) -> pd.DataFrame:
            request = request_minutes(gateway.ib, symbol, sessions)
            return asyncio.run_coroutine_threadsafe(request, loop).result()

        provider = CachedProvider(self._cache_pool)
        return await asyncio.to_thread(
            minute_history,
            provider,
            CachedMinuteBars(self._cache_pool, download, provider),
            [deployment.policy for deployment in group],
            symbol,
            session,
        )

    def _decide(self, feed: _Feed, completed: Sequence[BarData], *, after_close: bool) -> None:
        """Trade every deployment of the symbol to its weight on the latest completed bar."""

        opens = XNYS.session_open(feed.session)
        today = [bar for bar in completed if bar.date >= opens]
        if not today or (feed.decided is not None and today[-1].date <= feed.decided):
            return
        feed.decided = today[-1].date
        bars = minute_frame(today)
        for deployment in feed.deployments:
            self._tasks.create_task(self._trade(deployment, feed, bars, after_close=after_close))

    async def _trade(
        self,
        deployment: Deployment,
        feed: _Feed,
        bars: pd.DataFrame,
        *,
        after_close: bool,
    ) -> None:
        bar = bars.index[-1]
        with metrics.isolated("minute", f"Deployment {deployment.id} on the bar of {bar}"):
            account = self._accounts[deployment.broker_account_id]
            async with account.lock:
                previous, weight = await asyncio.to_thread(
                    minute_weights, deployment.policy, feed.history, bars, feed.session
                )
                await account.flush_reports()
                order = await trade_minute(
                    self._pool,
                    deployment,
                    previous,
                    weight,
                    float(bars["close"].iloc[-1]),
                    bar,
                    after_close=after_close,
                )
                if order is not None:
                    await account.submit(order)

    def _drop(self, symbol: str) -> None:
        feed = self._feeds.pop(symbol)
        if not feed.bars.updateEvent.done():
            feed.account.ib.cancelHistoricalData(feed.bars)


def _late(bars: BarDataList, now: datetime, session: date) -> bool:
    """Whether a feed's latest bar trails ``now`` too far for real-time data, once the session is
    old enough to have such a bar."""

    if now < XNYS.session_open(session) + _LATE:
        return False
    return not bars or bars[-1].date < now - _LATE
