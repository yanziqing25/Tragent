"""What filings, news and community posts say about a company, from LangGraph's semantic store."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import cached_property, partial
from hashlib import sha256
from urllib.parse import quote

import httpx2
from alpaca.data.historical.news import NewsClient
from alpaca.data.requests import NewsRequest
from bs4 import BeautifulSoup
from edgar import Company, set_identity
from edgar.entity.filings import EntityFilings
from ib_async import NewsArticle
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.store.base import GetOp, PutOp
from langgraph.store.postgres import PostgresStore

from tragent import accounts, gateway, ibkr
from tragent.config import Settings
from tragent.db import DatabasePool
from tragent.research.agent.models import ContextSourceType, MarketContextEvidence
from tragent.research.semantic_store import build_semantic_store
from tragent.trading import futu

logger = logging.getLogger(__name__)

type Fetch = Callable[[str, date], list[MarketContextEvidence]]

# The company's own account of its risks and results: the latest annual report holds the full
# risk factors, and the latest quarterly report the most recent discussion of results.
_FILING_SECTIONS = {
    "10-K": (("Risk Factors", "Part I", "Item 1A"), ("MD&A", "Part II", "Item 7")),
    "10-Q": (("MD&A", "Part I", "Item 2"), ("Risk Factors", "Part II", "Item 1A")),
}
# How far before the study's end its 8-Ks and Alpaca's news reach back.
_RECENT = timedelta(days=365)
# A release opens with its news and guidance; one of results goes on with pages of tables.
_RELEASE_CHARACTERS = 10_000
# The latest articles read of each news source. IBKR does not keep to a requested date range.
_NEWS_ARTICLES = 50
# Dow Jones puts its codes before a headline, and marks urgent ones.
_HEADLINE_MARKS = re.compile(r"^(\{[^}]*\})?[\s*!]*")
_TEXT_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)


class MarketContextRetriever:
    """Fetch, index, and search bounded context for one confirmed symbol."""

    def __init__(self, pool: DatabasePool, settings: Settings, user_id: int) -> None:
        self.pool = pool
        self.settings = settings
        self.user_id = user_id

    @cached_property
    def _store(self) -> PostgresStore:
        return build_semantic_store(self.pool, self.settings)

    def search(
        self, symbol: str, as_of: date, queries: Mapping[ContextSourceType, str]
    ) -> dict[str, tuple[MarketContextEvidence, ...] | None]:
        """What each source has for the query of its kind; None for one that failed.

        Filings and Alpaca's news end with the study. The other sources carry only the latest, and
        context is retrieved after the candidate is frozen, so they run up to today.
        """

        sources = self._sources()
        with ThreadPoolExecutor(max_workers=len(sources)) as executor:
            futures = {
                name: executor.submit(self._best, name, fetch, symbol, as_of, queries[kind])
                for name, (kind, fetch) in sources.items()
            }
        found = {}
        for name, future in futures.items():
            if error := future.exception():
                logger.warning("Market context from %s failed.", name, exc_info=error)
            found[name] = None if error else future.result()
        return found

    def _sources(self) -> dict[str, tuple[ContextSourceType, Fetch]]:
        """The sources open to this user: a broker's needs its account linked, and Alpaca's a key."""

        linked = {
            account.broker: account for account in accounts.linked_accounts(self.pool, self.user_id)
        }
        sources: dict[str, tuple[ContextSourceType, Fetch]] = {
            "sec": ("official", self._sec_reports),
            "sec_8k": ("official", self._sec_announcements),
            "stocktwits": ("community", _stocktwits_posts),
        }
        if self.settings.alpaca_api_key:
            sources["alpaca_news"] = ("news", self._alpaca_news)
        if "ibkr" in linked:
            sources["ibkr_news"] = ("news", self._ibkr_news)
        if "futu" in linked:
            sources["morningstar"] = ("news", partial(self._morningstar, linked["futu"]))
        return sources

    def _best(
        self, source: str, fetch: Fetch, symbol: str, as_of: date, query: str
    ) -> tuple[MarketContextEvidence, ...]:
        """The three excerpts of a source that fit the query best."""

        documents = fetch(symbol, as_of)
        if not documents:
            return ()
        store = self._store
        # A store label holds no period, as in BRK.B.
        namespace = ("market_context", symbol.replace(".", "-"), source)
        # Only new excerpts are embedded; the ones an earlier task stored are kept as they are.
        stored = store.batch([GetOp(namespace, evidence.id) for evidence in documents])
        store.batch(
            [
                PutOp(
                    namespace,
                    evidence.id,
                    {
                        "text": f"{evidence.title}\n{evidence.excerpt}",
                        "published_at": evidence.published_at,
                        "evidence": evidence.model_dump(mode="json"),
                    },
                )
                for evidence, item in zip(documents, stored, strict=True)
                if item is None
            ]
        )
        published = [evidence.published_at for evidence in documents]
        items = store.search(
            namespace,
            query=query,
            # Earlier tasks leave their own excerpts in the store; rank only this fetch's period.
            filter={"published_at": {"$gte": min(published), "$lte": max(published)}},
            limit=3,
        )
        return tuple(MarketContextEvidence.model_validate(item.value["evidence"]) for item in items)

    def _filings(self, symbol: str, form: str, filed: str) -> EntityFilings:
        set_identity(self.settings.sec_user_agent)
        return Company(symbol).get_filings(form=form, filing_date=filed, amendments=False)

    def _sec_reports(self, symbol: str, as_of: date) -> list[MarketContextEvidence]:
        documents: list[MarketContextEvidence] = []
        for form, sections in _FILING_SECTIONS.items():
            filing = self._filings(symbol, form, f":{as_of}").latest()
            if filing is None:  # an ETF, or a company too new to have filed one by the study end
                continue
            report = filing.obj()
            for section, part, item in sections:
                documents += _filing_excerpts(
                    filing, section, report.get_item_with_part(part, item)
                )
        return documents

    def _sec_announcements(self, symbol: str, as_of: date) -> list[MarketContextEvidence]:
        documents: list[MarketContextEvidence] = []
        for filing in self._filings(symbol, "8-K", f"{as_of - _RECENT}:{as_of}"):
            report = filing.obj()
            for item in report.items:
                heading, _, text = report[item].partition("\n")
                documents += _filing_excerpts(filing, " ".join(heading.split()), text)
            for release in report.press_releases or ():
                documents += _filing_excerpts(
                    filing, "Press release", release.text()[:_RELEASE_CHARACTERS]
                )
        return documents

    def _alpaca_news(self, symbol: str, as_of: date) -> list[MarketContextEvidence]:
        client = NewsClient(
            self.settings.alpaca_api_key, self.settings.alpaca_secret_key.get_secret_value()
        )
        request = NewsRequest(
            symbols=symbol,
            start=as_of - _RECENT,
            end=as_of,
            limit=_NEWS_ARTICLES,
            include_content=True,
        )
        return [
            _evidence(
                source_type="news",
                source=article.source.capitalize(),
                title=article.headline,
                excerpt=chunk,
                published_at=article.created_at.date().isoformat(),
                url=article.url,
            )
            for article in client.get_news(request).data["news"]
            for chunk in _TEXT_SPLITTER.split_text(_html_text(article.content or article.summary))
        ]

    def _ibkr_news(self, symbol: str, _as_of: date) -> list[MarketContextEvidence]:
        return asyncio.run(self._ibkr_articles(symbol))

    async def _ibkr_articles(self, symbol: str) -> list[MarketContextEvidence]:
        """The symbol's latest articles from every news provider the user's Gateway offers."""

        with await ibkr.connect(*gateway.gateway_address(self.user_id)) as ib:
            ib.RaiseRequestErrors = True
            providers = {p.code: p.name for p in await ib.reqNewsProvidersAsync()}
            [contract] = await ib.qualifyContractsAsync(ibkr.stock(symbol))
            headlines = await ib.reqHistoricalNewsAsync(
                contract.conId, "+".join(providers), "", "", _NEWS_ARTICLES
            )
            articles = await asyncio.gather(
                *(ib.reqNewsArticleAsync(h.providerCode, h.articleId) for h in headlines),
                return_exceptions=True,
            )
        return [
            _evidence(
                source_type="news",
                source=providers[headline.providerCode],
                title=_HEADLINE_MARKS.sub("", headline.headline),
                excerpt=chunk,
                published_at=headline.time.date().isoformat(),
            )
            for headline, article in zip(headlines, articles, strict=True)
            # One article may be refused, or be a PDF.
            if isinstance(article, NewsArticle) and article.articleType == 0
            for chunk in _TEXT_SPLITTER.split_text(_html_text(article.articleText))
        ]

    def _morningstar(
        self, account: accounts.Account, symbol: str, _as_of: date
    ) -> list[MarketContextEvidence]:
        """The sections of Morningstar's latest report, which Futu carries."""

        report = futu.morningstar(self.settings, account.oauth_tokens, symbol)
        sections = [
            (key.removesuffix("_content").replace("_", " ").capitalize(), section)
            for key, section in report.items()
            if key.endswith("_content")
        ]
        sections += [("Bulls say", point) for point in report.get("bull_say", ())]
        sections += [("Bears say", point) for point in report.get("bear_say", ())]
        return [
            _evidence(
                source_type="news",
                source="Morningstar",
                title=title,
                excerpt=chunk,
                published_at=section["update_time_str"],
                url=report["pdf_url"],
            )
            for title, section in sections
            for chunk in _TEXT_SPLITTER.split_text(section["context"])
        ]


def _stocktwits_posts(symbol: str, _as_of: date) -> list[MarketContextEvidence]:
    response = httpx2.get(
        f"https://api.stocktwits.com/api/2/streams/symbol/{quote(symbol)}.json",
        timeout=15.0,
        follow_redirects=True,
    )
    response.raise_for_status()
    documents = []
    for message in response.json()["messages"][:10]:
        username = message["user"]["username"]
        documents.append(
            _evidence(
                source_type="community",
                source="StockTwits",
                title=f"@{username} on ${symbol}",
                excerpt=_html_text(message["body"])[:600],
                published_at=message["created_at"][:10],
                url=f"https://stocktwits.com/{username}/message/{message['id']}",
            )
        )
    return documents


def _html_text(value: str) -> str:
    return BeautifulSoup(value, "html.parser").get_text(" ", strip=True)


def _filing_excerpts(filing, section: str, text: str | None) -> Iterable[MarketContextEvidence]:
    published = filing.filing_date.isoformat()
    for chunk in _TEXT_SPLITTER.split_text(text or ""):
        yield _evidence(
            source_type="official",
            source="SEC",
            title=f"{filing.form} filed {published} · {section}",
            excerpt=chunk,
            published_at=published,
            url=filing.filing_url,
        )


def _evidence(
    *,
    source_type: ContextSourceType,
    source: str,
    title: str,
    excerpt: str,
    published_at: str,
    url: str | None = None,
) -> MarketContextEvidence:
    """One excerpt, identified by its link and text so a later fetch of it finds it again."""

    identity = f"{url}\n{title}\n{excerpt}"
    return MarketContextEvidence(
        id=sha256(identity.encode("utf-8")).hexdigest()[:24],
        source_type=source_type,
        source=source,
        title=title,
        excerpt=excerpt,
        published_at=published_at,
        url=url,
    )
