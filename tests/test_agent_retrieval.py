"""What each market-context source reads, and which ones a user's study searches."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime
from threading import Barrier
from types import SimpleNamespace

import httpx2
import pytest
from alpaca.data.models.news import NewsSet
from alpaca.data.requests import NewsRequest
from ib_async import HistoricalNews, NewsArticle, NewsProvider, RequestError
from langgraph.store.memory import InMemoryStore
from pydantic import SecretStr

from tragent.research.agent import retrieval
from tragent.research.agent.models import MarketContextEvidence
from tragent.research.agent.retrieval import MarketContextRetriever


def retriever() -> MarketContextRetriever:
    settings = SimpleNamespace(
        sec_user_agent="Tragent tester test@example.com",
        alpaca_api_key="key",
        alpaca_secret_key=SecretStr("secret"),
    )
    return MarketContextRetriever(object(), settings, 5)  # type: ignore[arg-type]


def test_a_study_searches_the_sources_open_to_its_user_and_a_failed_one_is_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    linked = [SimpleNamespace(broker="futu"), SimpleNamespace(broker="ibkr")]
    monkeypatch.setattr(retrieval.accounts, "linked_accounts", lambda _pool, _user_id: linked)
    # Every source answers only once all of them have been asked.
    together = Barrier(6)

    def best(source: str, _fetch: object, _symbol: str, _as_of: date, query: str) -> tuple:
        together.wait(timeout=2)
        if source == "ibkr_news":
            raise OSError("The Gateway is offline.")
        return (query,)

    context = retriever()
    monkeypatch.setattr(context, "_best", best)
    queries = {"official": "risks", "news": "outlook", "community": "mood"}

    assert context.search("AAPL", date(2024, 6, 28), queries) == {
        "sec": ("risks",),
        "sec_8k": ("risks",),
        "stocktwits": ("mood",),
        "alpaca_news": ("outlook",),
        "ibkr_news": None,
        "morningstar": ("outlook",),
    }

    linked.clear()
    context.settings.alpaca_api_key = None
    assert context._sources().keys() == {"sec", "sec_8k", "stocktwits"}


def test_ibkr_news_reads_the_latest_articles_of_every_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[object] = []
    articles = {
        "N$1": NewsArticle(0, "<p>Apple described its <b>latest</b> product.</p>"),
        "N$2": NewsArticle(1, "JVBERi0="),
        "B$1": RequestError(5, 10172, "Failed to request news article"),
    }

    class FakeGateway:
        def __enter__(self) -> FakeGateway:
            return self

        def __exit__(self, *_exc: object) -> None:
            pass

        async def reqNewsProvidersAsync(self) -> list[NewsProvider]:
            return [NewsProvider("DJ-N", "Dow Jones"), NewsProvider("BRFG", "Briefing.com")]

        async def qualifyContractsAsync(self, contract: object) -> list[object]:
            return [SimpleNamespace(conId=265598)]

        async def reqHistoricalNewsAsync(self, *args: object) -> list[HistoricalNews]:
            requests.append(args)
            at = datetime(2024, 1, 15, 12, tzinfo=UTC)
            return [
                HistoricalNews(at, "DJ-N", "N$1", "{A:800015:L:en}* Apple updates a product"),
                HistoricalNews(at, "DJ-N", "N$2", "A chart"),
                HistoricalNews(at, "BRFG", "B$1", "A refused article"),
            ]

        async def reqNewsArticleAsync(self, _provider: str, article_id: str) -> NewsArticle:
            article = articles[article_id]
            if isinstance(article, Exception):
                raise article
            return article

    async def connect(*address: object) -> FakeGateway:
        requests.append(address)
        return FakeGateway()

    monkeypatch.setattr(retrieval.ibkr, "connect", connect)

    documents = asyncio.run(retriever()._ibkr_articles("AAPL"))

    assert requests == [("127.0.0.1", 4105), (265598, "DJ-N+BRFG", "", "", 50)]
    assert [(d.source_type, d.source, d.title, d.excerpt, d.published_at) for d in documents] == [
        (
            "news",
            "Dow Jones",
            "Apple updates a product",
            "Apple described its latest product.",
            "2024-01-15",
        )
    ]


def test_stocktwits_reads_symbol_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    response = httpx2.Response(
        200,
        request=httpx2.Request("GET", "https://api.stocktwits.com"),
        json={
            "messages": [
                {
                    "id": 123,
                    "body": "$AAPL doesn&#39;t look strong",
                    "created_at": "2024-01-18T12:00:00Z",
                    "user": {"username": "researcher"},
                }
            ]
        },
    )
    monkeypatch.setattr(retrieval.httpx2, "get", lambda *_args, **_kwargs: response)

    [post] = retrieval._stocktwits_posts("AAPL", date(2024, 1, 18))

    assert (post.source_type, post.source) == ("community", "StockTwits")
    assert post.excerpt == "$AAPL doesn't look strong"
    assert post.url == "https://stocktwits.com/researcher/message/123"


def test_alpaca_reads_the_year_of_news_before_the_studys_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[object] = []
    article = {
        "id": 1,
        "headline": "Apple updates a product",
        "source": "benzinga",
        "url": "https://www.benzinga.com/1",
        "summary": "",
        "created_at": "2024-06-20T12:00:00Z",
        "updated_at": "2024-06-20T12:00:00Z",
        "symbols": ["AAPL"],
        "author": "A. Writer",
        "content": "<p>Apple described its <b>latest</b> product.</p>",
    }
    bare = article | {"id": 2, "content": "", "summary": "Apple holds an event."}

    class FakeNewsClient:
        def __init__(self, *keys: str) -> None:
            requests.append(keys)

        def get_news(self, request: NewsRequest) -> NewsSet:
            requests.append((request.symbols, request.start.date(), request.end.date()))
            return NewsSet({"news": [article, bare]})

    monkeypatch.setattr(retrieval, "NewsClient", FakeNewsClient)

    documents = retriever()._alpaca_news("AAPL", date(2024, 6, 28))

    assert requests == [("key", "secret"), ("AAPL", date(2023, 6, 29), date(2024, 6, 28))]
    assert [(d.source, d.title, d.excerpt, d.published_at) for d in documents] == [
        (
            "Benzinga",
            "Apple updates a product",
            "Apple described its latest product.",
            "2024-06-20",
        ),
        ("Benzinga", "Apple updates a product", "Apple holds an event.", "2024-06-20"),
    ]


def test_morningstar_reads_each_section_and_point_of_its_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def section(text: str, day: str) -> dict:
        return {"context": text, "update_time_str": day}

    report = {
        "star_rating": 4,
        "pdf_url": "https://example.com/report.pdf",
        "economic_moat_content": section("Its moat is narrow.", "2026-12-03"),
        "bull_say": [section("It is hard to displace.", "2026-12-01")],
    }
    monkeypatch.setattr(retrieval.futu, "morningstar", lambda *_args: report)
    account = SimpleNamespace(oauth_tokens={"access_token": "token"})

    documents = retriever()._morningstar(account, "CRM", date(2024, 6, 28))

    assert [(d.source_type, d.source, d.title, d.excerpt, d.published_at) for d in documents] == [
        ("news", "Morningstar", "Economic moat", "Its moat is narrow.", "2026-12-03"),
        ("news", "Morningstar", "Bulls say", "It is hard to displace.", "2026-12-01"),
    ]
    assert {d.url for d in documents} == {"https://example.com/report.pdf"}


def _excerpt(title: str, published_at: str) -> MarketContextEvidence:
    return retrieval._evidence(
        source_type="official",
        source="SEC",
        title=title,
        excerpt=f"{title} on material risks.",
        published_at=published_at,
        url="https://example.com/filing",
    )


def test_search_embeds_only_new_excerpts_and_ranks_this_fetchs_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    annual, quarterly = _excerpt("Annual", "2024-01-10"), _excerpt("Quarterly", "2024-04-11")
    # An earlier task, with a later study end, stored a later report.
    later = _excerpt("Later", "2024-07-11")
    stored: list[str] = []

    class Store(InMemoryStore):
        def batch(self, operations: list[object]) -> list[object]:
            stored.extend(op.key for op in operations if isinstance(op, retrieval.PutOp))
            return super().batch(operations)

        def search(self, namespace: tuple[str, ...], *, filter: dict, limit: int, **_query) -> list:
            # PostgreSQL compares the dates as text, which the in-memory store does not.
            period = filter["published_at"]
            return [
                item
                for item in super().search(namespace, limit=limit)
                if period["$gte"] <= item.value["published_at"] <= period["$lte"]
            ]

    store = Store()
    namespace = ("market_context", "BRK-B", "sec")
    for evidence in (annual, later):
        value = {"published_at": evidence.published_at, "evidence": evidence.model_dump()}
        store.put(namespace, evidence.id, value)
    stored.clear()
    monkeypatch.setattr(retrieval, "build_semantic_store", lambda *_args: store)
    fetched: list[object] = []

    def fetch(*study: object) -> list[MarketContextEvidence]:
        fetched.append(study)
        return [annual, quarterly]

    found = retriever()._best("sec", fetch, "BRK.B", date(2024, 6, 28), "material risks")

    assert fetched == [("BRK.B", date(2024, 6, 28))]
    assert stored == [quarterly.id]
    assert {evidence.title for evidence in found} == {"Annual", "Quarterly"}


def test_a_source_without_documents_finds_nothing() -> None:
    assert retriever()._best("sec", lambda *_study: [], "SPY", date(2024, 6, 28), "risks") == ()


class FakeFiling:
    def __init__(self, form: str, filed: date, report: object) -> None:
        self.form, self.filing_date = form, filed
        self.filing_url = f"https://www.sec.gov/{form}.htm"
        self.obj = lambda: report


class FakeFilings(list):
    def latest(self) -> FakeFiling | None:
        return self[0] if self else None


def file_with_the_sec(monkeypatch: pytest.MonkeyPatch, *filings: FakeFiling) -> list[object]:
    """Let the company have these filings, and return what is asked for."""

    requests: list[object] = []

    class FakeCompany:
        def __init__(self, symbol: str) -> None:
            requests.append(symbol)

        def get_filings(self, *, form: str, filing_date: str, amendments: bool) -> FakeFilings:
            requests.append((form, filing_date, amendments))
            return FakeFilings(filing for filing in filings if filing.form == form)

    monkeypatch.setattr(retrieval, "set_identity", lambda _user_agent: None)
    monkeypatch.setattr(retrieval, "Company", FakeCompany)
    return requests


class FakeReport:
    def get_item_with_part(self, part: str, item: str) -> str | None:
        # This quarterly report has no Part II risk-factor update.
        return None if (part, item) == ("Part II", "Item 1A") else f"{part} {item} discussion."


def test_sec_reads_risk_and_results_sections_of_the_latest_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = file_with_the_sec(
        monkeypatch,
        FakeFiling("10-K", date(2024, 2, 1), FakeReport()),
        FakeFiling("10-Q", date(2024, 5, 1), FakeReport()),
    )

    documents = retriever()._sec_reports("AAPL", date(2024, 6, 28))

    assert requests == [
        "AAPL",
        ("10-K", ":2024-06-28", False),
        "AAPL",
        ("10-Q", ":2024-06-28", False),
    ]
    assert [(document.title, document.excerpt) for document in documents] == [
        ("10-K filed 2024-02-01 · Risk Factors", "Part I Item 1A discussion."),
        ("10-K filed 2024-02-01 · MD&A", "Part II Item 7 discussion."),
        ("10-Q filed 2024-05-01 · MD&A", "Part I Item 2 discussion."),
    ]
    assert {document.url for document in documents} == {
        "https://www.sec.gov/10-K.htm",
        "https://www.sec.gov/10-Q.htm",
    }


def test_sec_skips_a_report_never_filed(monkeypatch: pytest.MonkeyPatch) -> None:
    file_with_the_sec(monkeypatch, FakeFiling("10-Q", date(2024, 5, 1), FakeReport()))

    documents = retriever()._sec_reports("NEWCO", date(2024, 6, 28))

    assert [document.title for document in documents] == ["10-Q filed 2024-05-01 · MD&A"]


def test_sec_reads_the_items_and_press_releases_of_the_years_announcements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Announcement(dict):
        items = ["Item 2.02"]
        press_releases = [
            SimpleNamespace(text=lambda: "Revenue rose 10%.".ljust(10_000) + "Assets 1 2 3")
        ]

    class Appointment(dict):
        items = ["Item 5.02"]
        press_releases = None

    requests = file_with_the_sec(
        monkeypatch,
        FakeFiling(
            "8-K",
            date(2024, 5, 2),
            Announcement({"Item 2.02": "Item 2.02   Results.\n\nSee the release."}),
        ),
        FakeFiling(
            "8-K",
            date(2024, 3, 1),
            Appointment({"Item 5.02": "Item 5.02 Directors.\n\nOne joined."}),
        ),
    )

    documents = retriever()._sec_announcements("AAPL", date(2024, 6, 28))

    assert requests == ["AAPL", ("8-K", "2023-06-29:2024-06-28", False)]
    assert [(document.title, document.excerpt) for document in documents] == [
        ("8-K filed 2024-05-02 · Item 2.02 Results.", "See the release."),
        ("8-K filed 2024-05-02 · Press release", "Revenue rose 10%."),
        ("8-K filed 2024-03-01 · Item 5.02 Directors.", "One joined."),
    ]
