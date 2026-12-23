# Tragent

Tragent is a self-hosted web app where LLM agents research trading strategies for US stocks and
ETFs. You describe an idea in plain language. One agent writes rules for it and backtests them, and
a second one reviews the work. A strategy that passes can then trade on your Interactive Brokers or
Futu paper account.

[![The report of a finished study](assets/report-preview.png)](assets/report.png)

<sub>Screenshots use demo data. The app is also available in Chinese, Japanese, Korean, German,
Spanish and French.</sub>

## Research

- You confirm the goal before research starts: the symbol, daily or 1-minute bars, the period, long
  or short, a benchmark, a drawdown limit and trading costs.
- The Research Agent writes entry and exit rules based on price, volume, technical indicators, the
  VIX and the 10-year Treasury yield. A Python backtester runs them, up to 24 rules per study, with
  commission, slippage and borrow fees.
- A daily study has three rounds. Each round locks in one rule, tests it on a period the agents have
  not seen, and then adds that period to the training data. A 1-minute study has only one round.
- The Critic Agent sees the evidence but not the Research Agent's conversation. It can send a rule
  back before its test, and it reviews the final report.
- A strategy is selected only if, taken together, the tests beat a simple buy-and-hold of the symbol
  and stay within the drawdown limit.
- The report shows every rule tried, every trade, and what SEC filings, news, Morningstar and
  StockTwits say about the company.
- Studies run on the server, so you can close the browser. One that fails can be resumed from its
  last step.

## Trading

| Broker | Account | In Tragent |
| --- | --- | --- |
| Interactive Brokers | Paper | Daily and 1-minute strategies, manual orders |
| Futu | Paper | Daily strategies, manual orders |
| Schwab | Live, read-only | Balances, positions, and the last 30 days of orders and trades |

> [!WARNING]
> **Schwab is coming soon.** The code is included, but it has not been tested with a real account.

- Daily strategies trade at the open; 1-minute strategies trade as each bar closes.
- Each strategy trades only the capital allocated to it and leaves the rest of the account
  untouched.
- The Strategies page compares each one with its backtest over the same days.
- You can cap what the strategies buy in a day, pause them all at once, or stop one and close its
  position.
- The trade history page can import IBKR Activity Statements and export trades to CSV.

[![The Strategies page](assets/strategies.png)](assets/strategies.png)

## Getting started

You need Docker with Compose, an OpenAI-compatible chat model and embedding model, and a
[LangSmith](https://smith.langchain.com) API key for tracing.

```bash
cp .env.example .env    # then fill it in
docker compose --profile app up -d --build
```

Open <http://localhost:8080> and register. The Diagnostics page checks the database, the workers,
the models and your broker connection.

Daily studies need no broker, as their bars come from Yahoo Finance. A linked IBKR account adds
1-minute bars and news, and a linked Futu account adds Morningstar's reports. An API key for a free
[Alpaca](https://alpaca.markets) paper account, set in `.env`, adds more news and 1-minute bars for
studies without IBKR.

Add `--profile monitoring` for Prometheus and a Grafana dashboard of the broker process at
<http://127.0.0.1:3000>. To use Tragent from other machines, serve it over HTTPS and set
`S3_PUBLIC_URL` in `.env` to that address.

### Broker setup

- **Interactive Brokers**: log in with your paper username on the Account page. Tragent runs an IB
  Gateway container for each user. IBKR allows one session per username, and the Gateway takes over
  that session from TWS or the mobile app. 1-minute strategies need a real-time US stock data
  subscription to trade.
- **Futu**: register an OAuth client with the address of your Account page. Set `FUTU_CLIENT_ID` to
  the `client_id` it returns and `FUTU_CALLBACK_URL` to the same address, then link your account on
  that page.

  ```bash
  curl https://webapi.futunn.com/oauth2/register -H 'Content-Type: application/json' -d '{
    "client_name": "Tragent",
    "redirect_uris": ["http://localhost:8080/account"],
    "token_endpoint_auth_method": "none",
    "grant_types": ["authorization_code", "refresh_token"],
    "response_types": ["code"],
    "scope": "quote:read trade:read trade:write accid:*"
  }'
  ```

- **Schwab** (untested): create an
  [Individual app](https://developer.schwab.com/products/trader-api--individual) with the HTTPS
  address of your Account page as its callback, and fill in the four `SCHWAB_*` settings. Only the
  Tragent user in `SCHWAB_USER_ID` can link it.

## Architecture

```mermaid
flowchart LR
    B[Browser] --> N[Nginx and Vue app] --> A[FastAPI]
    A --> R[(Redis)] --> W[Celery worker]
    BT[Celery beat] --> R
    A <--> K[(Kafka)] <--> BR[Broker process]
    W --> K
    W --> L[LLM]
    W --> G
    BR --> G[IB Gateway per user] --> I[IBKR]
    BR --> F[Futu]
    A --> S[Schwab]
```

Studies are LangGraph workflows on Celery workers, checkpointed in PostgreSQL after every step.
Orders go through Kafka to one broker process, which holds the IBKR and Futu connections and
reconnects dropped sessions or rebuilds an IB Gateway that goes down. PostgreSQL also stores
accounts, orders and price bars; SeaweedFS stores reports and statements.

## Development

With Python 3.13+, Node.js 26 and `.env` filled in:

```bash
docker compose up -d --wait
python -m venv .venv
source .venv/bin/activate    # .venv\Scripts\Activate.ps1 on Windows
pip install -e ".[dev]"
alembic upgrade head
npm ci --prefix frontend
scripts/dev.sh               # scripts/dev.ps1 on Windows, in PowerShell 7.3+
```

The script runs the API, the Celery worker and beat, the broker process and Vite, with the app at
<http://localhost:5173>. Ctrl+C stops them all. To watch its broker process in Grafana, with Docker
Desktop:

```bash
BROKER_METRICS_TARGET=host.docker.internal:9108 docker compose up -d prometheus grafana
```

To test:

```bash
python -m pytest
ruff check src tests scripts
cd frontend && npm run lint && npm run type-check && npm run test:unit -- --run
```

After changing a prompt, run `scripts/run_agent_evals.py`, `scripts/run_goal_evals.py` and
`scripts/run_rule_evals.py`, which evaluate it with your model in LangSmith.

## Disclaimer

Tragent is for research and education. Nothing it produces is investment advice or a recommendation
to buy or sell a security. Language models make mistakes, and backtests and paper trading do not
predict future returns. Use it at your own risk: you are responsible for every order it places, and
the authors are not liable for any loss.

Tragent is not affiliated with Interactive Brokers, Futu, Schwab or Alpaca.

## License

[MIT](LICENSE)
