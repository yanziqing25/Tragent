"""Users, their broker accounts, orders, deployments, imported statements, and cached bars."""

from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE users (
            id SERIAL PRIMARY KEY,
            username VARCHAR(64) NOT NULL,
            password VARCHAR NOT NULL,
            -- A cap on a day's buys across the user's deployments; NULL leaves the buys held back
            -- only by the paper account's available funds.
            daily_buy_limit NUMERIC
        );
        CREATE UNIQUE INDEX ix_users_username ON users (username);

        CREATE TABLE broker_accounts (
            id BIGSERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
            broker TEXT NOT NULL,
            environment TEXT NOT NULL,
            -- IBKR's username, Futu's account number or Schwab's account hash.
            external_id TEXT NOT NULL,
            -- Unlinking forgets the login and the balances, and keeps the account's history.
            linked BOOLEAN NOT NULL DEFAULT true,
            ibkr_password VARCHAR,
            oauth_tokens JSONB,
            -- The balances and positions last read from the broker, replaced whole.
            snapshot JSONB,
            synced_at TIMESTAMPTZ
        );
        CREATE UNIQUE INDEX ux_linked_broker ON broker_accounts (user_id, broker) WHERE linked;
        CREATE UNIQUE INDEX ux_broker_identity
            ON broker_accounts (user_id, broker, environment, external_id);

        CREATE TABLE deployments (
            id BIGSERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
            broker_account_id BIGINT NOT NULL REFERENCES broker_accounts (id) ON DELETE CASCADE,
            thread_id VARCHAR(64) NOT NULL,
            policy JSONB NOT NULL,
            capital NUMERIC NOT NULL,
            status VARCHAR(8) NOT NULL DEFAULT 'active',
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        -- A research result trades from one deployment at a time.
        CREATE UNIQUE INDEX ux_deployments_running
            ON deployments (user_id, thread_id) WHERE status <> 'stopped';

        CREATE TABLE orders (
            id BIGSERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
            broker_account_id BIGINT NOT NULL REFERENCES broker_accounts (id) ON DELETE CASCADE,
            deployment_id BIGINT REFERENCES deployments (id) ON DELETE SET NULL,
            client_order_id UUID NOT NULL,
            symbol VARCHAR(16) NOT NULL,
            side VARCHAR(4) NOT NULL,
            order_type VARCHAR(8) NOT NULL,
            quantity NUMERIC NOT NULL,
            limit_price NUMERIC,
            status VARCHAR(16) NOT NULL DEFAULT 'pending_submit',
            filled_quantity NUMERIC NOT NULL DEFAULT 0,
            avg_fill_price NUMERIC,
            broker_order_id TEXT,
            -- A notice the Web app words.
            error JSONB,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (user_id, client_order_id)
        );
        CREATE INDEX ix_orders_account_created ON orders (broker_account_id, created_at DESC);
        CREATE TABLE executions (
            exec_id VARCHAR(64) PRIMARY KEY,
            order_id BIGINT NOT NULL REFERENCES orders (id) ON DELETE CASCADE,
            shares NUMERIC NOT NULL,
            price NUMERIC NOT NULL,
            commission NUMERIC,
            executed_at TIMESTAMPTZ NOT NULL
        );
        CREATE INDEX ix_executions_order ON executions (order_id);

        -- Fills synced from IBKR for orders placed outside Tragent.
        CREATE TABLE synced_fills (
            broker_account_id BIGINT NOT NULL REFERENCES broker_accounts (id) ON DELETE CASCADE,
            exec_id VARCHAR(64) NOT NULL,
            -- IBKR's own ID of the order, which its fills share.
            perm_id BIGINT NOT NULL,
            symbol VARCHAR(16) NOT NULL,
            side VARCHAR(4) NOT NULL,
            shares NUMERIC NOT NULL,
            price NUMERIC NOT NULL,
            commission NUMERIC,
            executed_at TIMESTAMPTZ NOT NULL,
            PRIMARY KEY (broker_account_id, exec_id)
        );

        CREATE TABLE deployment_runs (
            deployment_id BIGINT NOT NULL REFERENCES deployments (id) ON DELETE CASCADE,
            session DATE NOT NULL,
            -- The ledger and the policy's backtest since the first run, at the same close.
            equity NUMERIC,
            replay_equity NUMERIC,
            -- Why the run held back, as a notice the Web app words.
            note JSONB,
            -- A rebalancing run's target, the shares held before it, its order, and the
            -- session's open once it is known; a run that held has none.
            target_weight NUMERIC,
            target_shares INTEGER,
            held_shares NUMERIC,
            order_id BIGINT REFERENCES orders (id) ON DELETE SET NULL,
            open_price NUMERIC,
            -- The buy order the run sent, valued at the close it sized it on.
            bought NUMERIC NOT NULL DEFAULT 0,
            PRIMARY KEY (deployment_id, session)
        );
        -- A dividend's cash or a split's change of shares, on what the deployment held before the
        -- ex-date.
        CREATE TABLE deployment_adjustments (
            deployment_id BIGINT NOT NULL REFERENCES deployments (id) ON DELETE CASCADE,
            ex_date DATE NOT NULL,
            shares NUMERIC NOT NULL,
            cash NUMERIC NOT NULL,
            PRIMARY KEY (deployment_id, ex_date)
        );

        CREATE TABLE statements (
            id BIGSERIAL PRIMARY KEY,
            broker_account_id BIGINT NOT NULL REFERENCES broker_accounts (id) ON DELETE CASCADE,
            filename VARCHAR(255) NOT NULL,
            object_key VARCHAR(255) NOT NULL,
            imported INTEGER NOT NULL,
            skipped INTEGER NOT NULL,
            uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE TABLE statement_trades (
            broker_account_id BIGINT NOT NULL REFERENCES broker_accounts (id) ON DELETE CASCADE,
            statement_id BIGINT NOT NULL REFERENCES statements (id) ON DELETE CASCADE,
            symbol VARCHAR(16) NOT NULL,
            traded_at TIMESTAMPTZ NOT NULL,
            quantity NUMERIC NOT NULL,
            price NUMERIC NOT NULL,
            commission NUMERIC NOT NULL,
            UNIQUE (broker_account_id, symbol, traded_at, quantity, price)
        );

        -- Daily bars shared by every user, adjusted as of their download; the cache replaces a
        -- symbol's bars when that changes.
        CREATE TABLE daily_bars (
            symbol VARCHAR(16) NOT NULL,
            session DATE NOT NULL,
            open DOUBLE PRECISION NOT NULL,
            high DOUBLE PRECISION,
            low DOUBLE PRECISION,
            close DOUBLE PRECISION NOT NULL,
            volume DOUBLE PRECISION,
            PRIMARY KEY (symbol, session)
        );
        -- The earliest date asked for, so a range before a listing is not asked for again.
        CREATE TABLE daily_bar_coverage (
            symbol VARCHAR(16) PRIMARY KEY,
            first_date DATE NOT NULL
        );

        -- IBKR's split-adjusted minute bars of complete regular sessions.
        CREATE TABLE minute_bars (
            symbol VARCHAR(16) NOT NULL,
            session DATE NOT NULL,
            minute TIMESTAMPTZ NOT NULL,
            open DOUBLE PRECISION NOT NULL,
            high DOUBLE PRECISION,
            low DOUBLE PRECISION,
            close DOUBLE PRECISION NOT NULL,
            volume DOUBLE PRECISION,
            PRIMARY KEY (symbol, session, minute)
        );
        -- The day the symbol's bars were last known to match IBKR's: a split after it rescales
        -- every earlier bar IBKR serves.
        CREATE TABLE minute_bar_coverage (
            symbol VARCHAR(16) PRIMARY KEY,
            checked_on DATE NOT NULL
        );
        """
    )


def downgrade() -> None:
    op.execute(
        """
        DROP TABLE minute_bar_coverage;
        DROP TABLE minute_bars;
        DROP TABLE daily_bar_coverage;
        DROP TABLE daily_bars;
        DROP TABLE statement_trades;
        DROP TABLE statements;
        DROP TABLE deployment_adjustments;
        DROP TABLE deployment_runs;
        DROP TABLE synced_fills;
        DROP TABLE executions;
        DROP TABLE orders;
        DROP TABLE deployments;
        DROP TABLE broker_accounts;
        DROP TABLE users;
        """
    )
