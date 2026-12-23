"""What the header shows on every page: the market, the user's Gateway, and their running studies."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter
from pydantic import BaseModel

from tragent import accounts
from tragent.api.auth import CurrentUserDependency
from tragent.api.dependencies import DatabasePoolDependency, RedisDependency
from tragent.quant.sessions import USSession, next_us_close, next_us_open, us_session
from tragent.research import task_runs

router = APIRouter(prefix="/api/status", tags=["status"])


class StatusView(BaseModel):
    session: USSession
    # When the regular session next closes if it is on, or else next opens.
    market_changes_at: datetime
    # None until an IBKR paper account is linked.
    gateway: accounts.Connection | None
    running_studies: int


@router.get("")
def get_status(
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    redis: RedisDependency,
) -> StatusView:
    now = datetime.now(UTC)
    session = us_session(now)
    account = accounts.linked_account(pool, user_id, "ibkr")
    return StatusView(
        session=session,
        market_changes_at=next_us_close(now) if session == "regular" else next_us_open(now),
        gateway=accounts.connection_status(redis, account.id) if account else None,
        running_studies=task_runs.active_runs(redis, user_id),
    )
