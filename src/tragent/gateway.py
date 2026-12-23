"""One IB Gateway container per user, logged in to their paper account with the saved credentials.

The community image runs IB Gateway headless and logs it in with IBC. Docker keeps each container
running across crashes and restarts, so the platform only creates and removes them.

IBKR answers a failed login with a dialog titled just "Gateway" whatever the cause, so IBC is set
to log the structure of the windows it knows, which carries the dialog's message.
"""

import re
import time
from http import HTTPStatus

import docker
from bs4 import BeautifulSoup
from docker.errors import NotFound
from docker.models.containers import Container
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from redis.asyncio.lock import Lock as AsyncLock
from redis.lock import Lock

from tragent.config import load_settings
from tragent.notices import Notice, Refused, notice

_IMAGE = "ghcr.io/gnzsnz/ib-gateway:latest"
# The image relays the paper API from the container's localhost to this port.
_PAPER_API_PORT = 4004
_FIRST_HOST_PORT = 4100
_IBC_TEMPLATE = "/home/ibgateway/ibc/config.ini.tmpl"
_COMMAND = (
    "sed -i 's/^LogStructureWhen=never/LogStructureWhen=open/;"
    f" s/^CommandServerPort=0/CommandServerPort=7462/' {_IBC_TEMPLATE}"
    " && exec /home/ibgateway/scripts/run.sh"
)
# IBC's own script for its command server, which only answers within the container.
_RECONNECT_DATA = "/home/ibgateway/ibc/reconnectdata.sh"
_LOGGED_IN = "IBC: Login has completed"
# The failure dialog's text pane says why the login failed. IBC prints the dialog's structure up to
# its next log line.
_FAILED_DIALOG = re.compile(
    r"Window structure for dialog entitled: Gateway; event=Opened\n"
    r"((?:(?!(?:\d{4}-\d\d-\d\d \S+ )?IBC: ).*\n)*)",
)
_PANE = re.compile(r"\(javax\.swing\.JTextPane\)\{JTextPane: (<html>.*?</html>)", re.S)
# A login that IBKR accepts completes in under a minute.
_LOGIN_SECONDS = 120
# Outlasts a login that first has to pull the image; it only matters if the holder dies.
_LOCK_SECONDS = 600


def gateway_lock(redis: Redis | AsyncRedis, user_id: int) -> Lock | AsyncLock:
    """Held while a user's Gateway is replaced, so the API and the broker never do it at once."""

    return redis.lock(f"tragent:gateway:{user_id}", timeout=_LOCK_SECONDS)


def gateway_address(user_id: int) -> tuple[str, int]:
    """Where the broker reaches a user's Gateway: by name on the Gateways' network, if they have
    one, else on the localhost port it is published at."""

    if _network():
        return _container_name(user_id), _PAPER_API_PORT
    return "127.0.0.1", _FIRST_HOST_PORT + user_id


def log_in(user_id: int, username: str, password: str) -> None:
    """Replace the user's Gateway with one for these credentials, kept only if IBKR accepts them."""

    container = run_gateway(user_id, username, password)
    try:
        _wait_for_login(container)
    except Refused:
        container.remove(force=True)
        raise


def reconnect(user_id: int, username: str, password: str) -> None:
    """Rebuild the user's Gateway and wait for its login; a failed one stays for the broker to read."""

    _wait_for_login(run_gateway(user_id, username, password))


def reconnect_data(user_id: int) -> None:
    """Have the user's Gateway connect to IBKR's data farms again, keeping its login."""

    docker.from_env().containers.get(_container_name(user_id)).exec_run(_RECONNECT_DATA)


def run_gateway(user_id: int, username: str, password: str) -> Container:
    """Replace the user's Gateway with one logging in as these credentials."""

    stop_gateway(user_id)
    return docker.from_env().containers.run(
        _IMAGE,
        ["sh", "-c", _COMMAND],
        name=_container_name(user_id),
        detach=True,
        environment={
            "TWS_USERID": username,
            "TWS_PASSWORD": password,
            "TRADING_MODE": "paper",
            "READ_ONLY_API": "no",
            # A daily restart keeps the session alive without a fresh two-factor approval.
            "AUTO_RESTART_TIME": "11:59 PM",
            "TWOFA_TIMEOUT_ACTION": "restart",
            # IBKR keeps one session per username, and this one takes it back from any other login.
            "EXISTING_SESSION_DETECTED_ACTION": "primary",
        },
        ports={f"{_PAPER_API_PORT}/tcp": ("127.0.0.1", _FIRST_HOST_PORT + user_id)},
        network=_network(),
        restart_policy={"Name": "unless-stopped"},
    )


def stop_gateway(user_id: int) -> None:
    try:
        docker.from_env().containers.get(_container_name(user_id)).remove(force=True)
    except NotFound:
        pass


def login_failure(user_id: int) -> Notice | None:
    """Why the user's Gateway failed its latest login, if that login failed."""

    try:
        container = docker.from_env().containers.get(_container_name(user_id))
    except NotFound:
        return None
    logs = container.logs().decode(errors="replace")
    dialogs = _failures(logs)
    # The daily restart logs in again within the same container, so only the last outcome counts.
    if not dialogs or logs.rfind(_LOGGED_IN) > dialogs[-1][0]:
        return None
    return _failure(dialogs[-1][1])


def _wait_for_login(container: Container) -> None:
    deadline = time.monotonic() + _LOGIN_SECONDS
    while time.monotonic() < deadline:
        logs = container.logs().decode(errors="replace")
        if _LOGGED_IN in logs:
            return
        if dialogs := _failures(logs):
            raise Refused(HTTPStatus.BAD_REQUEST, _failure(dialogs[0][1]))
        time.sleep(1)
    raise Refused(HTTPStatus.BAD_REQUEST, notice("ibkr_login_timeout"))


def _failures(logs: str) -> list[tuple[int, str]]:
    """Where each failure dialog in the logs opened, and its text pane's HTML."""

    return [
        (dialog.start(), pane.group(1))
        for dialog in _FAILED_DIALOG.finditer(logs)
        if (pane := _PANE.search(dialog.group(1)))
    ]


def _failure(dialog: str) -> Notice:
    """Say whether IBKR refused the credentials or could not be reached, from its dialog's HTML."""

    message = " ".join(BeautifulSoup(dialog, "html.parser").get_text(" ").split())
    if "Invalid username or password" in message:
        return notice("ibkr_credentials_rejected")
    # IBKR words its own refusals; a Java exception means the connection itself failed.
    if "Exception" in message:
        return notice("ibkr_unreachable", message=message)
    return notice("ibkr_login_failed", message=message)


def _network() -> str | None:
    return load_settings().gateway_network


def _container_name(user_id: int) -> str:
    return f"tragent-gateway-{user_id}"
