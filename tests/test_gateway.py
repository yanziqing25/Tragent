"""Each user's IB Gateway container and what its login came to."""

from types import SimpleNamespace

import pytest
from docker.errors import NotFound

from tragent import gateway
from tragent.notices import Refused


def _docker(
    monkeypatch: pytest.MonkeyPatch, existing: set[str], logs: bytes = b""
) -> SimpleNamespace:
    """A Docker client whose new containers print these logs; records runs and removals."""

    calls = SimpleNamespace(runs=[], removed=[], executed=[])

    def get(name: str) -> SimpleNamespace:
        if name not in existing:
            raise NotFound(name)
        return SimpleNamespace(
            logs=lambda: logs,
            remove=lambda force: calls.removed.append(name),
            exec_run=lambda command: calls.executed.append((name, command)),
        )

    def run(_image: str, command: list[str], **kwargs: object) -> SimpleNamespace:
        calls.runs.append({"command": command, **kwargs})
        return SimpleNamespace(
            logs=lambda: logs, remove=lambda force: calls.removed.append(kwargs["name"])
        )

    client = SimpleNamespace(containers=SimpleNamespace(get=get, run=run))
    monkeypatch.setattr(gateway.docker, "from_env", lambda: client)
    return calls


def test_gateway_is_replaced_and_published_on_localhost(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _docker(monkeypatch, existing={"tragent-gateway-3"})

    gateway.run_gateway(3, "paperuser", "secret")
    gateway.stop_gateway(4)

    assert calls.removed == ["tragent-gateway-3"]
    (run,) = calls.runs
    assert run["name"] == "tragent-gateway-3"
    assert run["ports"] == {"4004/tcp": ("127.0.0.1", 4103)}
    assert run["network"] is None
    assert run["environment"]["TRADING_MODE"] == "paper"
    assert run["environment"]["TWS_USERID"] == "paperuser"
    assert run["restart_policy"] == {"Name": "unless-stopped"}
    assert "LogStructureWhen=open" in run["command"][-1]


def test_a_gateway_reconnects_its_market_data_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _docker(monkeypatch, existing={"tragent-gateway-3"})

    gateway.reconnect_data(3)

    assert calls.executed == [("tragent-gateway-3", "/home/ibgateway/ibc/reconnectdata.sh")]
    assert calls.removed == []


def _failed_login(message: str) -> bytes:
    """IBC's log of IBKR's failure dialog, laid out as IBC prints its window structure."""

    return f"""IBC: Click button: Paper Log In
IBC: detected dialog entitled: Gateway; event=Opened
IBC: Window structure for dialog entitled: Gateway; event=Opened

|   |   |   |   |   |   |   null(javax.swing.JTextPane){{JTextPane: <html>
  <head>

  </head>
  <body>
    {message}
  </body>
</html>
}}
|   |   |   |   OptionPane.buttonArea(javax.swing.JPanel)
IBC: GATEWAY
""".encode()


def test_a_gateway_that_logs_in_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _docker(
        monkeypatch,
        existing=set(),
        logs=b"IBC: Click button: Paper Log In\nIBC: Login has completed\n",
    )

    gateway.log_in(3, "paperuser", "secret")

    assert calls.removed == []


@pytest.mark.parametrize(
    ("dialog", "detail"),
    [
        (
            "Connection to server failed: Invalid username or password. Please check \n"
            "    the &quot;Caps Lock&quot; key; passwords are case sensitive.",
            {"code": "ibkr_credentials_rejected", "params": {}},
        ),
        (
            "Connection to server failed: Failed send NSMsg - \n"
            "    javax.net.ssl.SSLHandshakeException: Remote host terminated the handshake",
            {
                "code": "ibkr_unreachable",
                "params": {
                    "message": "Connection to server failed: Failed send NSMsg - "
                    "javax.net.ssl.SSLHandshakeException: Remote host terminated the handshake"
                },
            },
        ),
        (
            "Your account is locked.",
            {"code": "ibkr_login_failed", "params": {"message": "Your account is locked."}},
        ),
    ],
)
def test_a_failed_login_says_why_and_removes_the_gateway(
    monkeypatch: pytest.MonkeyPatch, dialog: str, detail: dict[str, object]
) -> None:
    calls = _docker(monkeypatch, existing=set(), logs=_failed_login(dialog))

    with pytest.raises(Refused) as failure:
        gateway.log_in(3, "paperuser", "secret")

    assert failure.value.detail == detail
    assert calls.removed == ["tragent-gateway-3"]


def test_a_gateway_takes_its_session_back_from_another_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _docker(
        monkeypatch,
        existing=set(),
        logs=b"IBC: detected dialog entitled: Existing session detected; event=Opened\n"
        b"IBC: Login has completed\n",
    )

    gateway.log_in(3, "paperuser", "secret")

    assert calls.removed == []


_REFUSED = "Connection to server failed: Invalid username or password."


_RESTART_NOTICE = b"""2026-12-04 14:02:43:291 IBC: Window structure for dialog entitled: IBKR Gateway; event=Opened

|   |   |   |   null(feature.messages.bR){JOptionPane: <html><p>You have elected to restart daily.</p>
|   |   |   |   |   null(jutils.ew){JTextPane: <html>
  <body>You have elected to have your trading platform restart automatically.</body>
</html>
}

2026-12-04 14:02:43:292 IBC: Click button: OK
2026-12-04 14:02:44:001 IBC: Window structure for frame entitled: IBKR Gateway; event=Opened
|   |   null(javax.swing.JTextPane){JTextPane: <html><body>Invalid username or password.</body></html>}
"""


_UNREACHABLE = "Connection to server failed: javax.net.ssl.SSLHandshakeException: terminated"


@pytest.mark.parametrize(
    ("logs", "code"),
    [
        (b"IBC: Login has completed\n", None),
        (_failed_login(_REFUSED) + b"IBC: Login has completed\n", None),
        (b"IBC: Login has completed\n" + _failed_login(_REFUSED), "ibkr_credentials_rejected"),
        (_failed_login(_REFUSED) + _failed_login(_UNREACHABLE), "ibkr_unreachable"),
        # The notice of the daily restart and the main window are not failed logins.
        (b"IBC: Login has completed\n" + _RESTART_NOTICE, None),
    ],
)
def test_only_the_latest_login_of_a_gateway_counts_as_failed(
    monkeypatch: pytest.MonkeyPatch, logs: bytes, code: str | None
) -> None:
    _docker(monkeypatch, existing={"tragent-gateway-3"}, logs=logs)

    failure = gateway.login_failure(3)

    assert (failure["code"] if failure else None) == code


def test_a_missing_gateway_has_no_login_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    _docker(monkeypatch, existing=set())

    assert gateway.login_failure(3) is None


def test_a_failed_reconnect_keeps_the_gateway_for_the_broker_to_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _docker(monkeypatch, existing=set(), logs=_failed_login(_REFUSED))

    with pytest.raises(Refused) as failure:
        gateway.reconnect(3, "paperuser", "secret")

    assert failure.value.detail == {"code": "ibkr_credentials_rejected", "params": {}}
    assert calls.removed == []


def test_on_a_network_the_broker_reaches_a_gateway_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gateway, "_network", lambda: "tragent_default")

    assert gateway.gateway_address(3) == ("tragent-gateway-3", 4004)
