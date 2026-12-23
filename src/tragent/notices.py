"""Sentences the Web app words in the reader's language, sent as a code and its parameters."""

from typing import TypedDict


class Notice(TypedDict):
    """One sentence for the user, as a stable code and the facts it names."""

    code: str
    params: dict[str, str | int | float]


def notice(code: str, **params: str | int | float) -> Notice:
    return Notice(code=code, params=params)


class Refused(Exception):
    """A request the application turns down; the API answers with this status and notice."""

    def __init__(self, status_code: int, detail: Notice) -> None:
        super().__init__(detail["code"])
        self.status_code = status_code
        self.detail = detail
