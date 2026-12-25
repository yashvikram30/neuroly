import hashlib
import hmac
from typing import Annotated

from fastapi import Cookie, Depends, Header, HTTPException

from app.db import Settings

VIEWER_COOKIE_NAME = "neuroly_viewer"


def parse_agent_keys(raw: str) -> dict[str, str]:
    """'claude-code:abc,muse:def' -> {'abc': 'claude-code', 'def': 'muse'}"""
    keys: dict[str, str] = {}
    for pair in raw.split(","):
        name, _, key = pair.strip().partition(":")
        if name and key:
            keys[key] = name
    return keys


def agent_for_key(raw_keys: str, presented: str) -> str | None:
    """Return the agent name for a presented key, or None if it's unknown."""
    found = None
    for key, name in parse_agent_keys(raw_keys).items():
        if hmac.compare_digest(key.encode(), presented.encode()):
            found = name
    return found


def agent_from_header(raw_keys: str, authorization: str | None) -> str | None:
    """'Bearer <key>' header value -> agent name, or None."""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    return agent_for_key(raw_keys, token.strip())


def get_agent_keys() -> str:
    return Settings().agent_keys


def require_agent(
    raw_keys: Annotated[str, Depends(get_agent_keys)],
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    """FastAPI dependency: returns the calling agent's name or raises 401."""
    scheme, _, token = (authorization or "").partition(" ")
    agent = (
        agent_for_key(raw_keys, token.strip()) if scheme.lower() == "bearer" else None
    )
    if agent is None:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return agent


def get_viewer_token() -> str:
    return Settings().viewer_token


def viewer_cookie_value(token: str) -> str:
    """Derive the cookie value from VIEWER_TOKEN so the raw token isn't stored in cookies."""
    return hmac.new(
        token.encode(), b"neuroly-viewer-session", hashlib.sha256
    ).hexdigest()


def verify_viewer_token(expected: str, presented: str | None) -> bool:
    if not expected or not presented:
        return False
    return hmac.compare_digest(expected.encode(), presented.encode())


def require_viewer(
    expected: Annotated[str, Depends(get_viewer_token)],
    session: Annotated[str | None, Cookie(alias=VIEWER_COOKIE_NAME)] = None,
) -> None:
    """FastAPI dependency: requires a valid viewer session cookie."""
    if not expected or not session:
        raise HTTPException(status_code=401, detail="Viewer authentication required")
    valid = viewer_cookie_value(expected)
    if not hmac.compare_digest(valid.encode(), session.encode()):
        raise HTTPException(status_code=401, detail="Viewer authentication required")
