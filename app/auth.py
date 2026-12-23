import hmac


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
