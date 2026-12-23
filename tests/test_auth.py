from app.auth import agent_for_key, parse_agent_keys

RAW = "claude-code:abc123,muse:def456"


def test_parse_agent_keys():
    assert parse_agent_keys(RAW) == {"abc123": "claude-code", "def456": "muse"}


def test_parse_ignores_blanks_and_malformed():
    assert parse_agent_keys(" ,noColon, :nokeyname,name: ") == {}


def test_known_key_returns_agent_name():
    assert agent_for_key(RAW, "def456") == "muse"


def test_unknown_or_empty_key_is_rejected():
    assert agent_for_key(RAW, "nope") is None
    assert agent_for_key(RAW, "") is None
    assert agent_for_key("", "") is None
