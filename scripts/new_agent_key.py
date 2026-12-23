import re
import secrets
import sys


def main() -> None:
    names = sys.argv[1:]
    if not names:
        sys.exit("usage: uv run python -m scripts.new_agent_key NAME [NAME ...]")
    pairs = []
    for name in names:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            sys.exit(f"bad agent name {name!r}: use lowercase letters, digits, - or _")
        pairs.append(f"{name}:{secrets.token_urlsafe(32)}")
    print("AGENT_KEYS=" + ",".join(pairs))


if __name__ == "__main__":
    main()
