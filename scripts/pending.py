"""Review agent proposals.  uv run python -m scripts.pending list|show|approve|reject [ID]"""

import argparse
import difflib
import sys
from pathlib import Path

from app.db import Settings, connect, init_schema
from app.embeddings import GeminiEmbedder
from app.proposals import ProposalError, approve, get_pending, list_pending, reject


def _show(conn, vault: Path | None, pid: str) -> None:
    p = get_pending(conn, pid)
    print(f"{p.id}  [{p.status}]  {p.action} {p.path}")
    print(f"from: {p.agent}   at: {p.created_at:%Y-%m-%d %H:%M}")
    if p.reason:
        print(f"reason: {p.reason}")
    print("-" * 60)
    current = vault / p.path if vault else None
    if p.action == "update" and current and current.exists():
        diff = difflib.unified_diff(
            current.read_text(encoding="utf-8").splitlines(),
            p.content.splitlines(),
            "current",
            "proposed",
            lineterm="",
        )
        print("\n".join(diff) or "(no differences)")
    else:
        print(p.content)


def main() -> None:
    ap = argparse.ArgumentParser(prog="scripts.pending")
    ap.add_argument("command", choices=["list", "show", "approve", "reject"])
    ap.add_argument(
        "id", nargs="?", help="proposal id (first 4+ characters are enough)"
    )
    args = ap.parse_args()
    if args.command != "list" and not args.id:
        ap.error(f"{args.command} needs an id")

    vault_setting = Settings().vault_path
    vault = Path(vault_setting).expanduser() if vault_setting else None
    conn = connect()
    try:
        init_schema(conn)
        if args.command == "list":
            rows = list_pending(conn)
            if not rows:
                print("nothing pending")
            for p in rows:
                print(
                    f"{p.id[:8]}  {p.action:<6} {p.path}  (from {p.agent}, {p.created_at:%Y-%m-%d %H:%M})"
                )
        elif args.command == "show":
            _show(conn, vault, args.id)
        elif args.command == "approve":
            if vault is None or not vault.is_dir():
                sys.exit("VAULT_PATH is not set to an existing folder (see .env)")
            p = approve(conn, GeminiEmbedder(), vault, args.id)
            conn.commit()
            print(
                f"approved {p.id[:8]}: wrote {p.path} to the vault and made it searchable"
            )
            print("remember to commit it in your vault repo")
        else:
            p = reject(conn, args.id)
            conn.commit()
            print(f"rejected {p.id[:8]} ({p.path})")
    except ProposalError as e:
        conn.rollback()
        sys.exit(f"error: {e}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
