import argparse
from pathlib import Path

from app.db import Settings, connect, init_schema
from app.embeddings import GeminiEmbedder
from app.ingest import ingest_vault


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest a Markdown vault into Postgres."
    )
    parser.add_argument("--vault", help="vault folder (default: VAULT_PATH from .env)")
    parser.add_argument(
        "--no-prune", action="store_true", help="keep notes whose files are gone"
    )
    args = parser.parse_args()

    vault_arg = args.vault or Settings().vault_path
    if not vault_arg:
        parser.error("no vault: pass --vault or set VAULT_PATH in .env")
    vault = Path(vault_arg).expanduser()

    with connect() as conn:
        init_schema(conn)
        r = ingest_vault(conn, GeminiEmbedder(), vault, prune=not args.no_prune)
    print(
        f"added {r.added}, updated {r.updated}, skipped {r.skipped}, removed {r.removed}"
    )


if __name__ == "__main__":
    main()
