from app.db import connect, init_schema

if __name__ == "__main__":
    with connect() as conn:
        init_schema(conn)
    print("schema ready")
