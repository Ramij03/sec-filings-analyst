from filings.db.migrate import migrate


def test_migrate_creates_schema_and_is_idempotent(raw_test_conn):
    applied = migrate(raw_test_conn)
    assert applied == ["001_init.sql"]
    tables = {r[0] for r in raw_test_conn.execute(
        "select table_name from information_schema.tables where table_schema='public'")}
    assert {"companies", "filings", "facts", "chunks", "query_log",
            "answer_cache", "schema_migrations"} <= tables
    assert migrate(raw_test_conn) == []
