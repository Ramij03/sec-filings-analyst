from filings.db.migrate import migrate


def test_migrate_creates_schema_and_is_idempotent(raw_test_conn):
    applied = migrate(raw_test_conn)
    assert applied == ["001_init.sql", "002_embedding_model.sql", "003_serving.sql"]
    tables = {r[0] for r in raw_test_conn.execute(
        "select table_name from information_schema.tables where table_schema='public'")}
    assert {"companies", "filings", "facts", "chunks", "query_log",
            "answer_cache", "schema_migrations"} <= tables
    assert migrate(raw_test_conn) == []


def test_migrate_commits_so_other_connections_see_schema(raw_test_conn):
    from tests.conftest import TEST_DB
    from filings.db.connection import connect

    migrate(raw_test_conn)
    raw_test_conn.close()
    with connect(TEST_DB) as other:  # registering the vector type needs the committed extension
        assert other.execute("select count(*) from schema_migrations").fetchone()[0] == 3
