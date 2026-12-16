import os
from urllib.parse import urlparse

import pytest
from dotenv import load_dotenv

from filings.db.connection import connect
from filings.db.migrate import migrate

load_dotenv()
TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql://filings:filings@localhost:5433/filings_test")


def assert_test_database(url: str) -> None:
    """The fixtures drop the whole public schema: refuse anything that is not clearly a test database."""
    if not urlparse(url).path.rstrip("/").endswith("_test"):
        raise RuntimeError(f"refusing to wipe {urlparse(url).path!r}: TEST_DATABASE_URL must name a *_test database")


@pytest.fixture
def raw_test_conn():
    assert_test_database(TEST_DB)
    conn = connect(TEST_DB, register_vector=False)
    conn.execute("drop schema public cascade; create schema public")
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture(scope="session")
def _migrated():
    assert_test_database(TEST_DB)
    conn = connect(TEST_DB, register_vector=False)
    conn.execute("drop schema public cascade; create schema public")
    conn.commit()
    migrate(conn)
    conn.close()


@pytest.fixture
def db(_migrated):
    conn = connect(TEST_DB)
    tables = [r[0] for r in conn.execute(
        "select tablename from pg_tables where schemaname='public' and tablename <> 'schema_migrations'")]
    conn.execute(f"truncate {', '.join(tables)} cascade")
    conn.commit()
    yield conn
    conn.rollback()
    conn.close()


@pytest.fixture
def seeded_db(db):
    from filings.ingest.pipeline import ingest
    from tests.fakes import FakeEdgar, FakeEmbedder

    ingest(["AAPL", "JPM"], 3, FakeEdgar(), FakeEmbedder(), db)
    return db
