from pathlib import Path

import psycopg

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def migrate(conn: psycopg.Connection) -> list[str]:
    """Apply pending migrations in filename order, one transaction each. Returns filenames applied."""
    conn.execute("create table if not exists schema_migrations"
                 " (filename text primary key, applied_at timestamptz not null default now())")
    conn.commit()
    done = {r[0] for r in conn.execute("select filename from schema_migrations")}
    conn.commit()  # close the implicit read transaction so each transaction() below really commits
    applied = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name in done:
            continue
        with conn.transaction():
            conn.execute(path.read_text())
            conn.execute("insert into schema_migrations (filename) values (%s)", (path.name,))
        applied.append(path.name)
    return applied
