import psycopg
from pgvector.psycopg import register_vector as _register_vector


def connect(url: str, register_vector: bool = True) -> psycopg.Connection:
    """Open a connection (autocommit off). register_vector=False before the vector extension exists."""
    conn = psycopg.connect(url)
    if register_vector:
        _register_vector(conn)
    return conn
