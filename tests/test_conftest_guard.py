import pytest

from tests.conftest import assert_test_database


def test_refuses_to_wipe_a_non_test_database():
    with pytest.raises(RuntimeError):
        assert_test_database("postgresql://filings:filings@localhost:5433/filings")
    assert_test_database("postgresql://filings:filings@localhost:5433/filings_test")
