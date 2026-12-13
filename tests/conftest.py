"""pytest configuration: keep temporary files inside the project.

pytest's default base temporary directory is under /tmp.  Unless --basetemp is given, it is set
to $MARTHE_TEST_TMP or to ``code/.pytest_tmp`` (emptied by pytest at the start of each run).
"""
import os

import pytest

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """Default --basetemp inside the code directory."""
    if not config.option.basetemp:
        config.option.basetemp = os.environ.get("MARTHE_TEST_TMP") or os.path.join(CODE, ".pytest_tmp")
