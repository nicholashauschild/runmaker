"""Shared pytest fixtures for the RunMaker test suite."""

from pathlib import Path

import osmnx as ox
import pytest

_FIXTURES_DIR = Path(__file__).parent / "fixtures" / "graphs"


@pytest.fixture(scope="session")
def boston_graph():
    """Load the pre-saved Boston Common walk graph (no network required).

    The fixture graph covers a ~600 m radius around Boston Common
    (42.3554, -71.0655) and is large enough for route tests targeting
    distances up to ~900 m.

    Scope is ``session`` so the file is only read once per test run.
    """
    return ox.load_graphml(_FIXTURES_DIR / "boston_common.graphml")
