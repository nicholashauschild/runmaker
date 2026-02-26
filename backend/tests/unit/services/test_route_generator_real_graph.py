"""Real-graph tests for RouteGeneratorService.

These tests use a pre-saved OSMnx GraphML fixture (no network access) and
call _generate_sync with the real graph substituted for the downloaded one.
They exercise the full routing algorithm — Dijkstra, candidate filtering,
path construction — without any mocking of internal logic.

Fixture graph: ~600 m radius walk graph centred on Boston Common (42.3554, -71.0655).
Test distances are sized to fit comfortably within that graph.
"""

from unittest.mock import patch

import pytest

from backend.models.route import RouteType
from backend.services.route_generator import RouteGeneratorService

# Start point — centre of the fixture graph.
START_LAT = 42.3554
START_LON = -71.0655

# Geographic bounds of the fixture graph (used to sanity-check output coords).
# These are loose — just checking we didn't wander to a different city.
LAT_MIN, LAT_MAX = 42.34, 42.37
LON_MIN, LON_MAX = -71.09, -71.05


@pytest.fixture
def service() -> RouteGeneratorService:
    """Return a fresh RouteGeneratorService."""
    return RouteGeneratorService()


def _all_coords_in_bounds(coords: list[tuple[float, float]]) -> bool:
    """Return True if every coordinate pair falls within the expected bounding box."""
    return all(
        LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX
        for lat, lon in coords
    )


class TestLoopRouteRealGraph:
    """Loop route generation against the real Boston Common graph."""

    def _run(self, service, boston_graph, distance_meters: float):
        """Run _generate_sync with the fixture graph substituted for the download."""
        with patch(
            "backend.services.route_generator.ox.graph_from_point",
            return_value=boston_graph,
        ):
            return service._generate_sync(
                START_LAT, START_LON, distance_meters, RouteType.LOOP
            )

    def test_loop_returns_nonempty_coordinate_list(self, service, boston_graph):
        """A loop route produces at least three coordinate pairs."""
        coords = self._run(service, boston_graph, 800.0)
        assert len(coords) >= 3

    def test_loop_all_elements_are_lat_lon_pairs(self, service, boston_graph):
        """Every element is a two-tuple of floats."""
        coords = self._run(service, boston_graph, 800.0)
        for item in coords:
            assert len(item) == 2
            assert all(isinstance(v, float) for v in item)

    def test_loop_starts_and_ends_at_same_node(self, service, boston_graph):
        """A loop route returns to its start node."""
        coords = self._run(service, boston_graph, 800.0)
        assert coords[0] == coords[-1]

    def test_loop_start_coord_is_near_input_point(self, service, boston_graph):
        """The first coordinate is geographically close to the requested start."""
        coords = self._run(service, boston_graph, 800.0)
        start_lat, start_lon = coords[0]
        dist = RouteGeneratorService._straight_line_distance(
            START_LAT, START_LON, start_lat, start_lon
        )
        # Nearest node should be within 100 m of the requested start.
        assert dist < 100

    def test_loop_all_coords_within_expected_bounds(self, service, boston_graph):
        """All coordinates lie within the Boston Common bounding box."""
        coords = self._run(service, boston_graph, 800.0)
        assert _all_coords_in_bounds(coords)

    def test_loop_raises_when_distance_too_large_for_graph(
        self, service, boston_graph
    ):
        """A distance that puts the turnaround outside the graph raises HTTP 500."""
        from fastapi import HTTPException

        # 10 km loop needs a turnaround at ~5 km — far beyond the 600 m fixture.
        with pytest.raises(HTTPException) as exc_info:
            self._run(service, boston_graph, 10_000.0)
        assert exc_info.value.status_code == 500


class TestPointToPointRouteRealGraph:
    """Point-to-point route generation against the real Boston Common graph."""

    def _run(self, service, boston_graph, distance_meters: float):
        with patch(
            "backend.services.route_generator.ox.graph_from_point",
            return_value=boston_graph,
        ):
            return service._generate_sync(
                START_LAT, START_LON, distance_meters, RouteType.POINT_TO_POINT
            )

    def test_p2p_returns_nonempty_coordinate_list(self, service, boston_graph):
        """A p2p route produces at least two coordinate pairs."""
        coords = self._run(service, boston_graph, 500.0)
        assert len(coords) >= 2

    def test_p2p_all_elements_are_lat_lon_pairs(self, service, boston_graph):
        """Every element is a two-tuple of floats."""
        coords = self._run(service, boston_graph, 500.0)
        for item in coords:
            assert len(item) == 2
            assert all(isinstance(v, float) for v in item)

    def test_p2p_does_not_return_to_start(self, service, boston_graph):
        """A p2p route ends somewhere different from its start node."""
        coords = self._run(service, boston_graph, 500.0)
        assert coords[0] != coords[-1]

    def test_p2p_start_coord_is_near_input_point(self, service, boston_graph):
        """The first coordinate is close to the requested start."""
        coords = self._run(service, boston_graph, 500.0)
        start_lat, start_lon = coords[0]
        dist = RouteGeneratorService._straight_line_distance(
            START_LAT, START_LON, start_lat, start_lon
        )
        assert dist < 100

    def test_p2p_all_coords_within_expected_bounds(self, service, boston_graph):
        """All coordinates lie within the Boston Common bounding box."""
        coords = self._run(service, boston_graph, 500.0)
        assert _all_coords_in_bounds(coords)

    def test_p2p_raises_when_distance_too_large_for_graph(
        self, service, boston_graph
    ):
        """A distance that puts the endpoint outside the graph raises HTTP 500."""
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            self._run(service, boston_graph, 10_000.0)
        assert exc_info.value.status_code == 500
