"""Unit tests for backend/services/route_generator.py."""

from unittest.mock import MagicMock, patch

import pytest

from backend.services.route_generator import RouteGeneratorService


# ── Helpers ────────────────────────────────────────────────────────


def _make_graph(nodes: dict[int, tuple[float, float]]) -> MagicMock:
    """Build a minimal graph mock with node lat/lon attributes.

    Args:
        nodes: Mapping of node_id -> (lat, lon).

    Returns:
        A MagicMock whose ``.nodes[id]`` returns ``{"y": lat, "x": lon}``.
    """
    graph = MagicMock()
    graph.nodes = {nid: {"y": lat, "x": lon} for nid, (lat, lon) in nodes.items()}
    return graph


@pytest.fixture
def service() -> RouteGeneratorService:
    """Return a fresh RouteGeneratorService."""
    return RouteGeneratorService()


# ── _straight_line_distance ────────────────────────────────────────


class TestStraightLineDistance:
    """Tests for the Haversine helper."""

    def test_same_point_is_zero(self):
        d = RouteGeneratorService._straight_line_distance(42.0, -71.0, 42.0, -71.0)
        assert d == pytest.approx(0.0)

    def test_known_distance(self):
        # Boston Common → MIT — roughly 2.4 km straight line.
        d = RouteGeneratorService._straight_line_distance(
            42.3554, -71.0655, 42.3601, -71.0942
        )
        assert 2_000 < d < 3_000


# ── _nodes_to_coords ───────────────────────────────────────────────


class TestNodesToCoords:
    """Tests for the node-ID-to-coordinate converter."""

    def test_converts_node_ids_to_lat_lon(self):
        graph = _make_graph({1: (42.0, -71.0), 2: (43.0, -72.0)})
        coords = RouteGeneratorService._nodes_to_coords(graph, [1, 2])
        assert coords == [(42.0, -71.0), (43.0, -72.0)]

    def test_order_is_preserved(self):
        graph = _make_graph({10: (1.0, 2.0), 20: (3.0, 4.0), 30: (5.0, 6.0)})
        coords = RouteGeneratorService._nodes_to_coords(graph, [30, 10, 20])
        assert coords[0] == (5.0, 6.0)
        assert coords[1] == (1.0, 2.0)


# ── _build_loop ────────────────────────────────────────────────────


class TestBuildLoop:
    """Tests for RouteGeneratorService._build_loop()."""

    def test_loop_combines_out_and_back_paths(self, service: RouteGeneratorService):
        """The loop result is path_out + path_back with no duplicate mid-node."""
        graph = _make_graph(
            {
                0: (42.0, -71.0),  # start
                1: (42.1, -71.0),  # intermediate out
                2: (42.2, -71.0),  # turnaround
                3: (42.1, -71.1),  # intermediate back
            }
        )
        distance_meters = 4000.0
        # lengths: 0→2 = half = 2000 (within 45–55 % of 4000)
        lengths = {0: 0, 1: 1000, 2: 2000, 3: 3000}

        with (
            patch(
                "backend.services.route_generator.nx.single_source_dijkstra_path_length",
                return_value=lengths,
            ),
            patch("backend.services.route_generator.nx.shortest_path") as mock_sp,
        ):
            # out: 0 → 2; back: 2 → 0
            mock_sp.side_effect = [[0, 1, 2], [2, 3, 0]]
            coords = service._build_loop(graph, 0, 42.0, -71.0, distance_meters)

        # Expect: nodes [0, 1, 2, 3, 0] → 5 coordinate pairs
        assert len(coords) == 5
        assert coords[0] == (42.0, -71.0)  # start
        assert coords[-1] == (42.0, -71.0)  # back at start

    def test_loop_raises_500_when_no_candidates(self, service: RouteGeneratorService):
        """HTTPException 500 is raised when no turnaround candidates exist."""
        from fastapi import HTTPException

        graph = _make_graph({0: (42.0, -71.0), 1: (43.0, -72.0)})
        # Neither node is in the 45–55 % band for 10 km target.
        lengths = {0: 0, 1: 9500}  # 9500 / 10000 = 95 % — too far

        with patch(
            "backend.services.route_generator.nx.single_source_dijkstra_path_length",
            return_value=lengths,
        ):
            with pytest.raises(HTTPException) as exc_info:
                service._build_loop(graph, 0, 42.0, -71.0, 10_000)

        assert exc_info.value.status_code == 500

    def test_loop_picks_most_distant_turnaround(self, service: RouteGeneratorService):
        """The turnaround node that maximises straight-line distance is chosen."""
        graph = _make_graph(
            {
                0: (42.0, -71.0),  # start
                10: (42.01, -71.0),  # candidate A — close to start
                11: (42.05, -71.0),  # candidate B — far from start
            }
        )
        distance_meters = 4000.0
        # Both candidates in the 45–55 % band.
        lengths = {0: 0, 10: 1900, 11: 2100}

        with (
            patch(
                "backend.services.route_generator.nx.single_source_dijkstra_path_length",
                return_value=lengths,
            ),
            patch("backend.services.route_generator.nx.shortest_path") as mock_sp,
        ):
            mock_sp.side_effect = [[0, 11], [11, 0]]
            service._build_loop(graph, 0, 42.0, -71.0, distance_meters)

        # First shortest_path call should target node 11 (the distant one).
        first_call_args = mock_sp.call_args_list[0]
        assert first_call_args.args[2] == 11


# ── _build_point_to_point ─────────────────────────────────────────


class TestBuildPointToPoint:
    """Tests for RouteGeneratorService._build_point_to_point()."""

    def test_point_to_point_returns_single_directed_path(
        self, service: RouteGeneratorService
    ):
        """A p2p route is a single path from start to an endpoint."""
        graph = _make_graph(
            {
                0: (42.0, -71.0),
                1: (42.1, -71.0),
                2: (42.3, -71.0),  # endpoint — maximally far
            }
        )
        distance_meters = 5000.0
        lengths = {0: 0, 1: 2000, 2: 4800}  # 2 is in 90–110 % band

        with (
            patch(
                "backend.services.route_generator.nx.single_source_dijkstra_path_length",
                return_value=lengths,
            ),
            patch(
                "backend.services.route_generator.nx.shortest_path",
                return_value=[0, 1, 2],
            ),
        ):
            coords = service._build_point_to_point(
                graph, 0, 42.0, -71.0, distance_meters
            )

        assert len(coords) == 3
        assert coords[0] == (42.0, -71.0)
        assert coords[-1] == (42.3, -71.0)

    def test_point_to_point_raises_500_when_no_candidates(
        self, service: RouteGeneratorService
    ):
        """HTTPException 500 is raised when no valid endpoint candidates exist."""
        from fastapi import HTTPException

        graph = _make_graph({0: (42.0, -71.0), 1: (42.1, -71.0)})
        lengths = {0: 0, 1: 500}  # 500 / 5000 = 10 % — way out of range

        with patch(
            "backend.services.route_generator.nx.single_source_dijkstra_path_length",
            return_value=lengths,
        ):
            with pytest.raises(HTTPException) as exc_info:
                service._build_point_to_point(graph, 0, 42.0, -71.0, 5000)

        assert exc_info.value.status_code == 500

    def test_distance_filter_selects_correct_range(
        self, service: RouteGeneratorService
    ):
        """Only nodes within 90–110 % of target distance are candidates."""
        graph = _make_graph(
            {
                0: (42.0, -71.0),
                1: (42.1, -71.0),  # 80 % — excluded
                2: (42.2, -71.0),  # 100 % — included
                3: (42.3, -71.0),  # 120 % — excluded
            }
        )
        distance_meters = 5000.0
        lengths = {0: 0, 1: 4000, 2: 5000, 3: 6000}

        with (
            patch(
                "backend.services.route_generator.nx.single_source_dijkstra_path_length",
                return_value=lengths,
            ),
            patch("backend.services.route_generator.nx.shortest_path") as mock_sp,
        ):
            mock_sp.return_value = [0, 2]
            service._build_point_to_point(graph, 0, 42.0, -71.0, distance_meters)

        target_node = mock_sp.call_args.args[2]
        assert target_node == 2  # only node 2 is in range
