"""Unit tests for backend/services/route_generator.py."""

from unittest.mock import MagicMock, patch

import httpx
import networkx as nx
import pytest
from fastapi import HTTPException

from backend.models.route import ElevationPreference, PedestrianPaths, SurfacePreference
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


# ── generate ───────────────────────────────────────────────────────


class TestGenerate:
    """Tests for the async generate() wrapper."""

    async def test_http_exception_is_reraised(self, service: RouteGeneratorService):
        """An HTTPException raised by _generate_sync propagates unchanged."""
        exc = HTTPException(status_code=500, detail="sync error")
        with patch.object(service, "_generate_sync", side_effect=exc):
            with pytest.raises(HTTPException) as exc_info:
                await service.generate(42.0, -71.0, 5000.0, MagicMock())
        assert exc_info.value.status_code == 500
        assert exc_info.value is exc

    async def test_generic_exception_becomes_500(self, service: RouteGeneratorService):
        """A non-HTTP exception raised by _generate_sync is wrapped in a 500."""
        with patch.object(service, "_generate_sync", side_effect=ValueError("boom")):
            with pytest.raises(HTTPException) as exc_info:
                await service.generate(42.0, -71.0, 5000.0, MagicMock())
        assert exc_info.value.status_code == 500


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
        # lengths: 0→2 = 2000 (exactly 50 % of 4000, within 40–50 % band)
        lengths = {0: 0, 1: 1000, 2: 2000, 3: 3000}

        with (
            patch(
                "backend.services.route_generator.nx.single_source_dijkstra_path_length",
                return_value=lengths,
            ),
            patch("backend.services.route_generator.nx.shortest_path") as mock_sp,
            patch(
                "backend.services.route_generator.RouteGeneratorService._penalize_edges"
            ),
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
        # Neither node is in the 40–50 % band for 10 km target.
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
        # Both candidates in the 40–50 % band (40 % = 1600, 50 % = 2000).
        lengths = {0: 0, 10: 1700, 11: 1900}

        with (
            patch(
                "backend.services.route_generator.nx.single_source_dijkstra_path_length",
                return_value=lengths,
            ),
            patch("backend.services.route_generator.nx.shortest_path") as mock_sp,
            patch(
                "backend.services.route_generator.RouteGeneratorService._penalize_edges"
            ),
        ):
            mock_sp.side_effect = [[0, 11], [11, 0]]
            service._build_loop(graph, 0, 42.0, -71.0, distance_meters)

        # First shortest_path call should target node 11 (the distant one).
        first_call_args = mock_sp.call_args_list[0]
        assert first_call_args.args[2] == 11


# ── _penalize_edges ────────────────────────────────────────────────


def _make_digraph() -> nx.MultiDiGraph:
    """Build a small bidirectional MultiDiGraph with three nodes.

    Edges: 0↔1 and 1↔2, each with ``length=100.0``.
    """
    g = nx.MultiDiGraph()
    for i in range(3):
        g.add_node(i, y=float(i), x=float(i))
    g.add_edge(0, 1, length=100.0)
    g.add_edge(1, 0, length=100.0)
    g.add_edge(1, 2, length=100.0)
    g.add_edge(2, 1, length=100.0)
    return g


class TestPenalizeEdges:
    """Tests for RouteGeneratorService._penalize_edges()."""

    def test_forward_edges_are_penalized(self):
        """The forward edge on the path has its length multiplied by the penalty."""
        g = _make_digraph()
        RouteGeneratorService._penalize_edges(g, [0, 1])
        assert g[0][1][0]["length"] == pytest.approx(1000.0)

    def test_reverse_edges_are_penalized(self):
        """The reverse edge on the path also has its length multiplied."""
        g = _make_digraph()
        RouteGeneratorService._penalize_edges(g, [0, 1])
        assert g[1][0][0]["length"] == pytest.approx(1000.0)

    def test_unrelated_edges_are_not_penalized(self):
        """Edges not on the path are left unchanged."""
        g = _make_digraph()
        RouteGeneratorService._penalize_edges(g, [0, 1])
        assert g[1][2][0]["length"] == pytest.approx(100.0)

    def test_penalty_multiplier_is_applied(self):
        """A custom penalty multiplier is respected."""
        g = _make_digraph()
        RouteGeneratorService._penalize_edges(g, [0, 1], penalty=5.0)
        assert g[0][1][0]["length"] == pytest.approx(500.0)

    def test_single_node_path_does_nothing(self):
        """A path with a single node has no edges to penalize."""
        g = _make_digraph()
        RouteGeneratorService._penalize_edges(g, [0])
        assert g[0][1][0]["length"] == pytest.approx(100.0)
        assert g[1][0][0]["length"] == pytest.approx(100.0)

    def test_graph_remains_fully_connected(self):
        """After penalization the graph is still connected end-to-end."""
        g = _make_digraph()
        RouteGeneratorService._penalize_edges(g, [0, 1])
        assert nx.has_path(g, 0, 2)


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


# ── _apply_route_preferences ───────────────────────────────────────


def _make_pref_graph(
    highway: str | list[str] = "residential",
    surface: str | list[str] = "",
    length: float = 100.0,
) -> nx.MultiDiGraph:
    """Build a three-node graph with a single edge carrying OSM-like attributes.

    Edges: 0→1→2, each with the supplied ``highway``, ``surface``, and ``length``.
    Reverse edges (1→0, 2→1) are also added so Dijkstra can traverse both ways.

    Args:
        highway: Value for the ``highway`` OSM tag (string or list).
        surface: Value for the ``surface`` OSM tag (string or list, empty = absent).
        length: Edge weight in metres.

    Returns:
        A ``nx.MultiDiGraph`` ready to be passed to ``_apply_route_preferences``.
    """
    g = nx.MultiDiGraph()
    for i in range(3):
        g.add_node(i, y=float(i), x=float(i))
    edge_attrs: dict = {"highway": highway, "length": length}
    if surface:
        edge_attrs["surface"] = surface
    for u, v in [(0, 1), (1, 0), (1, 2), (2, 1)]:
        g.add_edge(u, v, **edge_attrs)
    return g


class TestApplyRoutePreferences:
    """Tests for RouteGeneratorService._apply_route_preferences()."""

    def test_busy_road_is_penalized(self):
        """A primary highway with avoid_busy_roads=True gets a 5× length penalty."""
        g = _make_pref_graph(highway="primary")
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.ANY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=True,
        )
        assert g[0][1][0]["length"] == pytest.approx(500.0)

    def test_non_busy_road_unchanged(self):
        """A residential highway with avoid_busy_roads=True is not penalized."""
        g = _make_pref_graph(highway="residential")
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.ANY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=True,
        )
        assert g[0][1][0]["length"] == pytest.approx(100.0)

    def test_pedestrian_path_boosted(self):
        """A footway with pedestrian_paths=PREFER gets a 0.5× length reduction."""
        g = _make_pref_graph(highway="footway")
        RouteGeneratorService._apply_route_preferences(
            g, SurfacePreference.ANY, PedestrianPaths.PREFER, avoid_busy_roads=False
        )
        assert g[0][1][0]["length"] == pytest.approx(50.0)

    def test_pedestrian_path_no_preference_unchanged(self):
        """A footway with pedestrian_paths=NO_PREFERENCE is left at original length."""
        g = _make_pref_graph(highway="footway")
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.ANY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=False,
        )
        assert g[0][1][0]["length"] == pytest.approx(100.0)

    def test_unpaved_surface_penalized(self):
        """An edge with surface=gravel and PAVED_ONLY gets an 8× penalty."""
        g = _make_pref_graph(surface="gravel")
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.PAVED_ONLY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=False,
        )
        assert g[0][1][0]["length"] == pytest.approx(800.0)

    def test_likely_unpaved_highway_penalized(self):
        """A track highway with no surface tag and PAVED_ONLY gets a 4× penalty."""
        g = _make_pref_graph(highway="track")
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.PAVED_ONLY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=False,
        )
        assert g[0][1][0]["length"] == pytest.approx(400.0)

    def test_any_surface_leaves_unpaved_unchanged(self):
        """A gravel surface with surface_preference=ANY is not penalized."""
        g = _make_pref_graph(surface="gravel")
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.ANY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=False,
        )
        assert g[0][1][0]["length"] == pytest.approx(100.0)

    def test_multipliers_stack(self):
        """A primary+gravel edge with PAVED_ONLY+avoid_busy_roads gets 5×8=40× penalty."""
        g = _make_pref_graph(highway="primary", surface="gravel")
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.PAVED_ONLY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=True,
        )
        assert g[0][1][0]["length"] == pytest.approx(4000.0)

    def test_no_preferences_leaves_graph_unchanged(self):
        """With all neutral settings, no edge length is modified."""
        g = _make_pref_graph(highway="residential", surface="asphalt")
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.ANY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=False,
        )
        for _u, _v, data in g.edges(data=True):
            assert data["length"] == pytest.approx(100.0)

    def test_list_valued_highway_tag_handled(self):
        """OSMnx list-valued highway tags use the first element for classification."""
        g = _make_pref_graph(highway=["primary", "residential"])
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.ANY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=True,
        )
        # "primary" is the first element → 5× penalty applies
        assert g[0][1][0]["length"] == pytest.approx(500.0)

    def test_list_valued_surface_tag_handled(self):
        """OSMnx list-valued surface tags use the first element for classification."""
        g = _make_pref_graph(surface=["gravel", "dirt"])
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.PAVED_ONLY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=False,
        )
        # "gravel" is the first element → 8× penalty applies
        assert g[0][1][0]["length"] == pytest.approx(800.0)

    def test_graph_remains_connected(self):
        """After applying all penalties, a path still exists between end nodes."""
        g = _make_pref_graph(highway="primary", surface="gravel")
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.PAVED_ONLY,
            PedestrianPaths.PREFER,
            avoid_busy_roads=True,
        )
        assert nx.has_path(g, 0, 2)


# ── Elevation helpers ──────────────────────────────────────────────


def _make_grade_graph(grade: float = 0.0, length: float = 100.0) -> nx.MultiDiGraph:
    """Build a two-node graph with a pre-computed grade attribute on each edge.

    Edges: 0→1 (grade=grade) and 1→0 (grade=-grade), each with the given length.
    Simulates a graph where _add_edge_grades has already run.

    Args:
        grade: The slope of the 0→1 edge (rise/run).
        length: Edge length in metres.

    Returns:
        A ``nx.MultiDiGraph`` ready for ``_apply_elevation_preference``.
    """
    g = nx.MultiDiGraph()
    g.add_node(0, y=0.0, x=0.0)
    g.add_node(1, y=0.01, x=0.0)
    g.add_edge(0, 1, length=length, grade=grade)
    g.add_edge(1, 0, length=length, grade=-grade)
    return g


# ── _fetch_elevations ──────────────────────────────────────────────


class TestFetchElevations:
    """Tests for RouteGeneratorService._fetch_elevations()."""

    def test_elevations_set_on_nodes(self):
        """Elevation values from the API are stored on each node."""
        g = nx.MultiDiGraph()
        g.add_node(0, y=42.0, x=-71.0)
        g.add_node(1, y=42.1, x=-71.1)

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [{"elevation": 10.0}, {"elevation": 25.0}]
        }

        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.post.return_value = mock_response

        with patch(
            "backend.services.route_generator.httpx.Client", return_value=mock_client
        ):
            RouteGeneratorService._fetch_elevations(g)

        assert g.nodes[0]["elevation"] == 10.0
        assert g.nodes[1]["elevation"] == 25.0

    def test_network_error_does_not_raise(self):
        """A network error is swallowed; nodes have no elevation attribute."""
        g = nx.MultiDiGraph()
        g.add_node(0, y=42.0, x=-71.0)

        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.post.side_effect = httpx.RequestError("connection failed")

        with patch(
            "backend.services.route_generator.httpx.Client", return_value=mock_client
        ):
            RouteGeneratorService._fetch_elevations(g)  # must not raise

        assert "elevation" not in g.nodes[0]

    def test_non_200_response_does_not_raise(self):
        """A non-200 HTTP response is swallowed; nodes have no elevation attribute."""
        g = nx.MultiDiGraph()
        g.add_node(0, y=42.0, x=-71.0)

        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "404", request=MagicMock(), response=MagicMock()
        )

        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.post.return_value = mock_response

        with patch(
            "backend.services.route_generator.httpx.Client", return_value=mock_client
        ):
            RouteGeneratorService._fetch_elevations(g)  # must not raise

        assert "elevation" not in g.nodes[0]

    def test_node_count_matches_request(self):
        """The POST body contains one location entry per graph node."""
        g = nx.MultiDiGraph()
        g.add_node(0, y=42.0, x=-71.0)
        g.add_node(1, y=42.1, x=-71.1)
        g.add_node(2, y=42.2, x=-71.2)

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "results": [
                {"elevation": 10.0},
                {"elevation": 15.0},
                {"elevation": 20.0},
            ]
        }

        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.post.return_value = mock_response

        with patch(
            "backend.services.route_generator.httpx.Client", return_value=mock_client
        ):
            RouteGeneratorService._fetch_elevations(g)

        call_kwargs = mock_client.post.call_args
        payload = call_kwargs.kwargs["json"]
        assert len(payload["locations"]) == 3


# ── _add_edge_grades ───────────────────────────────────────────────


class TestAddEdgeGrades:
    """Tests for RouteGeneratorService._add_edge_grades()."""

    def test_uphill_grade_is_positive(self):
        """An edge that climbs has a positive grade value."""
        g = nx.MultiDiGraph()
        g.add_node(0, y=0.0, x=0.0, elevation=0.0)
        g.add_node(1, y=0.01, x=0.0, elevation=10.0)
        g.add_edge(0, 1, length=100.0)

        RouteGeneratorService._add_edge_grades(g)

        assert g[0][1][0]["grade"] == pytest.approx(0.1)

    def test_downhill_grade_is_negative(self):
        """An edge that descends has a negative grade value."""
        g = nx.MultiDiGraph()
        g.add_node(0, y=0.0, x=0.0, elevation=10.0)
        g.add_node(1, y=0.01, x=0.0, elevation=0.0)
        g.add_edge(0, 1, length=100.0)

        RouteGeneratorService._add_edge_grades(g)

        assert g[0][1][0]["grade"] == pytest.approx(-0.1)

    def test_missing_elevation_skips_edge(self):
        """Edges where a node lacks elevation are not assigned a grade."""
        g = nx.MultiDiGraph()
        g.add_node(0, y=0.0, x=0.0)  # no elevation
        g.add_node(1, y=0.01, x=0.0, elevation=10.0)
        g.add_edge(0, 1, length=100.0)

        RouteGeneratorService._add_edge_grades(g)

        assert "grade" not in g[0][1][0]

    def test_zero_length_edge_skipped(self):
        """A zero-length edge is skipped to avoid division by zero."""
        g = nx.MultiDiGraph()
        g.add_node(0, y=0.0, x=0.0, elevation=0.0)
        g.add_node(1, y=0.0, x=0.0, elevation=10.0)
        g.add_edge(0, 1, length=0.0)

        RouteGeneratorService._add_edge_grades(g)  # must not raise

        assert "grade" not in g[0][1][0]


# ── _apply_elevation_preference ────────────────────────────────────


class TestApplyElevationPreference:
    """Tests for RouteGeneratorService._apply_elevation_preference()."""

    def test_no_preference_leaves_graph_unchanged(self):
        """NO_PREFERENCE leaves all edge lengths unmodified."""
        g = _make_grade_graph(grade=0.1)
        RouteGeneratorService._apply_elevation_preference(
            g, ElevationPreference.NO_PREFERENCE
        )
        for _u, _v, data in g.edges(data=True):
            assert data["length"] == pytest.approx(100.0)

    def test_flat_penalizes_steep_edge(self):
        """FLAT applies a 5× penalty to edges steeper than 5 %."""
        g = _make_grade_graph(grade=0.1)  # 10 % grade — above threshold
        RouteGeneratorService._apply_elevation_preference(g, ElevationPreference.FLAT)
        assert g[0][1][0]["length"] == pytest.approx(500.0)

    def test_flat_leaves_gentle_edge_unchanged(self):
        """FLAT does not penalize edges at or below the 5 % threshold."""
        g = _make_grade_graph(grade=0.01)  # 1 % grade — below threshold
        RouteGeneratorService._apply_elevation_preference(g, ElevationPreference.FLAT)
        assert g[0][1][0]["length"] == pytest.approx(100.0)

    def test_hilly_penalizes_gentle_edge(self):
        """HILLY applies a 3× penalty to edges flatter than 2 %."""
        g = _make_grade_graph(grade=0.01)  # 1 % grade — below threshold
        RouteGeneratorService._apply_elevation_preference(g, ElevationPreference.HILLY)
        assert g[0][1][0]["length"] == pytest.approx(300.0)

    def test_hilly_leaves_steep_edge_unchanged(self):
        """HILLY does not penalize edges at or above the 2 % threshold."""
        g = _make_grade_graph(grade=0.1)  # 10 % grade — above threshold
        RouteGeneratorService._apply_elevation_preference(g, ElevationPreference.HILLY)
        assert g[0][1][0]["length"] == pytest.approx(100.0)

    def test_elevation_and_surface_multipliers_stack(self):
        """Surface and elevation penalties multiply together on the same edge."""
        # Build a graph with surface=gravel and pre-set grade of 10 %
        g = nx.MultiDiGraph()
        g.add_node(0, y=0.0, x=0.0)
        g.add_node(1, y=0.01, x=0.0)
        g.add_edge(
            0, 1, length=100.0, highway="residential", surface="gravel", grade=0.1
        )
        g.add_edge(
            1, 0, length=100.0, highway="residential", surface="gravel", grade=-0.1
        )

        # Apply surface preference first (gravel + PAVED_ONLY → 8×)
        RouteGeneratorService._apply_route_preferences(
            g,
            SurfacePreference.PAVED_ONLY,
            PedestrianPaths.NO_PREFERENCE,
            avoid_busy_roads=False,
        )
        # Then apply elevation preference (grade=0.1 > 0.05 + FLAT → 5×)
        RouteGeneratorService._apply_elevation_preference(g, ElevationPreference.FLAT)

        # 100 × 8 (surface) × 5 (elevation) = 4000
        assert g[0][1][0]["length"] == pytest.approx(4000.0)
