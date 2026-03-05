"""Route generation service — builds running routes from OSM graph data."""

import asyncio
import logging
import math
from typing import Any

import httpx
import networkx as nx
import osmnx as ox
from fastapi import HTTPException

from backend.models.route import (
    ElevationPreference,
    PedestrianPaths,
    RouteType,
    SurfacePreference,
)

_logger = logging.getLogger(__name__)


class RouteGeneratorService:
    """Generates running routes using OpenStreetMap graph data via OSMnx.

    All OSMnx/NetworkX calls are synchronous and are executed in a thread-pool
    executor to avoid blocking the async event loop.
    """

    _BUSY_HIGHWAY_TYPES: frozenset[str] = frozenset(
        {
            "motorway",
            "motorway_link",
            "trunk",
            "trunk_link",
            "primary",
            "primary_link",
            "secondary",
            "secondary_link",
        }
    )
    _PEDESTRIAN_HIGHWAY_TYPES: frozenset[str] = frozenset(
        {
            "footway",
            "path",
            "pedestrian",
            "steps",
            "bridleway",
        }
    )
    _UNPAVED_SURFACE_TAGS: frozenset[str] = frozenset(
        {
            "unpaved",
            "gravel",
            "ground",
            "dirt",
            "grass",
            "sand",
            "mud",
            "earth",
            "woodchips",
            "pebblestone",
            "compacted",
            "fine_gravel",
        }
    )
    _LIKELY_UNPAVED_HIGHWAY_TYPES: frozenset[str] = frozenset({"track", "bridleway"})

    _OPEN_ELEVATION_URL: str = "https://api.open-elevation.com/api/v1/lookup"
    _STEEP_GRADE_THRESHOLD: float = 0.05  # 5 %  — steeper edges penalized for FLAT
    _GENTLE_GRADE_THRESHOLD: float = 0.02  # 2 %  — flatter edges penalized for HILLY
    _FLAT_PENALTY: float = 5.0  # ×5 on steep edges when FLAT preferred
    _HILLY_PENALTY: float = 3.0  # ×3 on gentle edges when HILLY preferred

    async def generate(
        self,
        lat: float,
        lon: float,
        distance_meters: float,
        route_type: RouteType,
        surface_preference: SurfacePreference = SurfacePreference.PAVED_ONLY,
        elevation_preference: ElevationPreference = ElevationPreference.NO_PREFERENCE,
        pedestrian_paths: PedestrianPaths = PedestrianPaths.NO_PREFERENCE,
        avoid_busy_roads: bool = True,
    ) -> list[tuple[float, float]]:
        """Generate a running route from the given start point.

        Args:
            lat: Start latitude.
            lon: Start longitude.
            distance_meters: Target route distance in metres.
            route_type: ``RouteType.LOOP`` or ``RouteType.POINT_TO_POINT``.
            surface_preference: Preferred surface type.
            elevation_preference: Preferred elevation profile.
            pedestrian_paths: Preference for pedestrian-only paths.
            avoid_busy_roads: Whether to avoid busy roads.

        Returns:
            An ordered list of ``(lat, lon)`` tuples forming the route.

        Raises:
            HTTPException: 500 if a route cannot be generated.
        """
        loop = asyncio.get_running_loop()
        try:
            coordinates = await loop.run_in_executor(
                None,
                self._generate_sync,
                lat,
                lon,
                distance_meters,
                route_type,
                surface_preference,
                elevation_preference,
                pedestrian_paths,
                avoid_busy_roads,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Route generation failed: {exc}",
            ) from exc
        return coordinates

    # ------------------------------------------------------------------
    # Synchronous implementation (runs in thread pool)
    # ------------------------------------------------------------------

    def _generate_sync(
        self,
        lat: float,
        lon: float,
        distance_meters: float,
        route_type: RouteType,
        surface_preference: SurfacePreference = SurfacePreference.PAVED_ONLY,
        elevation_preference: ElevationPreference = ElevationPreference.NO_PREFERENCE,
        pedestrian_paths: PedestrianPaths = PedestrianPaths.NO_PREFERENCE,
        avoid_busy_roads: bool = True,
    ) -> list[tuple[float, float]]:
        """Synchronous route generation — called from a thread-pool executor.

        Args:
            lat: Start latitude.
            lon: Start longitude.
            distance_meters: Target route distance in metres.
            route_type: ``RouteType.LOOP`` or ``RouteType.POINT_TO_POINT``.
            surface_preference: Preferred surface type.
            elevation_preference: Preferred elevation profile.
            pedestrian_paths: Preference for pedestrian-only paths.
            avoid_busy_roads: Whether to avoid busy roads.

        Returns:
            An ordered list of ``(lat, lon)`` tuples.

        Raises:
            HTTPException: 500 if no suitable route can be found.
        """
        if route_type == RouteType.LOOP:
            radius = distance_meters * 0.55
        else:
            radius = distance_meters * 1.1

        graph = ox.graph_from_point((lat, lon), dist=radius, network_type="walk")
        start_node = ox.nearest_nodes(graph, lon, lat)

        self._apply_route_preferences(
            graph, surface_preference, pedestrian_paths, avoid_busy_roads
        )

        if elevation_preference != ElevationPreference.NO_PREFERENCE:
            self._fetch_elevations(graph)
            self._add_edge_grades(graph)
            self._apply_elevation_preference(graph, elevation_preference)

        if route_type == RouteType.LOOP:
            return self._build_loop(graph, start_node, lat, lon, distance_meters)
        else:
            return self._build_point_to_point(
                graph, start_node, lat, lon, distance_meters
            )

    def _build_loop(
        self,
        graph: Any,
        start_node: int,
        start_lat: float,
        start_lon: float,
        distance_meters: float,
    ) -> list[tuple[float, float]]:
        """Build a loop route that returns to the start node via a different path.

        Strategy:
        1. Compute shortest-path lengths from the start node (Dijkstra).
        2. Find candidate "turnaround" nodes at 40–50 % of the target distance.
        3. Pick the candidate furthest (straight-line) from the start to favour
           a circular shape over an out-and-back.
        4. Route start → turnaround (``path_out``).
        5. Copy the graph and penalize all edges used by ``path_out`` (multiply
           their ``length`` by 10×) so the return path is steered away from
           the same streets.
        6. Route turnaround → start on the penalized copy (``path_back``).
        7. Concatenate ``path_out`` + ``path_back[1:]``; look up coordinates on
           the original (unpenalized) graph.

        Args:
            graph: The OSMnx street graph.
            start_node: Graph node ID for the run's origin.
            start_lat: Origin latitude (for straight-line distance calc).
            start_lon: Origin longitude.
            distance_meters: Target total route distance in metres.

        Returns:
            Ordered ``(lat, lon)`` list for the full loop.

        Raises:
            HTTPException: 500 if no suitable turnaround node is found.
        """
        lengths = nx.single_source_dijkstra_path_length(
            graph, start_node, weight="length"
        )
        candidates = [
            node
            for node, dist in lengths.items()
            if node != start_node
            and 0.40 * distance_meters <= dist <= 0.50 * distance_meters
        ]

        if not candidates:
            raise HTTPException(
                status_code=500,
                detail="No suitable turnaround node found for loop route. "
                "Try a different start location or distance.",
            )

        turnaround = max(
            candidates,
            key=lambda n: self._straight_line_distance(
                start_lat,
                start_lon,
                graph.nodes[n]["y"],
                graph.nodes[n]["x"],
            ),
        )

        path_out = nx.shortest_path(graph, start_node, turnaround, weight="length")

        return_graph = graph.copy()
        self._penalize_edges(return_graph, path_out)

        path_back = nx.shortest_path(
            return_graph, turnaround, start_node, weight="length"
        )

        # Combine: drop the duplicate turnaround node at the junction.
        full_path = path_out + path_back[1:]
        return self._nodes_to_coords(graph, full_path)

    def _build_point_to_point(
        self,
        graph: Any,
        start_node: int,
        start_lat: float,
        start_lon: float,
        distance_meters: float,
    ) -> list[tuple[float, float]]:
        """Build a point-to-point route from the start to a distant endpoint.

        Strategy:
        1. Compute shortest-path lengths from the start node.
        2. Find candidate endpoints at 90–110 % of the target distance.
        3. Pick the candidate furthest (straight-line) from the start.
        4. Return the shortest path to that endpoint.

        Args:
            graph: The OSMnx street graph.
            start_node: Graph node ID for the run's origin.
            start_lat: Origin latitude.
            start_lon: Origin longitude.
            distance_meters: Target route distance in metres.

        Returns:
            Ordered ``(lat, lon)`` list from start to endpoint.

        Raises:
            HTTPException: 500 if no suitable endpoint is found.
        """
        lengths = nx.single_source_dijkstra_path_length(
            graph, start_node, weight="length"
        )
        candidates = [
            node
            for node, dist in lengths.items()
            if node != start_node
            and 0.9 * distance_meters <= dist <= 1.1 * distance_meters
        ]

        if not candidates:
            raise HTTPException(
                status_code=500,
                detail="No suitable endpoint found for point-to-point route. "
                "Try a different start location or distance.",
            )

        endpoint = max(
            candidates,
            key=lambda n: self._straight_line_distance(
                start_lat,
                start_lon,
                graph.nodes[n]["y"],
                graph.nodes[n]["x"],
            ),
        )

        path = nx.shortest_path(graph, start_node, endpoint, weight="length")
        return self._nodes_to_coords(graph, path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_route_preferences(
        graph: Any,
        surface_preference: SurfacePreference,
        pedestrian_paths: PedestrianPaths,
        avoid_busy_roads: bool,
    ) -> None:
        """Adjust edge ``length`` weights in-place based on user preferences.

        Multiplicative penalties/boosts keep the graph fully connected:
        - avoid_busy_roads=True    → 5× on motorway/trunk/primary/secondary edges
        - pedestrian_paths=PREFER  → 0.5× on footway/path/pedestrian edges
        - surface=PAVED_ONLY       → 8× on known-unpaved, 4× on likely-unpaved

        Multipliers stack. OSMnx may store ``highway``/``surface`` as a list;
        the first element is used in that case.

        Args:
            graph: A ``networkx.MultiDiGraph`` (as returned by OSMnx). Modified
                in-place.
            surface_preference: Preferred surface type.
            pedestrian_paths: Preference for pedestrian-only paths.
            avoid_busy_roads: Whether to penalize busy road types.
        """
        for _u, _v, data in graph.edges(data=True):
            highway_raw = data.get("highway", "")
            highway = highway_raw[0] if isinstance(highway_raw, list) else highway_raw
            surface_raw = data.get("surface", "")
            surface = surface_raw[0] if isinstance(surface_raw, list) else surface_raw

            multiplier = 1.0

            if (
                avoid_busy_roads
                and highway in RouteGeneratorService._BUSY_HIGHWAY_TYPES
            ):
                multiplier *= 5.0

            if (
                pedestrian_paths == PedestrianPaths.PREFER
                and highway in RouteGeneratorService._PEDESTRIAN_HIGHWAY_TYPES
            ):
                multiplier *= 0.5

            if surface_preference == SurfacePreference.PAVED_ONLY:
                if surface in RouteGeneratorService._UNPAVED_SURFACE_TAGS:
                    multiplier *= 8.0
                elif (
                    not surface
                    and highway in RouteGeneratorService._LIKELY_UNPAVED_HIGHWAY_TYPES
                ):
                    multiplier *= 4.0

            if multiplier != 1.0:
                data["length"] = data["length"] * multiplier

    @staticmethod
    def _fetch_elevations(graph: Any) -> None:
        """Fetch elevation data for all graph nodes from the Open-Elevation API.

        Assigns ``graph.nodes[node_id]["elevation"]`` (metres above sea level) for
        each node. On any failure (network error, non-200 response, malformed JSON)
        a warning is logged and the method returns silently — route generation
        continues without elevation weighting.

        Args:
            graph: A ``networkx.MultiDiGraph`` (as returned by OSMnx). Node
                attributes are modified in-place.
        """
        node_ids = list(graph.nodes)
        locations = [
            {"latitude": graph.nodes[n]["y"], "longitude": graph.nodes[n]["x"]}
            for n in node_ids
        ]
        try:
            with httpx.Client(timeout=15.0) as client:
                response = client.post(
                    RouteGeneratorService._OPEN_ELEVATION_URL,
                    json={"locations": locations},
                )
                response.raise_for_status()
                results = response.json()["results"]
        except Exception as exc:
            _logger.warning("Elevation fetch failed: %s", exc)
            return

        for node_id, result in zip(node_ids, results):
            graph.nodes[node_id]["elevation"] = result["elevation"]

    @staticmethod
    def _add_edge_grades(graph: Any) -> None:
        """Compute and assign a ``grade`` attribute to each graph edge.

        ``grade`` is rise-over-run: positive uphill (u → v), negative downhill.
        Edges where either endpoint lacks ``"elevation"``, or where ``length`` is
        zero or negative, are silently skipped.

        Args:
            graph: A ``networkx.MultiDiGraph`` with node ``"elevation"`` attributes
                (as populated by ``_fetch_elevations``). Modified in-place.
        """
        for u, v, data in graph.edges(data=True):
            if data["length"] <= 0:
                continue
            u_node = graph.nodes[u]
            v_node = graph.nodes[v]
            if "elevation" not in u_node or "elevation" not in v_node:
                continue
            data["grade"] = (v_node["elevation"] - u_node["elevation"]) / data["length"]

    @staticmethod
    def _apply_elevation_preference(
        graph: Any,
        elevation_preference: ElevationPreference,
    ) -> None:
        """Adjust edge ``length`` weights in-place based on elevation preference.

        - ``FLAT``:  edges steeper than ``_STEEP_GRADE_THRESHOLD`` (5 %) are
          penalized by ``_FLAT_PENALTY`` (5×).
        - ``HILLY``: edges flatter than ``_GENTLE_GRADE_THRESHOLD`` (2 %) are
          penalized by ``_HILLY_PENALTY`` (3×).
        - ``NO_PREFERENCE``: returns immediately.

        Only edges carrying a ``"grade"`` key are evaluated; others are unchanged.

        Args:
            graph: A ``networkx.MultiDiGraph`` with optional ``"grade"`` edge
                attributes. Modified in-place.
            elevation_preference: The user's elevation profile preference.
        """
        if elevation_preference == ElevationPreference.NO_PREFERENCE:
            return

        for _u, _v, data in graph.edges(data=True):
            grade = data.get("grade")
            if grade is None:
                continue

            if elevation_preference == ElevationPreference.FLAT:
                if abs(grade) > RouteGeneratorService._STEEP_GRADE_THRESHOLD:
                    data["length"] = (
                        data["length"] * RouteGeneratorService._FLAT_PENALTY
                    )
            elif elevation_preference == ElevationPreference.HILLY:
                if abs(grade) < RouteGeneratorService._GENTLE_GRADE_THRESHOLD:
                    data["length"] = (
                        data["length"] * RouteGeneratorService._HILLY_PENALTY
                    )

    @staticmethod
    def _nodes_to_coords(graph: Any, nodes: list[int]) -> list[tuple[float, float]]:
        """Convert a list of graph node IDs to ``(lat, lon)`` tuples.

        Args:
            graph: The OSMnx street graph.
            nodes: Ordered sequence of node IDs.

        Returns:
            Ordered list of ``(lat, lon)`` coordinate pairs.
        """
        return [(graph.nodes[n]["y"], graph.nodes[n]["x"]) for n in nodes]

    @staticmethod
    def _penalize_edges(graph: Any, path: list[int], penalty: float = 10.0) -> None:
        """Multiply the ``length`` attribute of edges along ``path`` by ``penalty``.

        Operates in-place on ``graph``. Both the forward edge ``u→v`` and the
        reverse edge ``v→u`` are penalized so the return journey avoids streets
        already used by the outbound leg.

        Penalization multiplies rather than removes edges, so the graph remains
        fully connected and Dijkstra can always find a path.

        Args:
            graph: A ``networkx.MultiDiGraph`` (as returned by OSMnx). Modified
                in-place.
            path: Ordered sequence of node IDs whose connecting edges should be
                penalized.
            penalty: Multiplier applied to the ``length`` attribute of each
                affected edge. Defaults to ``10.0``.
        """
        for u, v in zip(path[:-1], path[1:]):
            for direction in ((u, v), (v, u)):
                src, dst = direction
                if graph.has_edge(src, dst):
                    for edge_data in graph[src][dst].values():
                        edge_data["length"] = edge_data["length"] * penalty

    @staticmethod
    def _straight_line_distance(
        lat1: float, lon1: float, lat2: float, lon2: float
    ) -> float:
        """Compute the Haversine distance in metres between two coordinates.

        Args:
            lat1: Latitude of point 1.
            lon1: Longitude of point 1.
            lat2: Latitude of point 2.
            lon2: Longitude of point 2.

        Returns:
            Distance in metres.
        """
        r = 6_371_000  # Earth radius in metres
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlambda = math.radians(lon2 - lon1)
        a = (
            math.sin(dphi / 2) ** 2
            + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
        )
        return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
