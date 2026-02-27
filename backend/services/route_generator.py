"""Route generation service — builds running routes from OSM graph data."""

import asyncio
import math
from typing import Any

import networkx as nx
import osmnx as ox
from fastapi import HTTPException

from backend.models.route import (
    ElevationPreference,
    PedestrianPaths,
    RouteType,
    SurfacePreference,
)


class RouteGeneratorService:
    """Generates running routes using OpenStreetMap graph data via OSMnx.

    All OSMnx/NetworkX calls are synchronous and are executed in a thread-pool
    executor to avoid blocking the async event loop.
    """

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
        loop = asyncio.get_event_loop()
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
        # Advanced criteria accepted but not yet applied — see routing branch.
        if route_type == RouteType.LOOP:
            radius = distance_meters * 0.55
        else:
            radius = distance_meters * 1.1

        graph = ox.graph_from_point((lat, lon), dist=radius, network_type="walk")
        start_node = ox.nearest_nodes(graph, lon, lat)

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
        """Build a loop route that returns to the start node.

        Strategy:
        1. Compute shortest-path lengths from the start node (Dijkstra).
        2. Find candidate "turnaround" nodes at 45–55 % of the target distance.
        3. Pick the candidate furthest (straight-line) from the start to favour
           a circular shape over an out-and-back.
        4. Route start → turnaround, then turnaround → start; concatenate.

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
            and 0.45 * distance_meters <= dist <= 0.55 * distance_meters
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
        path_back = nx.shortest_path(graph, turnaround, start_node, weight="length")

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
