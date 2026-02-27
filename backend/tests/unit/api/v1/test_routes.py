"""Unit tests for backend/api/v1/routes.py (handler logic only)."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from backend.api.v1.routes import _compute_path_distance_km, generate_route
from backend.models.route import (
    DistanceUnit,
    ElevationPreference,
    PedestrianPaths,
    RouteRequest,
    RouteType,
    SurfacePreference,
)


# ── _compute_path_distance_km ──────────────────────────────────────


class TestComputePathDistanceKm:
    """Tests for the internal path-distance helper."""

    def test_empty_path_returns_zero(self):
        assert _compute_path_distance_km([]) == 0.0

    def test_single_point_returns_zero(self):
        assert _compute_path_distance_km([(42.0, -71.0)]) == 0.0

    def test_two_same_points_is_zero(self):
        assert _compute_path_distance_km([(42.0, -71.0), (42.0, -71.0)]) == 0.0

    def test_known_distance(self):
        # Boston Common to MIT — approx 2.7 km.
        d = _compute_path_distance_km([(42.3554, -71.0655), (42.3601, -71.0942)])
        assert 2.0 < d < 4.0


# ── generate_route handler ─────────────────────────────────────────


class TestGenerateRouteHandler:
    """Tests for the generate_route FastAPI handler."""

    _MOCK_COORDS = [(42.0, -71.0), (42.1, -71.0), (42.0, -71.0)]

    async def _call(self, request: RouteRequest) -> object:
        """Invoke the handler with mocked services."""
        with (
            patch(
                "backend.api.v1.routes._geocoding_service.geocode",
                new_callable=AsyncMock,
                return_value=(42.36, -71.06),
            ),
            patch(
                "backend.api.v1.routes._route_generator_service.generate",
                new_callable=AsyncMock,
                return_value=self._MOCK_COORDS,
            ),
        ):
            return await generate_route(request)

    async def test_km_distance_converted_correctly(self):
        """5 km should be passed as 5000 metres to the route generator."""
        request = RouteRequest(
            start_location="Boston Common",
            distance=5.0,
            distance_unit=DistanceUnit.KM,
            route_type=RouteType.LOOP,
        )
        with (
            patch(
                "backend.api.v1.routes._geocoding_service.geocode",
                new_callable=AsyncMock,
                return_value=(42.36, -71.06),
            ),
            patch(
                "backend.api.v1.routes._route_generator_service.generate",
                new_callable=AsyncMock,
                return_value=self._MOCK_COORDS,
            ) as mock_gen,
        ):
            await generate_route(request)

        assert mock_gen.call_args.args[2] == pytest.approx(5000.0)

    async def test_miles_distance_converted_correctly(self):
        """3.1 miles should be passed as ~4989 metres to the route generator."""
        request = RouteRequest(
            start_location="Boston Common",
            distance=3.1,
            distance_unit=DistanceUnit.MILES,
            route_type=RouteType.LOOP,
        )
        with (
            patch(
                "backend.api.v1.routes._geocoding_service.geocode",
                new_callable=AsyncMock,
                return_value=(42.36, -71.06),
            ),
            patch(
                "backend.api.v1.routes._route_generator_service.generate",
                new_callable=AsyncMock,
                return_value=self._MOCK_COORDS,
            ) as mock_gen,
        ):
            await generate_route(request)

        assert mock_gen.call_args.args[2] == pytest.approx(3.1 * 1609.344, rel=1e-4)

    async def test_geocoding_400_propagates(self):
        """A 400 from GeocodingService surfaces as a 400 HTTPException."""
        request = RouteRequest(
            start_location="Nowhere",
            distance=5.0,
            distance_unit=DistanceUnit.KM,
            route_type=RouteType.LOOP,
        )
        with patch(
            "backend.api.v1.routes._geocoding_service.geocode",
            new_callable=AsyncMock,
            side_effect=HTTPException(status_code=400, detail="not found"),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await generate_route(request)

        assert exc_info.value.status_code == 400

    async def test_route_generator_500_propagates(self):
        """A 500 from RouteGeneratorService surfaces as a 500 HTTPException."""
        request = RouteRequest(
            start_location="Boston Common",
            distance=5.0,
            distance_unit=DistanceUnit.KM,
            route_type=RouteType.LOOP,
        )
        with (
            patch(
                "backend.api.v1.routes._geocoding_service.geocode",
                new_callable=AsyncMock,
                return_value=(42.36, -71.06),
            ),
            patch(
                "backend.api.v1.routes._route_generator_service.generate",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=500, detail="failed"),
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await generate_route(request)

        assert exc_info.value.status_code == 500

    async def test_response_contains_coordinates_and_distance(self):
        """The response RouteResponse has coordinates and total_distance_km."""
        request = RouteRequest(
            start_location="Boston Common",
            distance=5.0,
            distance_unit=DistanceUnit.KM,
            route_type=RouteType.LOOP,
        )
        response = await self._call(request)
        assert hasattr(response, "coordinates")
        assert hasattr(response, "total_distance_km")
        assert len(response.coordinates) == len(self._MOCK_COORDS)

    async def test_advanced_fields_forwarded_to_service(self):
        """Non-default advanced fields are forwarded to the route generator."""
        request = RouteRequest(
            start_location="Boston Common",
            distance=5.0,
            distance_unit=DistanceUnit.KM,
            route_type=RouteType.LOOP,
            surface_preference=SurfacePreference.ANY,
            elevation_preference=ElevationPreference.FLAT,
            pedestrian_paths=PedestrianPaths.PREFER,
            avoid_busy_roads=False,
        )
        with (
            patch(
                "backend.api.v1.routes._geocoding_service.geocode",
                new_callable=AsyncMock,
                return_value=(42.36, -71.06),
            ),
            patch(
                "backend.api.v1.routes._route_generator_service.generate",
                new_callable=AsyncMock,
                return_value=self._MOCK_COORDS,
            ) as mock_gen,
        ):
            await generate_route(request)

        args = mock_gen.call_args.args
        assert args[4] == SurfacePreference.ANY
        assert args[5] == ElevationPreference.FLAT
        assert args[6] == PedestrianPaths.PREFER
        assert args[7] is False
