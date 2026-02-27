"""Integration tests for POST /api/v1/routes/generate.

These tests run the full in-process FastAPI stack (routing → service wiring →
model serialisation) while mocking only the two external boundaries:
  - Nominatim HTTP calls (GeocodingService._nominatim_lookup)
  - OSMnx graph calls (RouteGeneratorService._generate_sync)
"""

from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from backend.main import app
from backend.models.route import (
    ElevationPreference,
    PedestrianPaths,
    RouteType,
    SurfacePreference,
)


# ── Fixtures ───────────────────────────────────────────────────────


@pytest.fixture
def mock_coords() -> list[tuple[float, float]]:
    """A minimal list of (lat, lon) pairs representing a generated route."""
    return [
        (42.3554, -71.0655),
        (42.3600, -71.0700),
        (42.3554, -71.0655),
    ]


@pytest.fixture
def mock_generate_sync(mock_coords):
    """Patch RouteGeneratorService._generate_sync to return mock_coords."""
    with patch(
        "backend.services.route_generator.RouteGeneratorService._generate_sync",
        return_value=mock_coords,
    ) as patched:
        yield patched


@pytest.fixture
def mock_nominatim():
    """Patch GeocodingService._nominatim_lookup to return a fixed coordinate."""
    with patch(
        "backend.services.geocoding.GeocodingService._nominatim_lookup",
        return_value=(42.3554, -71.0655),
    ) as patched:
        yield patched


@pytest.fixture
async def client():
    """Async HTTP client wired directly to the FastAPI app."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


# ── Happy path tests ───────────────────────────────────────────────


class TestGenerateRouteHappyPath:
    """Full request→response cycle for valid inputs."""

    async def test_loop_route_returns_200(
        self, client: AsyncClient, mock_nominatim, mock_generate_sync
    ):
        """A valid loop request returns HTTP 200 with coordinate data."""
        response = await client.post(
            "/api/v1/routes/generate",
            json={
                "start_location": "Boston Common, Boston MA",
                "distance": 5.0,
                "distance_unit": "km",
                "route_type": "loop",
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert "coordinates" in body
        assert "total_distance_km" in body
        assert body["route_type"] == RouteType.LOOP

    async def test_point_to_point_returns_200(
        self, client: AsyncClient, mock_nominatim, mock_generate_sync
    ):
        """A valid p2p request returns HTTP 200 with coordinate data."""
        response = await client.post(
            "/api/v1/routes/generate",
            json={
                "start_location": "Boston Common, Boston MA",
                "distance": 3.0,
                "distance_unit": "miles",
                "route_type": "point_to_point",
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["route_type"] == RouteType.POINT_TO_POINT

    async def test_coordinates_are_list_of_pairs(
        self, client: AsyncClient, mock_nominatim, mock_generate_sync
    ):
        """Each element in coordinates is a two-element [lat, lon] list."""
        response = await client.post(
            "/api/v1/routes/generate",
            json={
                "start_location": "Boston Common",
                "distance": 5.0,
                "distance_unit": "km",
                "route_type": "loop",
            },
        )
        for coord in response.json()["coordinates"]:
            assert len(coord) == 2

    async def test_raw_coord_start_skips_nominatim(
        self, client: AsyncClient, mock_generate_sync
    ):
        """A 'lat,lon' start_location bypasses Nominatim entirely."""
        response = await client.post(
            "/api/v1/routes/generate",
            json={
                "start_location": "42.3554,-71.0655",
                "distance": 5.0,
                "distance_unit": "km",
                "route_type": "loop",
            },
        )
        assert response.status_code == 200


# ── Error cases ────────────────────────────────────────────────────


class TestGenerateRouteErrors:
    """Error responses for invalid inputs and external failures."""

    async def test_bad_location_returns_400(self, client: AsyncClient):
        """An unresolvable address produces HTTP 400."""
        with patch(
            "backend.services.geocoding.GeocodingService._nominatim_lookup",
            side_effect=__import__("fastapi").HTTPException(
                status_code=400, detail="Cannot geocode"
            ),
        ):
            response = await client.post(
                "/api/v1/routes/generate",
                json={
                    "start_location": "Totally Fake Place That Does Not Exist",
                    "distance": 5.0,
                    "distance_unit": "km",
                    "route_type": "loop",
                },
            )
        assert response.status_code == 400
        assert "detail" in response.json()

    async def test_invalid_body_returns_422(self, client: AsyncClient):
        """A request body with missing required fields returns HTTP 422."""
        response = await client.post(
            "/api/v1/routes/generate",
            json={"distance": 5.0},  # missing start_location, unit, type
        )
        assert response.status_code == 422

    async def test_invalid_distance_unit_returns_422(self, client: AsyncClient):
        """An invalid distance_unit enum value returns HTTP 422."""
        response = await client.post(
            "/api/v1/routes/generate",
            json={
                "start_location": "Boston Common",
                "distance": 5.0,
                "distance_unit": "furlongs",
                "route_type": "loop",
            },
        )
        assert response.status_code == 422

    async def test_route_generation_failure_returns_500(
        self, client: AsyncClient, mock_nominatim
    ):
        """A route generation error surfaces as HTTP 500."""
        with patch(
            "backend.services.route_generator.RouteGeneratorService._generate_sync",
            side_effect=Exception("OSMnx network error"),
        ):
            response = await client.post(
                "/api/v1/routes/generate",
                json={
                    "start_location": "Boston Common",
                    "distance": 5.0,
                    "distance_unit": "km",
                    "route_type": "loop",
                },
            )
        assert response.status_code == 500
        assert "detail" in response.json()


# ── Advanced settings pass-through ─────────────────────────────────


class TestAdvancedSettingsPassThrough:
    """Verify advanced fields are accepted and forwarded through the full stack."""

    async def test_non_default_advanced_fields_return_200(
        self, client: AsyncClient, mock_nominatim, mock_generate_sync
    ):
        """All 4 advanced fields with non-default values returns HTTP 200."""
        response = await client.post(
            "/api/v1/routes/generate",
            json={
                "start_location": "Boston Common",
                "distance": 5.0,
                "distance_unit": "km",
                "route_type": "loop",
                "surface_preference": "any",
                "elevation_preference": "flat",
                "pedestrian_paths": "prefer",
                "avoid_busy_roads": False,
            },
        )
        assert response.status_code == 200

    async def test_non_default_advanced_fields_forwarded_to_generate_sync(
        self, client: AsyncClient, mock_nominatim, mock_generate_sync
    ):
        """Non-default advanced fields reach _generate_sync with correct values."""
        await client.post(
            "/api/v1/routes/generate",
            json={
                "start_location": "Boston Common",
                "distance": 5.0,
                "distance_unit": "km",
                "route_type": "loop",
                "surface_preference": "any",
                "elevation_preference": "hilly",
                "pedestrian_paths": "prefer",
                "avoid_busy_roads": False,
            },
        )
        args = mock_generate_sync.call_args.args
        assert args[4] == SurfacePreference.ANY
        assert args[5] == ElevationPreference.HILLY
        assert args[6] == PedestrianPaths.PREFER
        assert args[7] is False

    async def test_omitting_advanced_fields_uses_defaults_in_generate_sync(
        self, client: AsyncClient, mock_nominatim, mock_generate_sync
    ):
        """Omitting advanced fields results in defaults reaching _generate_sync."""
        response = await client.post(
            "/api/v1/routes/generate",
            json={
                "start_location": "Boston Common",
                "distance": 5.0,
                "distance_unit": "km",
                "route_type": "loop",
            },
        )
        assert response.status_code == 200
        args = mock_generate_sync.call_args.args
        assert args[4] == SurfacePreference.PAVED_ONLY
        assert args[5] == ElevationPreference.NO_PREFERENCE
        assert args[6] == PedestrianPaths.NO_PREFERENCE
        assert args[7] is True
