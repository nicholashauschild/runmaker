"""Unit tests for backend/models/route.py."""

import pytest
from pydantic import ValidationError

from backend.models.route import (
    DistanceUnit,
    ElevationPreference,
    PedestrianPaths,
    RouteRequest,
    RouteType,
    SurfacePreference,
)


class TestRouteRequest:
    """Tests for the RouteRequest Pydantic model."""

    def test_valid_km_loop(self):
        """A fully valid loop request with km units is accepted."""
        req = RouteRequest(
            start_location="Boston Common, Boston MA",
            distance=5.0,
            distance_unit=DistanceUnit.KM,
            route_type=RouteType.LOOP,
        )
        assert req.distance == 5.0
        assert req.distance_unit == DistanceUnit.KM
        assert req.route_type == RouteType.LOOP

    def test_valid_miles_point_to_point(self):
        """A fully valid point-to-point request with miles units is accepted."""
        req = RouteRequest(
            start_location="42.36,-71.06",
            distance=3.1,
            distance_unit=DistanceUnit.MILES,
            route_type=RouteType.POINT_TO_POINT,
        )
        assert req.distance_unit == DistanceUnit.MILES
        assert req.route_type == RouteType.POINT_TO_POINT

    def test_missing_start_location_raises(self):
        """Missing start_location field produces a ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            RouteRequest(
                distance=5.0,
                distance_unit=DistanceUnit.KM,
                route_type=RouteType.LOOP,
            )
        errors = exc_info.value.errors()
        fields = {e["loc"][0] for e in errors}
        assert "start_location" in fields

    def test_missing_distance_raises(self):
        """Missing distance field produces a ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            RouteRequest(
                start_location="Somewhere",
                distance_unit=DistanceUnit.KM,
                route_type=RouteType.LOOP,
            )
        errors = exc_info.value.errors()
        fields = {e["loc"][0] for e in errors}
        assert "distance" in fields

    def test_negative_distance_raises(self):
        """A non-positive distance produces a ValidationError."""
        with pytest.raises(ValidationError):
            RouteRequest(
                start_location="Somewhere",
                distance=-1.0,
                distance_unit=DistanceUnit.KM,
                route_type=RouteType.LOOP,
            )

    def test_zero_distance_raises(self):
        """Zero distance is rejected (must be > 0)."""
        with pytest.raises(ValidationError):
            RouteRequest(
                start_location="Somewhere",
                distance=0.0,
                distance_unit=DistanceUnit.KM,
                route_type=RouteType.LOOP,
            )

    def test_invalid_distance_unit_raises(self):
        """An unrecognised distance_unit value produces a ValidationError."""
        with pytest.raises(ValidationError):
            RouteRequest(
                start_location="Somewhere",
                distance=5.0,
                distance_unit="furlongs",  # type: ignore[arg-type]
                route_type=RouteType.LOOP,
            )

    def test_invalid_route_type_raises(self):
        """An unrecognised route_type value produces a ValidationError."""
        with pytest.raises(ValidationError):
            RouteRequest(
                start_location="Somewhere",
                distance=5.0,
                distance_unit=DistanceUnit.KM,
                route_type="zigzag",  # type: ignore[arg-type]
            )

    def test_advanced_fields_default_when_omitted(self):
        """Omitting all 4 advanced fields results in their documented defaults."""
        req = RouteRequest(
            start_location="Boston Common",
            distance=5.0,
            distance_unit=DistanceUnit.KM,
            route_type=RouteType.LOOP,
        )
        assert req.surface_preference == SurfacePreference.PAVED_ONLY
        assert req.elevation_preference == ElevationPreference.NO_PREFERENCE
        assert req.pedestrian_paths == PedestrianPaths.NO_PREFERENCE
        assert req.avoid_busy_roads is True

    def test_advanced_fields_accept_explicit_values(self):
        """Explicit non-default values for all 4 advanced fields are accepted."""
        req = RouteRequest(
            start_location="Boston Common",
            distance=5.0,
            distance_unit=DistanceUnit.KM,
            route_type=RouteType.LOOP,
            surface_preference=SurfacePreference.ANY,
            elevation_preference=ElevationPreference.HILLY,
            pedestrian_paths=PedestrianPaths.PREFER,
            avoid_busy_roads=False,
        )
        assert req.surface_preference == SurfacePreference.ANY
        assert req.elevation_preference == ElevationPreference.HILLY
        assert req.pedestrian_paths == PedestrianPaths.PREFER
        assert req.avoid_busy_roads is False

    def test_invalid_surface_preference_raises(self):
        """An unrecognised surface_preference value produces a ValidationError."""
        with pytest.raises(ValidationError):
            RouteRequest(
                start_location="Somewhere",
                distance=5.0,
                distance_unit=DistanceUnit.KM,
                route_type=RouteType.LOOP,
                surface_preference="cobblestone",  # type: ignore[arg-type]
            )

    def test_invalid_elevation_preference_raises(self):
        """An unrecognised elevation_preference value produces a ValidationError."""
        with pytest.raises(ValidationError):
            RouteRequest(
                start_location="Somewhere",
                distance=5.0,
                distance_unit=DistanceUnit.KM,
                route_type=RouteType.LOOP,
                elevation_preference="extreme",  # type: ignore[arg-type]
            )

    def test_invalid_pedestrian_paths_raises(self):
        """An unrecognised pedestrian_paths value produces a ValidationError."""
        with pytest.raises(ValidationError):
            RouteRequest(
                start_location="Somewhere",
                distance=5.0,
                distance_unit=DistanceUnit.KM,
                route_type=RouteType.LOOP,
                pedestrian_paths="always",  # type: ignore[arg-type]
            )
