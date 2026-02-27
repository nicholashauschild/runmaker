"""Pydantic models for route request and response payloads."""

from enum import Enum

from pydantic import BaseModel, Field


class DistanceUnit(str, Enum):
    """Supported units for distance input."""

    KM = "km"
    MILES = "miles"


class RouteType(str, Enum):
    """Supported route shapes."""

    LOOP = "loop"
    POINT_TO_POINT = "point_to_point"


class SurfacePreference(str, Enum):
    """Surface type preference for route generation."""

    PAVED_ONLY = "paved_only"
    ANY = "any"


class ElevationPreference(str, Enum):
    """Elevation profile preference for route generation."""

    FLAT = "flat"
    HILLY = "hilly"
    NO_PREFERENCE = "no_preference"


class PedestrianPaths(str, Enum):
    """Preference for including pedestrian-only paths."""

    PREFER = "prefer"
    NO_PREFERENCE = "no_preference"


class RouteRequest(BaseModel):
    """Input payload for route generation."""

    start_location: str = Field(
        ...,
        description='Starting address or "lat,lon" coordinate string.',
    )
    distance: float = Field(
        ...,
        gt=0,
        description="Target route distance in the specified unit.",
    )
    distance_unit: DistanceUnit = Field(
        ...,
        description='Unit for the distance field: "km" or "miles".',
    )
    route_type: RouteType = Field(
        ...,
        description='Shape of the route: "loop" or "point_to_point".',
    )
    surface_preference: SurfacePreference = Field(
        default=SurfacePreference.PAVED_ONLY,
        description='Surface type preference: "paved_only" or "any".',
    )
    elevation_preference: ElevationPreference = Field(
        default=ElevationPreference.NO_PREFERENCE,
        description='Elevation preference: "flat", "hilly", or "no_preference".',
    )
    pedestrian_paths: PedestrianPaths = Field(
        default=PedestrianPaths.NO_PREFERENCE,
        description='Pedestrian path preference: "prefer" or "no_preference".',
    )
    avoid_busy_roads: bool = Field(
        default=True,
        description="Whether to avoid busy roads when generating the route.",
    )


class RouteResponse(BaseModel):
    """Output payload containing the generated route."""

    coordinates: list[list[float]] = Field(
        ...,
        description="Ordered list of [lat, lon] pairs forming the route.",
    )
    total_distance_km: float = Field(
        ...,
        description="Actual total route distance in kilometres.",
    )
    route_type: RouteType = Field(
        ...,
        description="Shape of the returned route.",
    )
