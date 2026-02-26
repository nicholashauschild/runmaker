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
