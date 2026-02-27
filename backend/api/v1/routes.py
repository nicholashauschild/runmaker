"""API v1 — route generation endpoint."""

import math

from fastapi import APIRouter

from backend.models.route import DistanceUnit, RouteRequest, RouteResponse
from backend.services.geocoding import GeocodingService
from backend.services.route_generator import RouteGeneratorService

router = APIRouter()

_geocoding_service = GeocodingService()
_route_generator_service = RouteGeneratorService()

_METERS_PER_MILE = 1609.344
_METERS_PER_KM = 1000.0


@router.post("/routes/generate", response_model=RouteResponse)
async def generate_route(request: RouteRequest) -> RouteResponse:
    """Generate a running route based on the supplied criteria.

    Args:
        request: Route generation parameters (location, distance, type).

    Returns:
        A ``RouteResponse`` containing the route coordinates and metadata.

    Raises:
        HTTPException: 400 if the start location cannot be geocoded.
        HTTPException: 500 if a route cannot be generated.
    """
    # 1. Convert distance to metres.
    if request.distance_unit == DistanceUnit.MILES:
        distance_meters = request.distance * _METERS_PER_MILE
    else:
        distance_meters = request.distance * _METERS_PER_KM

    # 2. Geocode the start location.
    lat, lon = await _geocoding_service.geocode(request.start_location)

    # 3. Generate the route.
    coordinates = await _route_generator_service.generate(
        lat,
        lon,
        distance_meters,
        request.route_type,
        request.surface_preference,
        request.elevation_preference,
        request.pedestrian_paths,
        request.avoid_busy_roads,
    )

    # 4. Compute actual route distance from the returned path.
    total_distance_km = _compute_path_distance_km(coordinates)

    return RouteResponse(
        coordinates=[[c[0], c[1]] for c in coordinates],
        total_distance_km=total_distance_km,
        route_type=request.route_type,
    )


def _compute_path_distance_km(
    coords: list[tuple[float, float]],
) -> float:
    """Compute the total path distance in kilometres using the Haversine formula.

    Args:
        coords: Ordered sequence of ``(lat, lon)`` tuples.

    Returns:
        Total distance in kilometres, rounded to three decimal places.
    """
    if len(coords) < 2:
        return 0.0

    total = 0.0
    r = 6_371.0  # Earth radius in km
    for (lat1, lon1), (lat2, lon2) in zip(coords, coords[1:]):
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlambda = math.radians(lon2 - lon1)
        a = (
            math.sin(dphi / 2) ** 2
            + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
        )
        total += r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return round(total, 3)
