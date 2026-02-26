"""Geocoding service — converts a location string to (lat, lon) coordinates."""

import re

import httpx
from fastapi import HTTPException


class GeocodingService:
    """Resolves location strings to geographic coordinates.

    Supports two input formats:
    - Raw coordinate strings: ``"lat,lon"`` (e.g. ``"42.36,-71.06"``)
    - Free-text addresses forwarded to the Nominatim geocoding API.
    """

    _NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
    _COORD_PATTERN = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")

    async def geocode(self, location: str) -> tuple[float, float]:
        """Resolve *location* to a ``(latitude, longitude)`` pair.

        Args:
            location: An address string or a ``"lat,lon"`` coordinate string.

        Returns:
            A ``(lat, lon)`` tuple of floats.

        Raises:
            HTTPException: 400 if the location cannot be resolved.
        """
        match = self._COORD_PATTERN.match(location)
        if match:
            return float(match.group(1)), float(match.group(2))

        return await self._nominatim_lookup(location)

    async def _nominatim_lookup(self, address: str) -> tuple[float, float]:
        """Forward *address* to the Nominatim API and return the top result.

        Args:
            address: A free-text address to geocode.

        Returns:
            A ``(lat, lon)`` tuple from the top Nominatim result.

        Raises:
            HTTPException: 400 if Nominatim returns no results.
        """
        params = {
            "q": address,
            "format": "json",
            "limit": 1,
        }
        headers = {"User-Agent": "RunMaker/0.1.0 (personal route planner)"}

        async with httpx.AsyncClient() as client:
            response = await client.get(
                self._NOMINATIM_URL, params=params, headers=headers, timeout=10.0
            )
            response.raise_for_status()
            results = response.json()

        if not results:
            raise HTTPException(
                status_code=400,
                detail=f"Could not geocode location: '{address}'. "
                "Try a more specific address or use 'lat,lon' format.",
            )

        top = results[0]
        return float(top["lat"]), float(top["lon"])
