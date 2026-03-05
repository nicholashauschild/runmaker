"""Unit tests for backend/services/geocoding.py."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

from backend.services.geocoding import GeocodingService


@pytest.fixture
def service() -> GeocodingService:
    """Return a fresh GeocodingService instance."""
    return GeocodingService()


class TestGeocode:
    """Tests for GeocodingService.geocode()."""

    async def test_raw_coord_string_is_parsed_directly(self, service: GeocodingService):
        """A 'lat,lon' string bypasses HTTP and is parsed directly."""
        lat, lon = await service.geocode("42.36,-71.06")
        assert lat == pytest.approx(42.36)
        assert lon == pytest.approx(-71.06)

    async def test_raw_coord_string_with_spaces(self, service: GeocodingService):
        """Whitespace around the comma is tolerated in raw coordinate strings."""
        lat, lon = await service.geocode("  51.5  ,  -0.12  ")
        assert lat == pytest.approx(51.5)
        assert lon == pytest.approx(-0.12)

    async def test_raw_coord_does_not_call_nominatim(self, service: GeocodingService):
        """Raw coordinate input must not trigger an HTTP request."""
        with patch("httpx.AsyncClient") as mock_client_cls:
            await service.geocode("42.36,-71.06")
            mock_client_cls.assert_not_called()

    async def test_address_string_calls_nominatim(self, service: GeocodingService):
        """A free-text address triggers a Nominatim HTTP GET request."""
        nominatim_response = [{"lat": "42.3554", "lon": "-71.0655"}]

        mock_response = MagicMock()
        mock_response.json.return_value = nominatim_response
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch(
            "backend.services.geocoding.httpx.AsyncClient", return_value=mock_client
        ):
            lat, lon = await service.geocode("Boston Common, Boston MA")

        assert lat == pytest.approx(42.3554)
        assert lon == pytest.approx(-71.0655)

    async def test_empty_nominatim_results_raises_400(self, service: GeocodingService):
        """An empty Nominatim response raises HTTPException with status 400."""
        mock_response = MagicMock()
        mock_response.json.return_value = []
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch(
            "backend.services.geocoding.httpx.AsyncClient", return_value=mock_client
        ):
            with pytest.raises(HTTPException) as exc_info:
                await service.geocode("Nonexistent Place XYZ 999")

        assert exc_info.value.status_code == 400

    async def test_nominatim_params_include_json_format(
        self, service: GeocodingService
    ):
        """The Nominatim request uses format=json and limit=1."""
        mock_response = MagicMock()
        mock_response.json.return_value = [{"lat": "1.0", "lon": "2.0"}]
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch(
            "backend.services.geocoding.httpx.AsyncClient", return_value=mock_client
        ):
            await service.geocode("Anywhere")

        call_kwargs = mock_client.get.call_args
        params = call_kwargs.kwargs.get(
            "params", call_kwargs.args[1] if len(call_kwargs.args) > 1 else {}
        )
        assert params.get("format") == "json"
        assert params.get("limit") == 1

    async def test_nominatim_http_error_propagates(self, service: GeocodingService):
        """An httpx.HTTPStatusError from raise_for_status propagates out of geocode()."""
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "503", request=MagicMock(), response=MagicMock()
        )

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_response)

        with patch(
            "backend.services.geocoding.httpx.AsyncClient", return_value=mock_client
        ):
            with pytest.raises(httpx.HTTPStatusError):
                await service.geocode("Boston Common, Boston MA")
