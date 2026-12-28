"""Our own tools' logic: calls to free public APIs, with no keys. Knows nothing about MCP."""

from typing import Any

import httpx

GEOCODING = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY = "https://air-quality-api.open-meteo.com/v1/air-quality"
RATES = "https://api.frankfurter.dev/v1"
HOLIDAYS = "https://date.nager.at/api/v3/PublicHolidays"


async def get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    """Return the decoded response, or None when the service has nothing to say (204)."""
    transport = httpx.AsyncHTTPTransport(retries=2)
    async with httpx.AsyncClient(timeout=20, transport=transport) as client:
        response = await client.get(url, params=params)
        response.raise_for_status()
        return None if response.status_code == 204 else response.json()


def _check_coordinates(latitude: float, longitude: float) -> None:
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Latitude must be -90 to 90 and longitude -180 to 180")


async def find_place(name: str) -> list[dict[str, Any]]:
    data = await get_json(GEOCODING, {"name": name, "count": 3, "language": "en"})
    return [
        {
            "name": r["name"],
            "region": r.get("admin1", ""),
            "country": r.get("country", ""),
            "country_code": r.get("country_code", ""),
            "latitude": r["latitude"],
            "longitude": r["longitude"],
        }
        for r in (data or {}).get("results", [])
    ]


async def weather_forecast(latitude: float, longitude: float, days: int = 5) -> list[dict[str, Any]]:
    _check_coordinates(latitude, longitude)
    data = await get_json(
        FORECAST,
        {
            "latitude": latitude,
            "longitude": longitude,
            "forecast_days": max(1, min(days, 16)),
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto",
        },
    )
    daily = data["daily"]
    return [
        {"date": date, "high_c": high, "low_c": low, "rain_chance_percent": rain}
        for date, high, low, rain in zip(
            daily["time"],
            daily["temperature_2m_max"],
            daily["temperature_2m_min"],
            daily["precipitation_probability_max"],
        )
    ]


async def air_quality(latitude: float, longitude: float) -> dict[str, Any]:
    _check_coordinates(latitude, longitude)
    data = await get_json(
        AIR_QUALITY, {"latitude": latitude, "longitude": longitude, "current": "us_aqi,pm2_5"}
    )
    current = data["current"]
    index = current.get("us_aqi")
    bands = [(50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"),
             (200, "unhealthy"), (300, "very unhealthy")]
    rating = "unknown" if index is None else next((n for top, n in bands if index <= top), "hazardous")
    return {"us_aqi": index, "rating": rating, "pm2_5": current.get("pm2_5"), "time_utc": current["time"]}


async def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict[str, Any]:
    source, target = from_currency.strip().upper(), to_currency.strip().upper()
    if amount < 0:
        raise ValueError("Amount cannot be negative")
    if source == target:
        return {"amount": amount, "from": source, "to": target, "converted": amount, "rate": 1.0}
    data = await get_json(f"{RATES}/latest", {"base": source, "symbols": target})
    if not data or target not in data.get("rates", {}):
        raise ValueError(f"No exchange rate for {source} to {target}")
    rate = data["rates"][target]
    return {
        "amount": amount, "from": source, "to": target,
        "converted": round(amount * rate, 2), "rate": rate, "rate_date": data["date"],
    }


async def public_holidays(country_code: str, year: int) -> dict[str, Any]:
    code = country_code.strip().upper()
    if len(code) != 2 or not code.isalpha():
        raise ValueError("Use a two-letter country code, such as JP")
    data = await get_json(f"{HOLIDAYS}/{year}/{code}")
    return {
        "country_code": code,
        "year": year,
        "available": bool(data),
        "holidays": [{"date": h["date"], "name": h["name"]} for h in data or []],
    }
