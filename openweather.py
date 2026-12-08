# Fetch and summarize OpenWeather conditions using a fixed HTTPS provider.

from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
import logging
import math

import httpx


# HTTPX request logs include the appid query parameter.
for logger_name in ("httpx", "httpcore"):
    logging.getLogger(logger_name).setLevel(logging.WARNING)


class WeatherError(Exception):
    """A weather lookup failure with a message safe to show in chat."""


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Invalid weather measurement")
    return value


def _label(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 100:
        raise ValueError("Invalid weather label")
    if not all(character.isalpha() or character in " .'-’" for character in value):
        raise ValueError("Invalid weather label")
    return value


class OpenWeatherClient:
    def __init__(self, http: httpx.Client, api_key: str):
        self._http = http
        self._api_key = api_key
        self._locations = {}

    def _get(self, path, **params):
        try:
            response = self._http.get(
                f"https://api.openweathermap.org{path}",
                params={**params, "appid": self._api_key},
            )
        except httpx.TimeoutException:
            raise WeatherError("OpenWeather took too long to respond. Try again.") from None
        except httpx.RequestError:
            raise WeatherError("Could not reach OpenWeather. Try again.") from None

        if response.status_code in (401, 403):
            raise WeatherError("OpenWeather rejected the configured API key.")
        if response.status_code == 429:
            raise WeatherError("OpenWeather's request limit was reached. Try again later.")
        if not response.is_success:
            raise WeatherError("OpenWeather could not complete the lookup.")
        try:
            return response.json()
        except ValueError:
            raise WeatherError("OpenWeather returned unreadable data.") from None

    def _resolve(self, location):
        if location in self._locations:
            return self._locations[location]
        matches = self._get("/geo/1.0/direct", q=location, limit=5)
        if not isinstance(matches, list):
            raise WeatherError("OpenWeather returned unreadable location data.")
        if not matches:
            raise WeatherError("City not found. Check the spelling or add a state or country.")

        try:
            # Several geocoder rows can represent the same city and region.
            cities = {}
            for match in matches:
                name = _label(match["name"])
                state = _label(match["state"]) if match.get("state") else ""
                country = _label(match["country"])
                latitude = _number(match["lat"])
                longitude = _number(match["lon"])
                if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
                    raise ValueError("Invalid coordinates")
                cities.setdefault((name, state, country), (latitude, longitude))
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            raise WeatherError("OpenWeather returned unreadable location data.") from None

        if len(cities) > 1:
            raise WeatherError("Several cities match. Include a state or country code, such as Springfield, IL, US.")
        parts, (latitude, longitude) = next(iter(cities.items()))
        resolved = (", ".join(part for part in parts if part), latitude, longitude)
        self._locations[location] = resolved
        return resolved

    def current(self, location):
        name, latitude, longitude = self._resolve(location)
        data = self._get("/data/2.5/weather", lat=latitude, lon=longitude, units="imperial")
        try:
            return {
                "location": name,
                "temperature": _number(data["main"]["temp"]),
                "feels_like": _number(data["main"]["feels_like"]),
                "humidity": _number(data["main"]["humidity"]),
                "wind": _number(data["wind"]["speed"]),
                "conditions": _label(data["weather"][0]["description"]),
            }
        except (IndexError, KeyError, TypeError, ValueError, OverflowError):
            raise WeatherError("OpenWeather returned incomplete current conditions.") from None

    def forecast(self, location):
        name, latitude, longitude = self._resolve(location)
        data = self._get("/data/2.5/forecast", lat=latitude, lon=longitude, units="imperial")
        try:
            offset = timedelta(seconds=_number(data["city"]["timezone"]))
            samples_by_day = defaultdict(list)
            for sample in data["list"]:
                local_day = (datetime.fromtimestamp(_number(sample["dt"]), UTC) + offset).date()
                main = sample["main"]
                temperature = _number(main["temp"])
                samples_by_day[local_day].append((
                    _number(main.get("temp_min", temperature)),
                    _number(main.get("temp_max", temperature)),
                    _label(sample["weather"][0]["description"]),
                    _number(sample["wind"]["speed"]),
                ))
            if not samples_by_day:
                raise ValueError("Empty forecast")

            days = []
            for day, samples in sorted(samples_by_day.items())[:5]:
                lows, highs, conditions, winds = zip(*samples)
                days.append({
                    "date": day.strftime("%a, %b %d"),
                    "low": min(lows),
                    "high": max(highs),
                    "conditions": Counter(conditions).most_common(1)[0][0],
                    "wind": max(winds),
                })
            return {"location": name, "days": days}
        except (IndexError, KeyError, OSError, TypeError, ValueError, OverflowError):
            raise WeatherError("OpenWeather returned an incomplete forecast.") from None
