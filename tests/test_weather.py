# Verify weather tools and provider error handling using only in-memory HTTP responses.

from datetime import UTC, datetime, timedelta
import logging

import httpx
import pytest

from openweather import OpenWeatherClient, WeatherError
from weather_tools import make_weather_tools

CITY = {"name": "Chicago", "state": "Illinois", "country": "US", "lat": 41.88, "lon": -87.63}
KEY = "mock-provider-key"
LOCATION = {"location": "Chicago, IL"}


def make_tools(handler):
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return http, make_weather_tools(OpenWeatherClient(http, KEY))


def test_current_conditions(caplog):
    def respond(request):
        assert request.url.host == "api.openweathermap.org"
        assert request.url.params["appid"] == KEY
        if request.url.path == "/geo/1.0/direct":
            assert request.url.params["q"] == "Chicago, IL"
            return httpx.Response(200, json=[CITY])
        assert request.url.path == "/data/2.5/weather"
        assert request.url.params["units"] == "imperial"
        assert request.url.params["lat"] == "41.88"
        return httpx.Response(200, json={
            "main": {"temp": 64, "feels_like": 62, "humidity": 70},
            "wind": {"speed": 12},
            "weather": [{"description": "clear sky"}],
        })

    http, tools = make_tools(respond)
    with http, caplog.at_level(logging.DEBUG):
        result = tools["get_current_weather"].invoke(LOCATION)
    assert result == {
        "location": "Chicago, Illinois, US", "temperature": 64, "feels_like": 62,
        "humidity": 70, "wind": 12, "conditions": "clear sky",
    }
    assert KEY not in caplog.text


def test_forecast_groups_samples_by_local_date_and_caps_at_five():
    start = datetime(2026, 1, 2, 3, tzinfo=UTC)
    samples = []
    for index in range(6):
        day = start + timedelta(days=index)
        for time, temp, wind in ((day, 39, 8), (day + timedelta(hours=1), 45, 11)):
            samples.append({
                "dt": time.timestamp(), "main": {"temp": temp},
                "weather": [{"description": "overcast clouds"}], "wind": {"speed": wind},
            })

    def respond(request):
        if request.url.path == "/geo/1.0/direct":
            return httpx.Response(200, json=[CITY])
        assert request.url.path == "/data/2.5/forecast"
        assert request.url.params["units"] == "imperial"
        return httpx.Response(200, json={"city": {"timezone": -21600}, "list": samples})

    http, tools = make_tools(respond)
    with http:
        forecast = tools["get_weather_forecast"].invoke(LOCATION)
    assert len(forecast["days"]) == 5
    assert forecast["days"][0] == {
        "date": "Thu, Jan 01", "low": 39, "high": 45, "conditions": "overcast clouds", "wind": 11,
    }


@pytest.mark.parametrize(("status", "body", "message"), [
    (200, [], "City not found"),
    (200, [CITY, {**CITY, "state": "Indiana"}], "Several cities match"),
    (200, [{"name": "Missing coordinates"}], "unreadable location"),
    (401, {"message": KEY}, "rejected"),
    (429, {"message": KEY}, "request limit"),
    (503, {"message": KEY}, "could not complete"),
])
def test_provider_failures_hide_details(status, body, message):
    http, tools = make_tools(lambda _: httpx.Response(status, json=body))
    with http, pytest.raises(WeatherError, match=message) as error:
        tools["get_current_weather"].invoke(LOCATION)
    assert KEY not in str(error.value)


def test_timeout_hides_request_url():
    def respond(request):
        raise httpx.ReadTimeout(str(request.url), request=request)

    http, tools = make_tools(respond)
    with http, pytest.raises(WeatherError, match="too long") as error:
        tools["get_current_weather"].invoke(LOCATION)
    assert KEY not in str(error.value)


@pytest.mark.parametrize("arguments", [
    {"location": ""}, {"location": 123}, {"location": "A" * 101},
    {"location": "https://example.com"}, {"location": "Chicago", "path": "/other"},
])
def test_invalid_tool_arguments_skip_provider(arguments):
    http, tools = make_tools(lambda _: pytest.fail("Unexpected provider request"))
    with http, pytest.raises(ValueError):
        tools["get_current_weather"].invoke(arguments)
