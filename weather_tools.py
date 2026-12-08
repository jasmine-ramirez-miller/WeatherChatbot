# Define the only LangChain tools available to the chatbot and validate city arguments.

import re
from typing import Annotated

from langchain.tools import tool
from pydantic import BaseModel, ConfigDict, StringConstraints


def normalize_location(location: str) -> str:
    parts = [" ".join(part.split()) for part in location.split(",")]
    if not 1 <= len(parts) <= 3 or not all(parts) or len(location) > 100:
        raise ValueError("Enter a city and optional state and country.")
    for part in parts:
        if not re.fullmatch(r"[^\W\d_]+(?:[ .’'\-]+[^\W\d_]+)*\.?", part):
            raise ValueError("Enter a city and optional state and country.")
    if len(parts) == 3 and not re.fullmatch(r"[a-zA-Z]{2}", parts[2]):
        raise ValueError("Use a two-letter country code after the state.")
    return ", ".join(parts)


class WeatherArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    location: Annotated[str, StringConstraints(min_length=1, max_length=100)]


# These closures keep the provider client out of the tool schemas and model context.
def make_weather_tools(client):
    @tool(args_schema=WeatherArguments)
    def get_current_weather(location: str) -> dict:
        """Get current temperature, feels-like temperature, humidity, wind and conditions for a city."""
        return client.current(normalize_location(location))

    @tool(args_schema=WeatherArguments)
    def get_weather_forecast(location: str) -> dict:
        """Get a five-day forecast for a city, summarized by local date."""
        return client.forecast(normalize_location(location))

    return {item.name: item for item in (get_current_weather, get_weather_forecast)}
