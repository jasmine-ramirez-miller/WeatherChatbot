# Weather Chatbot

Coding Project 2 is a Streamlit chatbot for natural-language questions about current weather and five-day forecasts. It displays OpenWeather readings in Fahrenheit and miles per hour.

## Local setup

Use Python 3.12 and run these commands from the project directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

Open `.env` locally and replace the placeholders with your `XAI_API_KEY` and `OPENWEATHER_API_KEY`. The xAI key needs access to `grok-4.7`. The OpenWeather key needs access to geocoding, current weather, and the five-day forecast.

```sh
python -m streamlit run app.py
```

Use a city in each question. If OpenWeather finds several matches, add a state and country code, such as `Springfield, IL, US`.

- “What's the weather in Chicago, IL?”
- “Show me the five-day forecast for Miami, FL.”
- “Will it rain in Seattle, WA tomorrow?”
- “Current weather and forecast for Chicago, IL.”

Forecast questions return a daily overview of the available five-day period. Each row shows the sampled low and high, most frequent condition, and peak sampled wind speed. OpenWeather supplies three-hour samples, so the first and last local dates may have partial coverage. The app displays only dates supported by the response. [OpenWeather five-day forecast documentation](https://openweathermap.org/api/forecast5)

## Architecture

| Module | Responsibility |
| --- | --- |
| `app.py` | Renders the Streamlit chat, loads the local `.env`, and keeps chat history in the browser session. |
| `chatbot.py` | Screens questions, normalizes the request, configures `ChatXAI(model="grok-4.7")`, validates and dispatches tool calls, and formats the verified weather results. |
| `weather_tools.py` | Defines the structured LangChain `@tool` functions `get_current_weather` and `get_weather_forecast` and validates their city arguments. |
| `openweather.py` | Geocodes cities, retrieves weather using coordinates, and groups forecast samples by local date. |
| `tests/` | Uses HTTPX mock responses, simulated model tool calls, and Streamlit AppTest to verify the application offline. |

The provider client adapts Project 1's geocoding, coordinate requests, error handling, current-condition parsing, and local-date grouping. Each tool retrieves just the requested dataset. When both tools run in one turn, they can reuse a successful city lookup.

## Security reflection

- **Scope checks before inference.** Python matches a limited set of weather-question patterns and rejects recognizable instruction overrides, credential requests, and mixed requests. The model receives a small record containing the validated city and requested tool names. This narrow grammar can also reject an unfamiliar phrasing, so the chat shows examples users can rephrase.
- **Tool validation and usage limits.** The app binds just the weather tools required for the question. Before execution, it checks each call against the requested tool names and verifies that the city matches the one screened in the user request. Extra arguments, malformed calls, and duplicates are rejected. Each turn permits at most two model invocations and two tool calls. OpenWeather requests use fixed HTTPS endpoints and timeouts.
- **Credential and response handling.** Git ignores local `.env` files and virtual environments. The sample file contains placeholders. The app disables tracing for lookups, suppresses routine HTTP request logs that could include the OpenWeather key, and uses safe error messages in chat. Weather data is formatted in Python from validated provider fields, so model prose cannot introduce invented readings.

## Offline tests

```sh
python -m pytest -q
```

The tests cover weather parsing, imperial units, forecast date grouping, invalid and ambiguous cities, provider errors, request screening, tool limits, and chat rendering. They use placeholder credentials and consume no xAI or OpenWeather credits.
