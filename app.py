# Present the Streamlit weather chat and load local credentials for each lookup.

from pathlib import Path

import httpx
import streamlit as st
from dotenv import dotenv_values
from langsmith import tracing_context

from chatbot import MODEL_ERROR, answer_weather, create_model, screen_request
from openweather import OpenWeatherClient
from weather_tools import make_weather_tools


PLACEHOLDERS = {"your_xai_api_key_here", "your_openweather_api_key_here"}


def load_credentials():
    try:
        config = dotenv_values(Path(__file__).with_name(".env"), interpolate=False)
    except (OSError, UnicodeError):
        return "", ""
    return tuple(
        (config.get(name) or "").strip()
        for name in ("XAI_API_KEY", "OPENWEATHER_API_KEY")
    )


def redact(text, secrets):
    for secret in secrets:
        if secret and secret not in PLACEHOLDERS:
            text = text.replace(secret, "[redacted]")
    return text


def run():
    st.set_page_config(page_title="Weather Chatbot", page_icon="⛅")
    st.title("⛅ Weather Chatbot")
    st.caption("Current conditions and five-day forecasts · °F and mph")
    st.session_state.setdefault("messages", [])

    with st.sidebar:
        st.subheader("Try asking")
        st.markdown("- What's the weather in Chicago, IL?\n"
                    "- Show me the five-day forecast for Miami, FL\n"
                    "- How windy is it in Seattle, WA?")
        st.caption("Weather data from OpenWeather")
        if st.button("Clear chat"):
            st.session_state.messages.clear()
            st.rerun()

    for role, message in st.session_state.messages:
        with st.chat_message(role):
            if role == "user":
                st.text(message)
            else:
                st.markdown(message)

    question = st.chat_input("Ask about the weather in a city", max_chars=300)
    if question is None:
        return

    keys = load_credentials()
    display_question = redact(question, keys)
    with st.chat_message("user"):
        st.text(display_question)
    st.session_state.messages.append(("user", display_question))

    with st.chat_message("assistant"):
        try:
            location, requested = screen_request(question, keys)
        except ValueError as error:
            reply = str(error)
        else:
            if any(not key or key in PLACEHOLDERS for key in keys):
                reply = "Add both API keys to the local .env file, then ask again."
            else:
                try:
                    with (
                        st.spinner("Looking up the weather…"),
                        httpx.Client(timeout=5, trust_env=False) as http,
                        tracing_context(enabled=False),
                    ):
                        model = create_model(keys[0])
                        tools = make_weather_tools(OpenWeatherClient(http, keys[1]))
                        reply = answer_weather(location, requested, model, tools)
                except Exception:
                    reply = MODEL_ERROR
        reply = redact(reply, keys)
        st.markdown(reply)
    st.session_state.messages.append(("assistant", reply))


if __name__ == "__main__":
    run()
