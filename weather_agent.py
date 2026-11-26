import os
from datetime import datetime
from pathlib import Path
import requests
from fpdf import FPDF
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.messages import HumanMessage
from deepagents import create_deep_agent

load_dotenv()

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)


def _geocode_city(city: str) -> dict:
    """Resolve a city name to latitude, longitude, and timezone using Open-Meteo."""
    resp = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=15,
    )
    resp.raise_for_status()
    results = resp.json().get("results") or []
    if not results:
        raise ValueError(f"Could not find location '{city}'.")
    return results[0]


@tool
def get_live_weather_and_forecast(city: str, hours: int = 12) -> str:
    """Fetches current weather and hourly forecast (temperature, rain, wind, gusts,
    and weather codes) for any city worldwide to assess rain and storm risk."""
    place = _geocode_city(city)
    lat, lon = place["latitude"], place["longitude"]
    resolved_name = f"{place.get('name')}, {place.get('country', '')}".strip(", ")

    forecast_hours = max(1, min(int(hours), 48))
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,precipitation,rain,showers,weather_code,wind_speed_10m,wind_gusts_10m",
            "hourly": "temperature_2m,precipitation_probability,rain,weather_code,wind_speed_10m,wind_gusts_10m",
            "forecast_hours": forecast_hours,
            "timezone": "auto",
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    current = data.get("current", {})
    hourly = data.get("hourly", {})

    lines = [
        f"Location: {resolved_name} ({lat}, {lon})",
        f"Current: Temp={current.get('temperature_2m')}C, Humidity={current.get('relative_humidity_2m')}%, "
        f"Rain={current.get('rain')}mm, Wind={current.get('wind_speed_10m')}km/h, "
        f"Gusts={current.get('wind_gusts_10m')}km/h, WeatherCode={current.get('weather_code')}",
        f"Next {forecast_hours} hours:",
    ]

    times = hourly.get("time", [])
    for i in range(min(forecast_hours, len(times))):
        lines.append(
            f"  - {times[i]} | Temp={hourly['temperature_2m'][i]}C | "
            f"RainProb={hourly['precipitation_probability'][i]}% | "
            f"Rain={hourly['rain'][i]}mm | Wind={hourly['wind_speed_10m'][i]}km/h | "
            f"Gusts={hourly['wind_gusts_10m'][i]}km/h | Code={hourly['weather_code'][i]}"
        )

    return "\n".join(lines)


@tool
def save_news_pdf(city: str, headline: str, analysis_text: str) -> str:
    """Saves a formatted weather and storm-prediction brief as a PDF file for news feeds
    and returns the saved PDF file path."""
    safe_city = "".join(c if c.isalnum() else "_" for c in city).strip("_") or "city"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_path = REPORTS_DIR / f"{safe_city}_weather_brief_{timestamp}.pdf"

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Use core Helvetica and strip non-latin1 chars so FPDF never raises encoding errors
    clean_headline = headline.encode("latin-1", "replace").decode("latin-1")
    clean_body = analysis_text.encode("latin-1", "replace").decode("latin-1")

    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 10, f"Weather & Storm Bulletin: {clean_headline[:90]}")
    pdf.ln(2)

    pdf.set_font("Helvetica", "I", 10)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Location: {city}", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 6, clean_body)

    pdf.output(str(pdf_path))
    return str(pdf_path)


SYSTEM_PROMPT = """You are a global meteorology and storm-prediction analyst for newsrooms.
1. Always call `get_live_weather_and_forecast` for the requested city and timeframe.
2. Analyze current conditions plus upcoming hourly rain probability, rainfall volume, wind gusts, and WMO weather codes (codes 95, 96, 99 indicate thunderstorms) to predict storm and rain risk in the coming hours.
3. Provide clear current weather updates and a concise, news-ready storm/rain forecast.
4. Call `save_news_pdf` with a crisp headline and structured news-feed brief so the user can download the PDF report, and include the saved file path in your final answer."""


def build_weather_agent():
    model_name = os.getenv("GEMINI_MODEL", "google_genai:gemini-3.8-flash")
    return create_deep_agent(
        model=model_name,
        tools=[get_live_weather_and_forecast, save_news_pdf],
        system_prompt=SYSTEM_PROMPT,
    )


def extract_text(content) -> str:
    """Normalize string or content_blocks output into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p)
    return str(content)


def run_weather_query(prompt: str) -> tuple[str, str | None]:
    agent = build_weather_agent()
    response = agent.invoke({"messages": [HumanMessage(content=prompt)]})
    messages = response.get("messages", [])
    final_text = extract_text(messages[-1].content) if messages else "No response generated."

    # Find the newest PDF in reports/ created during this run
    pdfs = sorted(REPORTS_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    latest_pdf = str(pdfs[0]) if pdfs else None
    return final_text, latest_pdf