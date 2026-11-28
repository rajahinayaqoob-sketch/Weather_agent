import os
import re
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv
from fpdf import FPDF
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from deepagents import create_deep_agent

load_dotenv()

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# WMO weather codes -> (label, emoji)
# --------------------------------------------------------------------------
WMO = {
    0: ("Clear sky", "☀️"), 1: ("Mainly clear", "🌤️"), 2: ("Partly cloudy", "⛅"), 3: ("Overcast", "☁️"),
    45: ("Fog", "🌫️"), 48: ("Rime fog", "🌫️"),
    51: ("Light drizzle", "🌦️"), 53: ("Drizzle", "🌦️"), 55: ("Dense drizzle", "🌦️"),
    56: ("Freezing drizzle", "🌧️"), 57: ("Heavy freezing drizzle", "🌧️"),
    61: ("Light rain", "🌧️"), 63: ("Moderate rain", "🌧️"), 65: ("Heavy rain", "🌧️"),
    66: ("Freezing rain", "🌧️"), 67: ("Heavy freezing rain", "🌧️"),
    71: ("Light snow", "🌨️"), 73: ("Moderate snow", "🌨️"), 75: ("Heavy snow", "❄️"), 77: ("Snow grains", "❄️"),
    80: ("Light showers", "🌦️"), 81: ("Moderate showers", "🌧️"), 82: ("Violent showers", "⛈️"),
    85: ("Snow showers", "🌨️"), 86: ("Heavy snow showers", "❄️"),
    95: ("Thunderstorm", "⛈️"), 96: ("Thunderstorm with hail", "⛈️"), 99: ("Severe thunderstorm with hail", "⛈️"),
}


def describe_code(code) -> tuple[str, str]:
    try:
        return WMO.get(int(code), ("Unknown", "🌡️"))
    except (TypeError, ValueError):
        return ("Unknown", "🌡️")


# --------------------------------------------------------------------------
# Live data
# --------------------------------------------------------------------------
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
        raise ValueError(f"Could not find a location called '{city}'. Check the spelling and try again.")
    return results[0]


def fetch_weather(city: str, hours: int = 12) -> dict:
    """Return structured live weather + hourly forecast for a city."""
    place = _geocode_city(city)
    lat, lon = place["latitude"], place["longitude"]
    resolved = f"{place.get('name')}, {place.get('country', '')}".strip(", ")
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
    cur = data.get("current", {}) or {}
    hourly = data.get("hourly", {}) or {}

    def pick(key, i):
        arr = hourly.get(key) or []
        return arr[i] if i < len(arr) else None

    rows = []
    for i, t in enumerate((hourly.get("time") or [])[:forecast_hours]):
        rows.append({
            "time": t,
            "temp": pick("temperature_2m", i),
            "rain_prob": pick("precipitation_probability", i),
            "rain": pick("rain", i),
            "wind": pick("wind_speed_10m", i),
            "gust": pick("wind_gusts_10m", i),
            "code": pick("weather_code", i),
        })

    return {
        "place": resolved,
        "lat": lat,
        "lon": lon,
        "timezone": data.get("timezone"),
        "hours": forecast_hours,
        "current": {
            "time": cur.get("time"),
            "temp": cur.get("temperature_2m"),
            "humidity": cur.get("relative_humidity_2m"),
            "rain": cur.get("rain"),
            "wind": cur.get("wind_speed_10m"),
            "gust": cur.get("wind_gusts_10m"),
            "code": cur.get("weather_code"),
        },
        "hourly": rows,
    }


def format_weather_text(w: dict) -> str:
    c = w["current"]
    lines = [
        f"Location: {w['place']} ({w['lat']}, {w['lon']}) | Timezone: {w['timezone']}",
        f"Current: Temp={c['temp']}C, Humidity={c['humidity']}%, Rain={c['rain']}mm, "
        f"Wind={c['wind']}km/h, Gusts={c['gust']}km/h, WeatherCode={c['code']} ({describe_code(c['code'])[0]})",
        f"Next {w['hours']} hours:",
    ]
    for r in w["hourly"]:
        lines.append(
            f"  - {r['time']} | Temp={r['temp']}C | RainProb={r['rain_prob']}% | Rain={r['rain']}mm | "
            f"Wind={r['wind']}km/h | Gusts={r['gust']}km/h | Code={r['code']} ({describe_code(r['code'])[0]})"
        )
    return "\n".join(lines)


def assess_risk(w: dict) -> dict:
    """Simple rule-based storm/rain risk indicator shown next to the AI analysis."""
    rows, cur = w["hourly"], w["current"]
    codes = [r["code"] for r in rows if r["code"] is not None]
    if cur.get("code") is not None:
        codes.append(cur["code"])
    max_gust = max([r["gust"] or 0 for r in rows] + [cur.get("gust") or 0])
    max_prob = max([r["rain_prob"] or 0 for r in rows], default=0)
    max_rain = max([r["rain"] or 0 for r in rows], default=0)
    total_rain = sum(r["rain"] or 0 for r in rows)

    score, reasons = 0, []
    if any(c in (95, 96, 99) for c in codes):
        score = 2
        reasons.append("Thunderstorm weather codes (95/96/99) appear in the forecast")
    if max_gust >= 60:
        score = 2
        reasons.append(f"Strong wind gusts up to {max_gust:.0f} km/h")
    elif max_gust >= 40:
        score = max(score, 1)
        reasons.append(f"Gusty winds up to {max_gust:.0f} km/h")
    if max_rain >= 5 or (max_prob >= 80 and total_rain >= 2):
        score = 2
        reasons.append(f"Heavy rain likely (peak {max_rain:.1f} mm/h, up to {max_prob:.0f}% chance)")
    elif max_prob >= 60 or max_rain >= 1:
        score = max(score, 1)
        reasons.append(f"Rain possible (up to {max_prob:.0f}% chance, {total_rain:.1f} mm total)")
    if not reasons:
        reasons.append("No significant rain, wind or thunderstorm signals in this window")

    level, color, emoji = [("Low", "#16a34a", "🟢"), ("Moderate", "#d97706", "🟠"), ("High", "#dc2626", "🔴")][score]
    return {"score": score, "level": level, "color": color, "emoji": emoji, "reasons": reasons}


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------
def _latin(text: str) -> str:
    """Make text safe for the built-in Helvetica font (latin-1 only); drops emoji."""
    swaps = {"–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "•": "-", "…": "...", "\u00a0": " "}
    for k, v in swaps.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "ignore").decode("latin-1")


def _strip_md(text: str) -> str:
    return re.sub(r"[*`]", "", text).strip()


class _BriefPDF(FPDF):
    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Data: Open-Meteo | AI-generated analysis, verify with official weather services | Page {self.page_no()}",
                  align="C")


def create_pdf(city: str, headline: str, analysis_text: str, weather: dict | None = None) -> str:
    """Build a news-ready PDF brief and return its file path."""
    safe_city = "".join(c if c.isalnum() else "_" for c in city).strip("_") or "city"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = REPORTS_DIR / f"{safe_city}_weather_brief_{stamp}.pdf"

    pdf = _BriefPDF()
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()

    # Banner
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 34, "F")
    pdf.set_xy(12, 8)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 9, "WEATHER & STORM BULLETIN", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(12)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _latin(f"{city}  |  Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(42)

    # Headline
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 8, _latin(_strip_md(headline))[:160], new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    if weather:
        risk = assess_risk(weather)
        rgb = tuple(int(risk["color"][i:i + 2], 16) for i in (1, 3, 5))
        pdf.set_fill_color(*rgb)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(62, 8, f"STORM RISK: {risk['level'].upper()}", fill=True, align="C", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

        c = weather["current"]
        label, _ = describe_code(c["code"])
        items = [("CONDITION", label), ("TEMP", f"{c['temp']} C"), ("HUMIDITY", f"{c['humidity']} %"),
                 ("WIND", f"{c['wind']} km/h"), ("GUSTS", f"{c['gust']} km/h"), ("RAIN NOW", f"{c['rain']} mm")]
        w = 190 / len(items)
        pdf.set_fill_color(236, 242, 250)
        pdf.set_text_color(100, 116, 139)
        pdf.set_font("Helvetica", "", 7)
        for lab, _v in items:
            pdf.cell(w, 6, lab, fill=True, align="C", border=0, new_x="RIGHT", new_y="TOP")
        pdf.ln(6)
        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "B", 10)
        for _l, val in items:
            pdf.cell(w, 9, _latin(str(val)), fill=True, align="C", border=0, new_x="RIGHT", new_y="TOP")
        pdf.ln(13)

    # Analysis body (light markdown support)
    for raw in analysis_text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            pdf.ln(2)
            continue
        heading = re.match(r"^\s*#{1,6}\s*(.+)$", line)
        bullet = re.match(r"^\s*[-*•]\s+(.+)$", line)
        if heading:
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_text_color(30, 64, 175)
            pdf.multi_cell(0, 7, _latin(_strip_md(heading.group(1))), new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", "", 10.5)
            pdf.set_text_color(30, 41, 59)
            if bullet:
                pdf.set_x(14)
                pdf.multi_cell(0, 5.8, "- " + _latin(_strip_md(bullet.group(1))), new_x="LMARGIN", new_y="NEXT")
            else:
                pdf.multi_cell(0, 5.8, _latin(_strip_md(line)), new_x="LMARGIN", new_y="NEXT")

    # Hourly table
    if weather and weather["hourly"]:
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(30, 64, 175)
        pdf.cell(0, 8, "Hourly forecast data", new_x="LMARGIN", new_y="NEXT")
        cols = [("Time", 32), ("Temp C", 18), ("Rain %", 18), ("Rain mm", 20), ("Wind", 22), ("Gust", 22), ("Condition", 58)]
        pdf.set_fill_color(15, 23, 42)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 8.5)
        for name, cw in cols:
            pdf.cell(cw, 7, name, fill=True, align="C", new_x="RIGHT", new_y="TOP")
        pdf.ln(7)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(30, 41, 59)
        for n, r in enumerate(weather["hourly"][:24]):
            pdf.set_fill_color(*((241, 245, 249) if n % 2 == 0 else (255, 255, 255)))
            vals = [str(r["time"]).replace("T", " ")[5:], r["temp"], r["rain_prob"], r["rain"], r["wind"], r["gust"],
                    describe_code(r["code"])[0]]
            for (name, cw), v in zip(cols, vals):
                pdf.cell(cw, 6.5, _latin("-" if v is None else str(v)), fill=True, align="C", new_x="RIGHT", new_y="TOP")
            pdf.ln(6.5)

    pdf.output(str(path))
    return str(path)


# --------------------------------------------------------------------------
# Tools + agent
# --------------------------------------------------------------------------
@tool
def get_live_weather_and_forecast(city: str, hours: int = 12) -> str:
    """Fetches current weather and hourly forecast (temperature, rain probability, rain volume,
    wind, gusts and WMO weather codes) for any city worldwide to assess rain and storm risk."""
    return format_weather_text(fetch_weather(city, hours))


@tool
def save_news_pdf(city: str, headline: str, analysis_text: str) -> str:
    """Saves a weather and storm-prediction brief as a PDF file and returns the file path."""
    return create_pdf(city, headline, analysis_text)


_FORMAT = """Format your final answer EXACTLY like this (markdown, no tables):

HEADLINE: <one crisp news-style headline, max 90 characters>

## Current Conditions
<2-3 sentences>

## Rain & Storm Outlook
<time-specific forecast, with bullet points for key windows>

## Risk Level
<Low / Moderate / High, with a one-line reason>

## Safety Advice
<3-4 short bullet points>

## News-Ready Summary
<one short paragraph suitable for a news feed>
"""

SYSTEM_PROMPT = """You are a global meteorology and storm-prediction analyst for newsrooms.
1. Always call `get_live_weather_and_forecast` for the requested city and forecast window.
2. Analyse current conditions plus upcoming hourly rain probability, rainfall volume, wind gusts and WMO weather codes (95, 96, 99 = thunderstorms) to predict rain and storm risk for the coming hours. Mention specific times.
3. Answer the user's question directly if they asked one.
4. Do NOT save or generate any PDF. The app does that separately.
5. """ + _FORMAT

# Used by "quota saver" mode: live data is passed in directly, so only ONE model request is needed.
FAST_PROMPT = """You are a global meteorology and storm-prediction analyst for newsrooms.
You are given live weather data. Use only that data.
1. Analyse current conditions plus upcoming hourly rain probability, rainfall volume, wind gusts and WMO weather codes (95, 96, 99 = thunderstorms) to predict rain and storm risk for the coming hours. Mention specific times.
2. Answer the user's question directly if they asked one.
3. """ + _FORMAT


# --------------------------------------------------------------------------
# Models, quota handling and fallbacks
# --------------------------------------------------------------------------
DEFAULT_MODEL = "google_genai:gemini-3.8-flash"
DEFAULT_FALLBACKS = "google_genai:gemini-3.8-flash,google_genai:gemini-3.8-flash-lite,google_genai:gemini-3.8-flash"


class QuotaExhausted(Exception):
    """Raised when every configured model has hit its Gemini quota / rate limit."""


def _with_provider(name: str) -> str:
    return name if ":" in name else f"google_genai:{name}"


def model_candidates() -> list[str]:
    """Primary model first, then fallbacks. Each Gemini model has its own separate quota."""
    primary = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", DEFAULT_FALLBACKS).split(",")
    seen, out = set(), []
    for m in [primary, *fallbacks]:
        m = _with_provider(m.strip()) if m.strip() else ""
        if m and m not in seen:
            seen.add(m)
            out.append(m)
    return out


def is_quota_error(e: Exception) -> bool:
    t = str(e).upper()
    return "429" in t or "RESOURCE_EXHAUSTED" in t or "RATE LIMIT" in t or "QUOTA" in t


_AGENTS: dict = {}


def build_weather_agent(model_name: str | None = None):
    return create_deep_agent(
        model=model_name or model_candidates()[0],
        tools=[get_live_weather_and_forecast],
        system_prompt=SYSTEM_PROMPT,
    )


def _get_agent(model_name: str):
    if model_name not in _AGENTS:
        _AGENTS[model_name] = build_weather_agent(model_name)
    return _AGENTS[model_name]


def extract_text(content) -> str:
    """Normalize string or content-block output into plain text."""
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


def run_analysis(city: str, hours: int, question: str = "", weather: dict | None = None,
                 fast: bool = False) -> tuple[str, str]:
    """Run the analysis. Returns (answer_text, model_used).

    Tries the primary model, then falls back to the others if a quota error (429) occurs.
    fast=True skips the agent loop: live data is fetched once and a single model call is made.
    """
    q = question.strip() or f"Will there be rain or storms in {city} in the next {hours} hours? Give a live update."
    prompt = f"City: {city}\nForecast window: {hours} hours\nUser request: {q}"
    last_error = None
    for model in model_candidates():
        try:
            if fast:
                data = weather or fetch_weather(city, hours)
                llm = init_chat_model(model)
                out = llm.invoke([
                    SystemMessage(content=FAST_PROMPT),
                    HumanMessage(content=f"{prompt}\n\nLIVE DATA:\n{format_weather_text(data)}"),
                ])
                return extract_text(out.content), model
            response = _get_agent(model).invoke({"messages": [HumanMessage(content=prompt)]})
            messages = response.get("messages", [])
            return (extract_text(messages[-1].content) if messages else "No response generated."), model
        except Exception as e:
            if is_quota_error(e):
                last_error = e
                continue
            raise
    raise QuotaExhausted(str(last_error))


def split_headline(text: str, fallback: str = "Weather & Storm Update") -> tuple[str, str]:
    """Pull the 'HEADLINE:' line out of the agent's answer."""
    lines = text.strip().splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^\s*\**HEADLINE:?\**:?\s*(.+)$", ln, flags=re.I)
        if m:
            headline = _strip_md(m.group(1))
            body = "\n".join(lines[:i] + lines[i + 1:]).strip()
            return headline, body
    return fallback, text.strip()
