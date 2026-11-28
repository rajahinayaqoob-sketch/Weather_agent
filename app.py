import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Storm Watch | Weather & Storm Prediction Agent", page_icon="⛈️", layout="wide")

# Streamlit Cloud: copy secrets into env vars before the agent is built
try:
    for _k in ("GOOGLE_API_KEY", "GEMINI_MODEL"):
        if _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass  # no secrets file locally; .env is used instead

from weather_agent import (  # noqa: E402
    QuotaExhausted, assess_risk, create_pdf, describe_code,
    fetch_weather, model_candidates, run_analysis, split_headline,
)

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0ea5e9 100%);
    border-radius: 22px; padding: 2.2rem 2.4rem; color: #fff; margin-bottom: 1.2rem;
    box-shadow: 0 10px 30px rgba(14,165,233,.25);
}
.hero h1 {margin: 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -.5px; color: #fff;}
.hero p {margin: .4rem 0 0; opacity: .88; font-size: 1.02rem;}
.pill {display:inline-block; background: rgba(255,255,255,.16); border-radius: 999px;
       padding: .2rem .8rem; font-size: .78rem; margin: .8rem .4rem 0 0;}
.mcard {background: rgba(148,163,184,.12); border: 1px solid rgba(148,163,184,.28);
        border-radius: 16px; padding: 1rem .6rem; text-align: center; height: 100%;}
.mcard .v {font-size: 1.55rem; font-weight: 750; line-height: 1.2;}
.mcard .l {font-size: .72rem; opacity: .7; text-transform: uppercase; letter-spacing: .07em; margin-top: .25rem;}
.risk {border-radius: 16px; padding: 1rem 1.3rem; color: #fff; margin: 1rem 0 .4rem;}
.risk .t {font-size: 1.15rem; font-weight: 750;}
.risk ul {margin: .4rem 0 0 1.1rem; padding: 0; font-size: .92rem;}
.sect {font-size: 1.05rem; font-weight: 700; margin: 1.1rem 0 .5rem;}
div.stButton > button {border-radius: 12px; font-weight: 650; padding: .65rem 1rem;}
div.stDownloadButton > button {border-radius: 12px; font-weight: 650; padding: .65rem 1rem;}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
st.session_state.setdefault("city", "Lahore")
st.session_state.setdefault("hours", 12)
st.session_state.setdefault("question", "")
st.session_state.setdefault("result", None)
st.session_state.setdefault("pdf", None)
st.session_state.setdefault("fast", False)
st.session_state.setdefault("cache", {})


def set_city(c: str):
    st.session_state.city = c


api_ok = bool(os.getenv("GOOGLE_API_KEY"))

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⛈️ Storm Watch")
    st.caption("AI weather analyst built with LangChain Deep Agents, Gemini and Open-Meteo.")
    st.markdown("**How it works**")
    st.markdown(
        "1. Pick a city and time window\n"
        "2. Click **Analyze** for live data + AI storm analysis\n"
        "3. Click **Generate PDF** for a news-feed brief\n"
        "4. Download the PDF"
    )
    st.divider()
    st.markdown("**Status**")
    st.write("🟢 API key loaded" if api_ok else "🔴 GOOGLE_API_KEY missing")
    st.caption("Models (auto-fallback if a quota is hit):")
    for _m in model_candidates():
        st.caption(f"• `{_m.split(':')[-1]}`")
    st.toggle("⚡ Quota saver mode", key="fast",
              help="Uses 1 AI request per analysis instead of several. Recommended on the free tier.")
    st.caption("AI-generated analysis. For safety decisions always follow official weather authorities.")

# --------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <h1>⛈️ Storm Watch</h1>
  <p>Live weather for any city on Earth, plus AI rain and storm predictions for the coming hours,
     ready to export as a news-feed PDF.</p>
  <span class="pill">🌍 Worldwide cities</span><span class="pill">📡 Live data</span>
  <span class="pill">🧠 Deep Agent analysis</span><span class="pill">📄 PDF export</span>
</div>
""",
    unsafe_allow_html=True,
)

if not api_ok:
    st.error("GOOGLE_API_KEY is not set. Add it to a local `.env` file or to Streamlit secrets, then reload.")

# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
with st.container(border=True):
    c1, c2 = st.columns([3, 2])
    c1.text_input("📍 City", key="city", placeholder="e.g. Lahore, London, Tokyo")
    c2.slider("⏱️ Forecast window (hours)", 3, 48, key="hours")

    st.caption("Popular cities")
    chips = ["Lahore", "Karachi", "Islamabad", "London", "New York", "Tokyo", "Dubai", "Sydney"]
    for col, name in zip(st.columns(len(chips)), chips):
        col.button(name, key=f"chip_{name}", on_click=set_city, args=(name,), width="stretch")

    st.text_area(
        "💬 Your question (optional)", key="question", height=80,
        placeholder="e.g. Will there be thunderstorms tonight? Should outdoor events be postponed?",
    )

    b1, b2 = st.columns(2)
    analyze_clicked = b1.button("🔍  Analyze Weather & Storm Risk", type="primary",
                                width="stretch", disabled=not api_ok)
    pdf_clicked = b2.button("📄  Generate PDF Brief", width="stretch",
                            disabled=st.session_state.result is None,
                            help="Run an analysis first" if st.session_state.result is None else None)

# --------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------
if analyze_clicked:
    city = st.session_state.city.strip()
    if not city:
        st.warning("Please enter a city name.")
    else:
        done = False
        with st.status("Running analysis...", expanded=True) as status:
            try:
                key = (city.lower(), st.session_state.hours, st.session_state.question.strip().lower(),
                       st.session_state.fast)
                cached = st.session_state.cache.get(key)
                if cached and time.time() - cached[0] < 600:
                    st.write("♻️ Reusing an identical analysis from the last 10 minutes (saves AI quota)...")
                    st.session_state.result = cached[1]
                else:
                    st.write(f"📡 Fetching live data for **{city}**...")
                    weather = fetch_weather(city, st.session_state.hours)
                    st.write("🧠 " + ("Analysing with a single AI request..." if st.session_state.fast
                                      else "Deep agent is analysing rain and storm risk..."))
                    raw, model_used = run_analysis(city, st.session_state.hours, st.session_state.question,
                                                   weather=weather, fast=st.session_state.fast)
                    headline, body = split_headline(raw)
                    result = {
                        "city": city, "place": weather["place"], "weather": weather,
                        "headline": headline, "body": body, "risk": assess_risk(weather),
                        "model": model_used.split(":")[-1],
                        "at": datetime.now().strftime("%d %b %Y, %H:%M"),
                    }
                    st.session_state.result = result
                    st.session_state.cache[key] = (time.time(), result)
                st.session_state.pdf = None
                status.update(label="Analysis complete", state="complete", expanded=False)
                done = True
            except QuotaExhausted:
                status.update(label="AI quota reached", state="error")
                st.error(
                    "⚠️ The Gemini free-tier quota is used up on all configured models. "
                    "Daily limits reset at midnight Pacific time. To keep going now: turn on "
                    "**Quota saver mode** in the sidebar, add other models to `GEMINI_FALLBACK_MODELS`, "
                    "or enable billing in Google AI Studio."
                )
            except ValueError as e:
                status.update(label="City not found", state="error")
                st.error(str(e))
            except Exception as e:
                status.update(label="Analysis failed", state="error")
                st.error(f"Something went wrong: {e}")
        if done:
            st.rerun()  # refresh so the PDF button becomes enabled

if pdf_clicked and st.session_state.result:
    r = st.session_state.result
    with st.spinner("Building PDF brief..."):
        try:
            path = create_pdf(r["place"], r["headline"], r["body"], r["weather"])
            st.session_state.pdf = {"bytes": Path(path).read_bytes(), "name": Path(path).name}
        except Exception as e:
            st.error(f"Could not create the PDF: {e}")

if st.session_state.pdf:
    st.success("✅ PDF brief is ready.")
    st.download_button(
        "⬇️  Download PDF Brief", data=st.session_state.pdf["bytes"],
        file_name=st.session_state.pdf["name"], mime="application/pdf", width="stretch",
    )

# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
r = st.session_state.result
if r:
    w, cur, risk = r["weather"], r["weather"]["current"], r["risk"]
    label, emoji = describe_code(cur["code"])

    st.markdown(f"## {emoji} {r['place']}")
    st.caption(f"Analysis generated {r['at']}  |  Timezone: {w['timezone']}  |  Next {w['hours']} hours  |  Model: {r.get('model', '-')}")

    cards = [
        (f"{cur['temp']}°C", "Temperature"), (f"{cur['humidity']}%", "Humidity"),
        (f"{cur['wind']} km/h", "Wind"), (f"{cur['gust']} km/h", "Gusts"),
        (f"{cur['rain']} mm", "Rain now"), (f"{emoji}", label),
    ]
    for col, (v, l) in zip(st.columns(len(cards)), cards):
        col.markdown(f'<div class="mcard"><div class="v">{v}</div><div class="l">{l}</div></div>',
                     unsafe_allow_html=True)

    reasons = "".join(f"<li>{x}</li>" for x in risk["reasons"])
    st.markdown(
        f'<div class="risk" style="background:{risk["color"]}"><div class="t">{risk["emoji"]} Storm risk: '
        f'{risk["level"]}</div><ul>{reasons}</ul></div>',
        unsafe_allow_html=True,
    )

    df = pd.DataFrame(w["hourly"])
    df["time"] = pd.to_datetime(df["time"])

    tab1, tab2, tab3 = st.tabs(["🧠 AI Analysis", "📈 Charts", "🕒 Hourly Data"])

    with tab1:
        st.markdown(f"### {r['headline']}")
        st.markdown(r["body"])

    with tab2:
        idx = df.set_index("time")
        st.markdown('<div class="sect">Chance of rain (%)</div>', unsafe_allow_html=True)
        st.area_chart(idx[["rain_prob"]].rename(columns={"rain_prob": "Rain probability %"}), height=220)
        ca, cb = st.columns(2)
        with ca:
            st.markdown('<div class="sect">Rainfall (mm/h)</div>', unsafe_allow_html=True)
            st.bar_chart(idx[["rain"]].rename(columns={"rain": "Rain mm"}), height=220)
        with cb:
            st.markdown('<div class="sect">Wind & gusts (km/h)</div>', unsafe_allow_html=True)
            st.line_chart(idx[["wind", "gust"]].rename(columns={"wind": "Wind", "gust": "Gusts"}), height=220)
        st.markdown('<div class="sect">Temperature (°C)</div>', unsafe_allow_html=True)
        st.line_chart(idx[["temp"]].rename(columns={"temp": "Temperature °C"}), height=200)

    with tab3:
        table = pd.DataFrame({
            "Time": df["time"].dt.strftime("%a %d %b, %H:%M"),
            "Condition": [f"{describe_code(c)[1]} {describe_code(c)[0]}" for c in df["code"]],
            "Temp °C": df["temp"], "Rain %": df["rain_prob"], "Rain mm": df["rain"],
            "Wind km/h": df["wind"], "Gusts km/h": df["gust"],
        })
        st.dataframe(table, hide_index=True, width="stretch")
else:
    st.info("Choose a city and click **Analyze Weather & Storm Risk** to see live conditions and the AI forecast.")

st.caption("Data: Open-Meteo.com  |  Built with LangChain Deep Agents + Streamlit")
