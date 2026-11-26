from pathlib import Path
import streamlit as st
from weather_agent import run_weather_query

st.set_page_config(page_title="Weather & Storm Prediction Agent", page_icon="⛈️", layout="centered")

st.title("⛈️ Weather Analysis & Storm Prediction Agent")
st.caption("Live global weather, coming-hours storm/rain predictions, and downloadable news-feed PDFs.")

city = st.text_input("City (worldwide)", value="Lahore")
hours = st.slider("Forecast window (hours)", min_value=3, max_value=24, value=12)
query = st.text_area(
    "Ask about weather, rain, or storm risk",
    value=f"Give live weather updates for {city} and predict rain or storm risk over the next {hours} hours.",
    height=90,
)

if st.button("Analyze & Generate PDF", type="primary"):
    if not query.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Fetching live weather data and generating news brief..."):
            try:
                report_text, pdf_path = run_weather_query(query.strip())
                st.session_state["report_text"] = report_text
                st.session_state["pdf_path"] = pdf_path
            except Exception as exc:
                st.error(f"Error running agent: {exc}")

if "report_text" in st.session_state:
    st.markdown("### Analysis & Forecast")
    st.markdown(st.session_state["report_text"])

    pdf_file = st.session_state.get("pdf_path")
    if pdf_file and Path(pdf_file).exists():
        pdf_bytes = Path(pdf_file).read_bytes()
        st.download_button(
            label="📄 Download News Feed PDF",
            data=pdf_bytes,
            file_name=Path(pdf_file).name,
            mime="application/pdf",
        )