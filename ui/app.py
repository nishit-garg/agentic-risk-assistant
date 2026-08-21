import os
import httpx
import streamlit as st

# Configure page for both mobile & desktop viewports
st.set_page_config(
    page_title="Agentic Risk Assistant",
    page_icon="📈",
    layout="centered"
)

# App Title & Personal Attribution
st.title("📈 Financial Risk Assistant")
st.caption("Developed by **Nishit Garg**")

# Set backend host depending on whether running in Docker or locally
API_HOST = os.getenv("API_HOST", "http://api:8000")

# Input field
prompt = st.text_area(
    "Research Query",
    value="Compare AAPL and MSFT stock fundamentals and tell me which is a better buy.",
    height=120
)

if st.button("Generate Analysis", type="primary", use_container_width=True):
    if not prompt.strip():
        st.warning("Please enter a query.")
    else:
        with st.spinner("Multi-agent team analyzing financial data..."):
            try:
                # Call FastAPI backend inside Docker network
                response = httpx.post(
                    f"{API_HOST}/api/v1/research",
                    json={"prompt": prompt},
                    timeout=120.0
                )

                if response.status_code == 200:
                    data = response.json()
                    st.success("Analysis Complete")
                    st.markdown(data.get("report", "No report generated."))
                else:
                    st.error(f"Error {response.status_code}: {response.text}")
            except Exception as e:
                st.error(f"Could not connect to backend API: {e}")