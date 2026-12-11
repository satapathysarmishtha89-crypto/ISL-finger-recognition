"""
Multimodal Indian Sign Language (ISL) Fingerspelling Recognition Studio (3D Frontend)
===================================================================================
Canonical entry point for Streamlit Community Cloud and local deployment.
"""

from __future__ import annotations

import os
import streamlit as st

st.set_page_config(
    page_title="ISL 3D Multimodal Recognition Studio",
    page_icon=":material/sign_language:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Initialize shared session state
if "gemini_api_key" not in st.session_state:
    st.session_state["gemini_api_key"] = os.getenv("GEMINI_API_KEY", "")
if "fusion_w" not in st.session_state:
    st.session_state["fusion_w"] = 0.69

# Sidebar settings
with st.sidebar:
    st.markdown("### :material/tune: Studio configuration")
    st.session_state["gemini_api_key"] = st.text_input(
        "Gemini API key (optional)",
        type="password",
        value=st.session_state["gemini_api_key"],
        help="Add a Gemini API key to enable live generative disambiguation coaching.",
    )
    st.markdown("### :material/dataset: Dataset & model facts")
    st.caption(
        "• **Dataset:** 17,292 images across 35 ISL classes (`1`–`9`, `A`–`Z`)\n"
        "• **Detection:** MediaPipe HandLandmarker (98.32%)\n"
        "• **Best Overall (MCDA 92.61):** Hybrid Late Fusion ($w^*=0.69$, 99.96% Std Acc)\n"
        "• **OOD Champion:** EfficientNet-B0 (99.42% Signer, 98.64% BG)\n"
        "• **Edge Leader:** MobileNetV2 (13.37 MB, 0.004 ms/img)"
    )

# Top multipage navigation
pages = [
    st.Page("app_pages/live_studio.py", title="3D Live Studio", icon=":material/view_in_ar:"),
    st.Page("app_pages/pipeline_3d.py", title="3D Architecture", icon=":material/hub:"),
    st.Page("app_pages/benchmarks.py", title="Benchmarks & Stats", icon=":material/analytics:"),
    st.Page("app_pages/explainability_3d.py", title="3D Manifold & XAI", icon=":material/scatter_plot:"),
    st.Page("app_pages/sign_guide.py", title="3D Sign Encyclopedia", icon=":material/sign_language:"),
]

page = st.navigation(pages, position="top")

# Shared compact header bar
st.title(f"{page.icon} ISL 3D Multimodal Studio — {page.title}")

page.run()
