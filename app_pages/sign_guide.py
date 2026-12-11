"""Page 5: 35-Class 3D Sign Language Encyclopedia & Pose Inspector."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from src.components_3d import render_3d_hand_viewer
from src.data_loader import CLASSES, load_knowledge_base, load_landmark_prototypes_and_manifold

kb = load_knowledge_base()
proto_data = load_landmark_prototypes_and_manifold()
prototypes = proto_data.get("prototypes", {})

if "guide_selected_sign" not in st.session_state:
    st.session_state["guide_selected_sign"] = "A"

# Top Interactive 3D Pose Inspector for any selected sign
st.subheader(":material/sign_language: Interactive 3D sign inspector")

ctrl_cols = st.columns([1.2, 1.8])
with ctrl_cols[0]:
    selected_sign = st.selectbox(
        "Inspect any ISL sign in 3D",
        CLASSES,
        index=CLASSES.index(st.session_state["guide_selected_sign"])
        if st.session_state["guide_selected_sign"] in CLASSES
        else 0,
    )
    st.session_state["guide_selected_sign"] = selected_sign
with ctrl_cols[1]:
    cat_filter = st.segmented_control(
        "Filter encyclopedia grid",
        ["All 35 Signs", "Numbers (1-9)", "Alphabets (A-Z)"],
        default="All 35 Signs",
    )

inspector_cols = st.columns([1.25, 1.0], gap="large")

with inspector_cols[0]:
    render_3d_hand_viewer(
        prototypes.get(selected_sign),
        title=f"3D Median Landmark Pose · Sign '{selected_sign}'",
        sign_label=selected_sign,
        detected=True,
        subtitle=f"Computed from dataset-wide median 42-D landmarks for Sign '{selected_sign}'",
        height=390,
        key="guide_3d_inspector",
    )

with inspector_cols[1]:
    info = kb.get(selected_sign, {})
    with st.container(border=True):
        st.markdown(f"### Sign **'{selected_sign}'**")
        sample_p = Path(f"sample_images/{selected_sign}.jpg")
        if sample_p.exists():
            st.image(Image.open(sample_p), caption=f"Benchmark reference image · Sign '{selected_sign}'", width=210)
        st.write(f"**Anatomical posture:** {info.get('description', 'Standard ISL hand configuration.')}")
        st.write(f"**Key features:** {info.get('key_features', 'Distinct finger configuration.')}")
        if info.get("common_confusion"):
            st.warning(f"**Confusion note:** {info['common_confusion']}", icon=":material/info:")

st.space("small")

# Filterable 35-Class Reference Grid
st.subheader(":material/grid_view: 35-class reference gallery")
search_q = st.text_input("Search sign or anatomical keyword (e.g. 'fist', 'loop', 'thumb')", "").strip().lower()

filtered = CLASSES
if cat_filter == "Numbers (1-9)":
    filtered = [c for c in CLASSES if c.isdigit()]
elif cat_filter == "Alphabets (A-Z)":
    filtered = [c for c in CLASSES if c.isalpha()]

if search_q:
    filtered = [
        c for c in filtered
        if search_q in c.lower()
        or search_q in kb.get(c, {}).get("description", "").lower()
        or search_q in kb.get(c, {}).get("key_features", "").lower()
    ]

if not filtered:
    st.caption("No signs match your filter.")
else:
    cols = st.columns(3)
    for idx, sign in enumerate(filtered):
        s_info = kb.get(sign, {})
        with cols[idx % 3]:
            with st.container(border=True):
                head_c1, head_c2 = st.columns([1.4, 1.0])
                head_c1.markdown(f"#### Sign '{sign}'")
                if head_c2.button("View 3D", key=f"btn_3d_{sign}", width="stretch"):
                    st.session_state["guide_selected_sign"] = sign
                    st.rerun()

                img_path = Path(f"sample_images/{sign}.jpg")
                if img_path.exists():
                    st.image(Image.open(img_path), width="stretch")
                st.write(s_info.get("description", "Standard ISL hand sign."))
                st.caption(f"Key cue: {s_info.get('key_features', '')}")
