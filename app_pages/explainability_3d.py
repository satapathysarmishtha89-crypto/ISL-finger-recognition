"""Page 4: Interactive 3D Latent Manifold & Visual Explainability (Grad-CAM + t-SNE)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from src.components_3d import render_3d_hand_viewer, render_3d_manifold_explorer
from src.data_loader import CLASSES, load_knowledge_base, load_landmark_prototypes_and_manifold

manifold_data = load_landmark_prototypes_and_manifold(max_points=1050)
kb = load_knowledge_base()
points = manifold_data.get("manifold_points", [])
explained_var = manifold_data.get("explained_variance", [0.0, 0.0, 0.0])
prototypes = manifold_data.get("prototypes", {})

st.subheader(":material/scatter_plot: Interactive 3D landmark manifold across 35 ISL classes")
st.caption(
    "Real 42-D normalized hand coordinates from preprocessing_output/landmarks_42d.npz projected into 3D via PCA. "
    "Drag to rotate, scroll to zoom, or click any 3D point to inspect its sign."
)

focus_preset = st.segmented_control(
    "Highlight confusion boundary",
    ["All 35 Classes", "B vs Q", "D vs 9", "U vs V", "H vs M", "2 vs 5", "Custom Class"],
    default="All 35 Classes",
)

highlight_classes: list[str] = []
if focus_preset == "B vs Q":
    highlight_classes = ["B", "Q"]
elif focus_preset == "D vs 9":
    highlight_classes = ["D", "9"]
elif focus_preset == "U vs V":
    highlight_classes = ["U", "V"]
elif focus_preset == "H vs M":
    highlight_classes = ["H", "M"]
elif focus_preset == "2 vs 5":
    highlight_classes = ["2", "5"]
elif focus_preset == "Custom Class":
    chosen_custom = st.multiselect("Select classes to highlight in 3D", CLASSES, default=["A", "L", "V"])
    highlight_classes = chosen_custom

if "manifold_selected_class" not in st.session_state:
    st.session_state["manifold_selected_class"] = "B"

col_3d, col_inspect = st.columns([1.45, 0.85], gap="large")

with col_3d:
    mani_res = render_3d_manifold_explorer(
        points=points,
        explained_variance=explained_var,
        highlight_classes=highlight_classes,
        key="manifold_3d_view",
    )
    if mani_res and getattr(mani_res, "selected_class", None):
        st.session_state["manifold_selected_class"] = mani_res.selected_class

with col_inspect:
    inspected = st.session_state["manifold_selected_class"]
    with st.container(border=True):
        st.markdown(f"### Inspected sign: **'{inspected}'**")
        info = kb.get(inspected, {})
        sample_path = Path(f"sample_images/{inspected}.jpg")
        if sample_path.exists():
            st.image(Image.open(sample_path), width=180)
        st.write(f"**Posture:** {info.get('description', 'N/A')}")
        st.caption(f"**Key features:** {info.get('key_features', 'N/A')}")
        if info.get("common_confusion"):
            st.warning(info["common_confusion"], icon=":material/warning:")

    if inspected in prototypes:
        render_3d_hand_viewer(
            prototypes[inspected],
            title=f"3D Skeleton: Sign '{inspected}'",
            sign_label=inspected,
            height=240,
            key="manifold_hand_preview",
        )

st.space("small")

# Dual Visual Explainability Gallery (Grad-CAM & t-SNE)
st.subheader(":material/visibility: Grad-CAM saliency grounding & 35-class t-SNE")
exp_tabs = st.tabs([
    "Grad-CAM Correct Predictions",
    "Grad-CAM Error Dispersal",
    "Grad-CAM Overview",
    "35-Class Multimodal t-SNE",
])

with exp_tabs[0]:
    p = Path("step_6_explainability_output/gradcam_correct_grid.png")
    if p.exists():
        st.image(str(p), caption="Saliency concentrates cleanly on finger knuckles and tips with zero background leakage.", width="stretch")

with exp_tabs[1]:
    p = Path("step_6_explainability_output/gradcam_incorrect_grid.png")
    if p.exists():
        st.image(str(p), caption="Self-occlusion disperses CNN attention on confused pairs (e.g., D vs 9, 2 vs 5), resolved by 42-D landmarks.", width="stretch")

with exp_tabs[2]:
    p = Path("step_6_explainability_output/gradcam_comprehensive_overview.png")
    if p.exists():
        st.image(str(p), caption="Side-by-side Grad-CAM attribution overview on MobileNetV2 features[-1].", width="stretch")

with exp_tabs[3]:
    p = Path("step_6_explainability_output/tsne_multimodal_feature_clusters.png")
    if p.exists():
        st.image(str(p), caption="Comparative 35-class t-SNE across CNN 1280-D, Landmark 42-D, and Hybrid Multi-Modal spaces.", width="stretch")
