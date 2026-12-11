"""Page 2: Interactive 3D Multimodal Pipeline & Architecture Explorer."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.components_3d import render_3d_pipeline_stage
from src.data_loader import (
    load_final_output_summary,
    load_mcda_summary,
    load_preprocessing_summary,
    load_splitting_summary,
)

prep_data = load_preprocessing_summary()
split_data = load_splitting_summary()
mcda_data = load_mcda_summary()
final_data = load_final_output_summary()

STAGE_SPECS = {
    "data": {
        "title": "Stage 1 · Raw Dataset Ingestion (ISL_DATA)",
        "badge": "17,292 Images · 35 Classes",
        "summary": (
            "Alphanumeric Indian Sign Language dataset covering 9 digits (`1`–`9`) and 26 letters (`A`–`Z`). "
            "Class counts range from 328 (`W`) / 402 (`O`) up to 691 (`P`), spanning ambient domestic rooms and plain studio backdrops."
        ),
        "metrics": [("Total images", "17,292"), ("Classes", "35 (1-9, A-Z)"), ("Signers", "3 Sessions")],
        "script": "docs/ASSUMPTIONS.md",
    },
    "prep": {
        "title": "Stage 2 · MediaPipe Crop & 42-D Normalization",
        "badge": "98.32% Hand Detection",
        "summary": (
            "Detects 21 hand keypoints (`HandLandmarker`), pads a 15% bounding box symmetrically to preserve aspect ratio at 224×224 RGB, "
            "and normalizes coordinates relative to wrist `K_0` scaled by `||K_9 - K_0||_2`."
        ),
        "metrics": [
            ("Detected hands", f"{prep_data.get('total_hands_detected', 17002):,}"),
            ("Detection rate", f"{prep_data.get('overall_detection_rate_pct', 98.32)}%"),
            ("Fallback logged", "290 / 291 frames"),
        ],
        "script": "preprocessing.py",
    },
    "splits": {
        "title": "Stage 3 · Three Leak-Free Evaluation Protocols",
        "badge": "Standard · Signer · Background",
        "summary": (
            "Evaluates all models under (1) Standard 70/30 Stratified Split (5,188 test), "
            "(2) Signer-Independent Split (zero signer overlap, 5,368 test), and "
            "(3) Background-Independent Split (ambient room train -> studio white test, 5,368 test)."
        ),
        "metrics": [("Standard test", "5,188"), ("Signer-indep test", "5,368"), ("BG-indep test", "5,368")],
        "script": "dataset_splitting.py",
    },
    "cnn": {
        "title": "Stage 4A · Deep CNN Vision Backbones",
        "badge": "1280-D Visual Embeddings",
        "summary": (
            "Compares ImageNet-pretrained **MobileNetV2** (3.50M params, 13.37 MB, edge latency leader) and "
            "**EfficientNet-B0** (5.29M params, 20.17 MB, out-of-distribution generalization champion at 99.42% signer-independent accuracy)."
        ),
        "metrics": [("MobileNetV2 std", "99.94%"), ("EffNet-B0 signer", "99.42%"), ("EffNet-B0 BG", "98.64%")],
        "script": "model_1_mobilenetv2.py · model_2_efficientnet_b0.py",
    },
    "dnn": {
        "title": "Stage 4B · Geometric 42-D Landmark DNN",
        "badge": "16,419 Params · 0.06 MB",
        "summary": (
            "Ultra-compact MLP (`42 -> 128 -> 64 -> 35`) with BatchNorm, ReLU, and Dropout(0.3) trained with geometric jitter, "
            "±10° planar rotation, and scale perturbation. Achieves 97.59% standard accuracy in just 64 KB."
        ),
        "metrics": [("Parameters", "16,419"), ("Footprint", "0.0626 MB"), ("Standard acc", "97.59%")],
        "script": "model_3_landmark_dnn.py",
    },
    "fusion": {
        "title": "Stage 5 · Hybrid Late Fusion (MCDA Rank 1)",
        "badge": "Optimal w* = 0.69 · 99.96% Acc",
        "summary": (
            "Combines MobileNetV2 visual softmax (`p_cnn`) and Landmark DNN skeletal softmax (`p_lnd`) via "
            "`p_fused = 0.69 * p_cnn + 0.31 * p_lnd`, with automatic fallback to `p_cnn` when MediaPipe detects no hand. "
            "Cuts standard test errors to just 2 / 5,188 (MCDA Score: 92.61 / 100)."
        ),
        "metrics": [
            ("Standard acc", "99.96% (2 errors)"),
            ("MCDA score", f"{mcda_data.get('selected_best_model', {}).get('standard_macro_f1', 0.9996):.4f} F1"),
            ("Total size", "13.43 MB"),
        ],
        "script": "model_4_hybrid_late_fusion.py · model_8_final_model_outcome.py",
    },
    "xai": {
        "title": "Stage 6 · Dual Explainability (Grad-CAM & t-SNE)",
        "badge": "Anatomical Grounding",
        "summary": (
            "Hooks MobileNetV2 `features[-1]` to verify that gradients concentrate strictly on finger knuckles and fingertips "
            "with zero background leakage, alongside 35-class t-SNE and 3D PCA manifold separation."
        ),
        "metrics": [("Target layer", "features[-1]"), ("t-SNE perplexity", "30"), ("Classes", "35")],
        "script": "step_6_explainability.py",
    },
    "gemini": {
        "title": "Stage 7 · Grounded Gemini AI Sign Tutor",
        "badge": "Zero-Hallucination Coaching",
        "summary": (
            "Activates dynamically when prediction confidence `< 85%` or top-2 margin `<= 25%` "
            f"(triggered on {final_data.get('guidance_triggered_count', 228)} / {final_data.get('total_test_evaluations', 5188)} "
            f"test samples, {final_data.get('guidance_trigger_rate_pct', 4.39)}%). Grounded strictly in `sign_descriptions.json`."
        ),
        "metrics": [
            ("Trigger rate", f"{final_data.get('guidance_trigger_rate_pct', 4.39)}%"),
            ("Knowledge base", "35 verified signs"),
            ("Fallback", "Offline rule engine"),
        ],
        "script": "step_7_gemini_guidance.py · model_10_final_output.py",
    },
}

if "selected_pipeline_stage" not in st.session_state:
    st.session_state["selected_pipeline_stage"] = "fusion"

result = render_3d_pipeline_stage(
    selected_stage=st.session_state["selected_pipeline_stage"],
    key="pipeline_3d_canvas",
)
if result and getattr(result, "selected_stage", None):
    st.session_state["selected_pipeline_stage"] = result.selected_stage

# Quick stage selector pills synchronized with the 3D scene
stage_keys = list(STAGE_SPECS.keys())
selected_stage = st.segmented_control(
    "Inspect pipeline stage",
    stage_keys,
    default=st.session_state["selected_pipeline_stage"],
    format_func=lambda k: STAGE_SPECS[k]["title"].split("·")[0].strip(),
)
if selected_stage and selected_stage != st.session_state["selected_pipeline_stage"]:
    st.session_state["selected_pipeline_stage"] = selected_stage

active = STAGE_SPECS[st.session_state["selected_pipeline_stage"]]

st.space("small")

with st.container(border=True):
    top_row = st.columns([2.2, 1])
    with top_row[0]:
        st.subheader(active["title"])
        st.write(active["summary"])
        st.caption(f"Implementation source: `{active['script']}`")
    with top_row[1]:
        st.badge(active["badge"], icon=":material/check_circle:", color="blue")
        for m_lbl, m_val in active["metrics"]:
            st.metric(m_lbl, m_val)

st.space("small")

# Deployment Trilemma cards
st.subheader(":material/architecture: The deployment trilemma across architectures")
tri_cols = st.columns(3)
with tri_cols[0]:
    with st.container(border=True):
        st.badge("MCDA Rank 1 · Best Overall", color="blue")
        st.markdown("### Hybrid Late Fusion ($w=0.69$)")
        st.write("Peak standard accuracy (**99.96%**, only 2 errors out of 5,188), 13.43 MB footprint, and unique multimodal explainability + Gemini joint disambiguation.")
with tri_cols[1]:
    with st.container(border=True):
        st.badge("OOD Generalization Champion", color="green")
        st.markdown("### EfficientNet-B0 CNN")
        st.write("Leads unseen signer (**99.42%**, +0.52% gap) and unseen background (**98.64%**, +1.30% gap) generalization via compound scaling and label smoothing.")
with tri_cols[2]:
    with st.container(border=True):
        st.badge("Edge Latency Leader", color="violet")
        st.markdown("### MobileNetV2 & Landmark DNN")
        st.write("MobileNetV2 runs at **0.004 ms/img** (13.37 MB), while Landmark DNN compresses skeletal recognition to **0.0626 MB** (16,419 parameters).")

arch_img = Path("model_8_final_model_outcome_output/final_model_architecture_diagram.png")
if arch_img.exists():
    with st.expander("View publication-ready Step 8 & 9 architecture schematic", expanded=False):
        st.image(str(arch_img), width="stretch")
