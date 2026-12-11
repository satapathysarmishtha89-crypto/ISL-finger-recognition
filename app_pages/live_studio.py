"""Page 1: 3D Studio & Live Multimodal ISL Recognition."""

from __future__ import annotations

import os
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.components_3d import render_3d_hand_viewer
from src.data_loader import CLASSES, load_knowledge_base, load_landmark_prototypes_and_manifold
from src.inference import get_sign_guidance, load_all_models, process_and_predict

models_bundle = load_all_models()
kb = load_knowledge_base()
proto_data = load_landmark_prototypes_and_manifold()
prototypes = proto_data.get("prototypes", {})

# Top KPI summary strip
kpi_cols = st.columns(4)
kpi_cols[0].metric("Standard split accuracy", "99.96%", "Hybrid Fusion (2/5,188 errors)", border=True)
kpi_cols[1].metric("Signer-independent", "99.42%", "EfficientNet-B0 (+0.52% gap)", border=True)
kpi_cols[2].metric("Background-independent", "98.64%", "EfficientNet-B0 (+1.30% gap)", border=True)
kpi_cols[3].metric("MediaPipe detection", "98.32%", "17,002 / 17,292 images", border=True)

st.space("small")

left_col, right_col = st.columns([0.95, 1.15], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader(":material/photo_camera: Input hand frame")

        input_source = st.segmented_control(
            "Input source",
            ["Sample", "Upload", "Webcam"],
            default="Sample",
            label_visibility="collapsed",
        )

        img_to_process: Image.Image | None = None
        ground_truth_label: str | None = None

        if input_source == "Sample":
            sample_dir = Path("sample_images")
            available = sorted([f.stem for f in sample_dir.glob("*.jpg")]) if sample_dir.exists() else CLASSES
            default_idx = available.index("A") if "A" in available else 0
            selected_sign = st.selectbox("Select benchmark sample (35 ISL classes)", available, index=default_idx)
            sample_file = sample_dir / f"{selected_sign}.jpg"
            if sample_file.exists():
                img_to_process = Image.open(sample_file)
                ground_truth_label = selected_sign
        elif input_source == "Upload":
            uploaded = st.file_uploader("Upload hand image (JPG, PNG)", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                img_to_process = Image.open(uploaded)
        else:
            cam_pic = st.camera_input("Capture hand sign snapshot")
            if cam_pic is not None:
                img_to_process = Image.open(cam_pic)

        model_mode = st.selectbox(
            "Inference architecture",
            [
                "Hybrid Late Fusion (w=0.69)",
                "EfficientNet-B0 (OOD Champion)",
                "MobileNetV2 (Edge CNN)",
                "Landmark DNN (42-D Skeleton)",
            ],
            index=0,
        )

        fusion_w = st.session_state.get("fusion_w", 0.69)
        if model_mode.startswith("Hybrid"):
            fusion_w = st.slider(
                "Fusion weight w (CNN vs Landmark)",
                min_value=0.0,
                max_value=1.0,
                value=float(fusion_w),
                step=0.01,
                help="Optimal validation Macro-F1 weight is w* = 0.69 (69% MobileNetV2, 31% Landmark DNN).",
            )
            st.session_state["fusion_w"] = fusion_w

        show_gradcam = st.toggle("Compute live Grad-CAM attention overlay", value=True)

        if img_to_process is not None:
            img_np = np.array(img_to_process.convert("RGB"))
            with st.spinner("Running MediaPipe 21-joint extraction & neural inference..."):
                t0 = time.time()
                res = process_and_predict(
                    img_np,
                    models_bundle,
                    model_mode=model_mode,
                    fusion_weight=fusion_w,
                    compute_gradcam=show_gradcam,
                )
                elapsed_ms = (time.time() - t0) * 1000.0
        else:
            res = None
            elapsed_ms = 0.0

        if res is not None:
            view_tabs = st.tabs(["Skeleton Overlay", "224×224 Crop", "Live Grad-CAM"])
            with view_tabs[0]:
                st.image(res["annotated_image"], caption="21-keypoint MediaPipe detection & bounding box", width="stretch")
            with view_tabs[1]:
                st.image(res["cropped_image"], caption="Square-padded 224×224 RGB input tensor", width="stretch")
            with view_tabs[2]:
                if res["gradcam_image"] is not None:
                    st.image(res["gradcam_image"], caption="MobileNetV2 features[-1] Grad-CAM heatmap", width="stretch")
                else:
                    st.caption("Enable the Grad-CAM toggle above to compute live spatial attention.")

with right_col:
    if res is not None:
        # 3D Hand Skeleton Viewport
        landmarks_for_3d = res["landmarks_3d"]
        is_live_det = res["landmarks_detected"]
        if landmarks_for_3d is None:
            landmarks_for_3d = prototypes.get(res["top1_class"])

        render_3d_hand_viewer(
            landmarks_for_3d,
            title="Live 3D Hand Kinematics" if is_live_det else "3D Prototype Fallback (No Hand Detected)",
            sign_label=res["top1_class"],
            confidence=res["top1_conf"],
            detected=is_live_det,
            finger_metrics=res["finger_metrics"],
            height=410,
            key="live_hand_3d",
        )

        st.space("small")

        with st.container(border=True):
            badge_row = st.columns([1.2, 1, 1, 1])
            with badge_row[0]:
                gt_note = f" (GT: '{ground_truth_label}')" if ground_truth_label else ""
                st.metric("Predicted sign", f"Sign '{res['top1_class']}'", f"{res['used_mode']}{gt_note}")
            with badge_row[1]:
                st.metric("Confidence", f"{res['top1_conf']:.2f}%")
            with badge_row[2]:
                st.metric("Runner-up", f"'{res['top2_class']}' ({res['top2_conf']:.1f}%)")
            with badge_row[3]:
                st.metric("Ambiguity margin", f"{res['margin']:.1f}%", f"{elapsed_ms:.0f} ms")

            # Grounded AI Sign Guidance
            api_key = st.session_state.get("gemini_api_key") or os.getenv("GEMINI_API_KEY", "")
            guidance = get_sign_guidance(
                res["top1_class"],
                res["top1_conf"],
                res["top2_class"],
                res["margin"],
                kb,
                gemini_api_key=api_key,
            )
            if guidance["triggered"]:
                st.warning(f"**{guidance['type']}**\n\n{guidance['text']}", icon=":material/psychology:")
            else:
                st.info(f"**{guidance['type']}**\n\n{guidance['text']}", icon=":material/verified:")

            # Top-5 Softmax Probabilities Chart
            top5_df = pd.DataFrame(res["top5"], columns=["Sign", "Probability (%)"])
            chart = (
                alt.Chart(top5_df)
                .mark_bar(cornerRadiusEnd=6)
                .encode(
                    x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Sign:N", sort="-x", title=None),
                    color=alt.condition(
                        alt.datum.Sign == res["top1_class"],
                        alt.value("#38BDF8"),
                        alt.value("#475569"),
                    ),
                    tooltip=["Sign", "Probability (%)"],
                )
                .properties(height=165, title="Top-5 Softmax probability distribution")
            )
            st.altair_chart(chart, width="stretch")
    else:
        render_3d_hand_viewer(
            prototypes.get("A"),
            title="3D Sign Preview (Sign 'A')",
            sign_label="A",
            detected=True,
            subtitle="Select a sample, upload an image, or capture a webcam snapshot on the left",
            height=410,
            key="idle_hand_3d",
        )
        st.caption("Select a benchmark sample, upload a hand photo, or open your webcam on the left to run live multimodal inference.")
