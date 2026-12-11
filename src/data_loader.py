"""
Cached data loaders for verified project artifacts, benchmarks, 42-D landmarks,
3D PCA manifolds, and anatomical sign descriptions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import PCA

CLASSES: list[str] = [
    "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "J", "K", "L", "M", "N", "O", "P", "Q", "R",
    "S", "T", "U", "V", "W", "X", "Y", "Z",
]

HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index
    (5, 9), (9, 10), (10, 11), (11, 12),    # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (0, 17),                                # Palm base
]


def _read_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {} if default is None else default


@st.cache_data(show_spinner=False)
def load_knowledge_base() -> dict[str, dict[str, Any]]:
    """Loads verified 35-class anatomical sign descriptions."""
    return _read_json("sign_descriptions.json", {})


@st.cache_data(show_spinner=False)
def load_preprocessing_summary() -> dict[str, Any]:
    """Loads preprocessing metadata (17,292 images, 98.32% detection rate)."""
    return _read_json("preprocessing_output/preprocessing_results.json", {})


@st.cache_data(show_spinner=False)
def load_splitting_summary() -> dict[str, Any]:
    """Loads benchmark split verification summary across 3 protocols."""
    return _read_json("dataset_splitting_output/dataset_splitting_results.json", {})


@st.cache_data(show_spinner=False)
def load_model_comparison() -> dict[str, Any]:
    """Loads ranked summary and McNemar tests across all 6 models."""
    return _read_json("model_5_baseline_evaluation_output/model_comparison_summary.json", {})


@st.cache_data(show_spinner=False)
def load_performance_metrics_df() -> pd.DataFrame:
    """Loads detailed per-protocol metrics table for all 6 candidate models."""
    p = Path("model_6_evaluation_metrics_output/model_performance_metrics.csv")
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_confused_pairs_df() -> pd.DataFrame:
    """Loads top confused sign pairs across models and protocols."""
    p = Path("model_6_evaluation_metrics_output/top_10_confused_pairs_summary.csv")
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_per_class_metrics_df() -> pd.DataFrame:
    """Loads per-class F1/precision/recall for top models."""
    p = Path("model_6_evaluation_metrics_output/per_class_metrics_top_models.csv")
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_mcda_summary() -> dict[str, Any]:
    """Loads Multi-Criteria Decision Analysis (MCDA) model selection summary."""
    return _read_json("model_7_best_model_selection_output/best_model_selection_summary.json", {})


@st.cache_data(show_spinner=False)
def load_explainability_summary() -> dict[str, Any]:
    """Loads Grad-CAM and t-SNE metadata."""
    return _read_json("step_6_explainability_output/explainability_results.json", {})


@st.cache_data(show_spinner=False)
def load_guidance_scenarios() -> list[dict[str, Any]]:
    """Loads benchmarked Gemini tutoring scenarios."""
    return _read_json("step_7_gemini_guidance_output/guidance_results.json", [])


@st.cache_data(show_spinner=False)
def load_final_output_summary() -> dict[str, Any]:
    """Loads Step 10 final output summary."""
    return _read_json("model_10_final_output_output/final_output_summary.json", {})


@st.cache_data(show_spinner=False)
def load_landmark_prototypes_and_manifold(max_points: int = 1050) -> dict[str, Any]:
    """
    Loads preprocessing_output/landmarks_42d.npz and computes:
    1. Median 21-joint 3D pose prototype per class (for 3D Sign Encyclopedia & fallbacks)
    2. Stratified 3D PCA manifold coordinates across all 35 classes
    """
    npz_path = Path("preprocessing_output/landmarks_42d.npz")
    if not npz_path.exists():
        return {"prototypes": {}, "manifold_points": [], "explained_variance": [0.0, 0.0, 0.0]}

    data = np.load(npz_path, allow_pickle=True)
    features = data["features"]         # (17292, 42)
    labels = data["labels"]             # (17292,)
    has_det = data["has_detection"]     # (17292,)

    valid_mask = np.asarray(has_det, dtype=bool)
    valid_feats = features[valid_mask]
    valid_labels = np.asarray(labels[valid_mask], dtype=str)

    # 1. Per-class median 21-joint skeleton (with subtle synthetic depth curvature for 2D->3D clarity)
    prototypes: dict[str, list[list[float]]] = {}
    sample_indices: list[int] = []
    rng = np.random.default_rng(42)
    per_class_quota = max(8, max_points // len(CLASSES))

    for cls in CLASSES:
        cls_idx = np.where(valid_labels == cls)[0]
        if len(cls_idx) == 0:
            continue
        cls_feats = valid_feats[cls_idx]
        med = np.median(cls_feats, axis=0).reshape(21, 2)
        # Flip Y so upright fingers point +Y in 3D space, and add subtle anatomical Z depth per joint chain
        pts_3d = []
        for j in range(21):
            x = float(med[j, 0])
            y = float(-med[j, 1])
            # Give slight layered Z depth by finger chain so overlapping fingers separate cleanly in 3D
            chain_depth = ((j - 1) // 4) * 0.045 if j > 0 else 0.0
            tip_depth = ((j - 1) % 4) * 0.015 if j > 0 else 0.0
            z = float(chain_depth - 0.09 + tip_depth)
            pts_3d.append([round(x, 4), round(y, 4), round(z, 4)])
        prototypes[cls] = pts_3d

        take = min(per_class_quota, len(cls_idx))
        chosen = rng.choice(cls_idx, size=take, replace=False)
        sample_indices.extend(chosen.tolist())

    # 2. 3D PCA Manifold on sampled valid landmarks
    manifold_points: list[dict[str, Any]] = []
    explained_variance = [0.0, 0.0, 0.0]
    if sample_indices:
        sub_feats = valid_feats[sample_indices]
        sub_labels = valid_labels[sample_indices]
        pca = PCA(n_components=3, random_state=42)
        coords_3d = pca.fit_transform(sub_feats)
        # Normalize to [-1, 1] bounding sphere for clean 3D rendering
        max_abs = float(np.percentile(np.abs(coords_3d), 98)) or 1.0
        coords_3d = np.clip(coords_3d / max_abs, -1.35, 1.35)
        explained_variance = [round(float(v) * 100.0, 2) for v in pca.explained_variance_ratio_]

        for (x, y, z), lbl in zip(coords_3d, sub_labels):
            manifold_points.append({
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "z": round(float(z), 4),
                "label": str(lbl),
                "group": "Digit (1-9)" if str(lbl).isdigit() else "Letter (A-Z)",
            })

    return {
        "prototypes": prototypes,
        "manifold_points": manifold_points,
        "explained_variance": explained_variance,
    }
