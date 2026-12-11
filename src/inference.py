"""
Multimodal inference, 3D MediaPipe landmark extraction, live Grad-CAM saliency,
and grounded Gemini AI sign guidance engine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image, ImageDraw
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from src.data_loader import CLASSES, HAND_CONNECTIONS


class MLPHead(nn.Module):
    """1280-D -> 256 -> 35 classification head matching trained CNN checkpoints."""

    def __init__(self, in_features: int = 1280, num_classes: int = 35, dropout: float = 0.4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout * 0.75),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class LandmarkDNN(nn.Module):
    """42-D normalized hand skeleton -> 128 -> 64 -> 35 MLP."""

    def __init__(self, in_features: int = 42, num_classes: int = 35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@st.cache_resource(show_spinner="Initializing MediaPipe & neural backbones...")
def load_all_models() -> dict[str, Any]:
    """Loads MediaPipe HandLandmarker, MobileNetV2, EfficientNet-B0, and Landmark DNN."""
    detector = None
    task_path = Path("hand_landmarker.task")
    if task_path.exists():
        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(task_path))
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=2,
                min_hand_detection_confidence=0.4,
            )
            detector = mp_vision.HandLandmarker.create_from_options(options)
        except Exception:
            detector = None

    # MobileNetV2
    mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    mobilenet_features = mobilenet.features
    mobilenet_pool = nn.AdaptiveAvgPool2d((1, 1))
    mobilenet_features.eval()

    m1_head = MLPHead(in_features=1280, num_classes=len(CLASSES), dropout=0.4)
    m1_path = Path("model_1_mobilenetv2_output/mobilenetv2_best.pth")
    if m1_path.exists():
        m1_head.head.load_state_dict(torch.load(m1_path, map_location="cpu"))
    m1_head.eval()

    # EfficientNet-B0 (OOD Champion)
    effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    effnet.classifier = nn.Identity()
    effnet.eval()

    m2_head = MLPHead(in_features=1280, num_classes=len(CLASSES), dropout=0.4)
    m2_path = Path("model_2_efficientnet_b0_output/efficientnet_b0_best.pth")
    if m2_path.exists():
        m2_head.head.load_state_dict(torch.load(m2_path, map_location="cpu"))
    m2_head.eval()

    # 42-D Landmark DNN
    m3_model = LandmarkDNN(in_features=42, num_classes=len(CLASSES))
    m3_path = Path("model_3_landmark_dnn_output/landmark_dnn_best.pth")
    if m3_path.exists():
        m3_model.load_state_dict(torch.load(m3_path, map_location="cpu"))
    m3_model.eval()

    return {
        "detector": detector,
        "mobilenet_features": mobilenet_features,
        "mobilenet_pool": mobilenet_pool,
        "m1_head": m1_head,
        "effnet_backbone": effnet,
        "m2_head": m2_head,
        "m3_model": m3_model,
    }


def _crop_and_square_pad(image_rgb: np.ndarray, box: tuple[int, int, int, int], target_size: tuple[int, int] = (224, 224)) -> Image.Image:
    """Matches preprocessing.py: crop bounding box, symmetrically black-pad to square, resize."""
    x1, y1, x2, y2 = box
    crop = image_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return Image.fromarray(image_rgb).resize(target_size, Image.Resampling.BILINEAR)

    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    padded = np.zeros((side, side, 3), dtype=np.uint8)
    pad_t = (side - ch) // 2
    pad_l = (side - cw) // 2
    padded[pad_t : pad_t + ch, pad_l : pad_l + cw] = crop
    return Image.fromarray(padded).resize(target_size, Image.Resampling.BILINEAR)


def _compute_live_gradcam(
    mobilenet_features: nn.Module,
    mobilenet_pool: nn.Module,
    m1_head: nn.Module,
    input_tensor: torch.Tensor,
    crop_pil: Image.Image,
    target_idx: int,
) -> Image.Image:
    """Computes live Grad-CAM saliency overlay on MobileNetV2 features[-1] without cv2."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = mobilenet_features[-1]
    fwd_handle = target_layer.register_forward_hook(lambda _m, _i, out: activations.append(out))
    bwd_handle = target_layer.register_full_backward_hook(lambda _m, _gi, gout: gradients.append(gout[0]))

    try:
        x = input_tensor.clone().detach().requires_grad_(True)
        mobilenet_features.zero_grad()
        m1_head.zero_grad()

        feat_map = mobilenet_features(x)
        pooled = mobilenet_pool(feat_map)
        logits = m1_head(pooled)
        score = logits[0, target_idx]
        score.backward()

        act = activations[0][0].detach().numpy()      # (1280, 7, 7)
        grad = gradients[0][0].detach().numpy()       # (1280, 7, 7)
        weights = np.mean(grad, axis=(1, 2))          # (1280,)

        cam = np.zeros(act.shape[1:], dtype=np.float32)
        for idx_c, w_c in enumerate(weights):
            cam += w_c * act[idx_c]
        cam = np.maximum(cam, 0.0)
        if cam.max() > 1e-7:
            cam /= cam.max()

        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
            crop_pil.size, Image.Resampling.BILINEAR
        )
        cam_norm = np.asarray(cam_img, dtype=np.float32) / 255.0

        cmap = matplotlib.colormaps.get_cmap("turbo")
        heatmap_rgb = (cmap(cam_norm)[..., :3] * 255).astype(np.uint8)
        base_rgb = np.asarray(crop_pil.convert("RGB"), dtype=np.float32)
        blended = np.clip(0.55 * base_rgb + 0.45 * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        return Image.fromarray(blended)
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def _draw_2d_skeleton(image_rgb: np.ndarray, hand_landmarks: Any, box: tuple[int, int, int, int]) -> np.ndarray:
    """Draws crisp 21-joint MediaPipe skeleton & bounding box via Pillow."""
    h, w = image_rgb.shape[:2]
    pil_img = Image.fromarray(image_rgb.copy())
    draw = ImageDraw.Draw(pil_img)

    for a, b in HAND_CONNECTIONS:
        p1 = (int(hand_landmarks[a].x * w), int(hand_landmarks[a].y * h))
        p2 = (int(hand_landmarks[b].x * w), int(hand_landmarks[b].y * h))
        draw.line([p1, p2], fill=(56, 189, 248), width=3)

    for idx, lm in enumerate(hand_landmarks):
        cx, cy = int(lm.x * w), int(lm.y * h)
        r = 6 if idx in (0, 4, 8, 12, 16, 20) else 4
        fill = (251, 191, 36) if idx in (4, 8, 12, 16, 20) else (244, 114, 182)
        if idx == 0:
            fill = (255, 255, 255)
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=fill, outline=(15, 23, 42), width=1)

    x1, y1, x2, y2 = box
    draw.rectangle([(x1, y1), (x2, y2)], outline=(52, 211, 153), width=2)
    return np.asarray(pil_img)


def process_and_predict(
    image_rgb: np.ndarray,
    models_bundle: dict[str, Any],
    model_mode: str = "Hybrid Late Fusion (w=0.69)",
    fusion_weight: float = 0.69,
    compute_gradcam: bool = True,
) -> dict[str, Any]:
    """Runs end-to-end multimodal inference, 3D landmark extraction, and Grad-CAM."""
    h, w = image_rgb.shape[:2]
    detector = models_bundle["detector"]

    landmarks_detected = False
    feat_42d: np.ndarray | None = None
    landmarks_3d: list[list[float]] | None = None
    finger_metrics: dict[str, float] = {}
    annotated_img = image_rgb.copy()
    crop_pil = Image.fromarray(image_rgb).resize((224, 224), Image.Resampling.BILINEAR)

    if detector is not None:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        detection_result = detector.detect(mp_img)
        if detection_result and detection_result.hand_landmarks:
            landmarks_detected = True
            hand_lms = detection_result.hand_landmarks[0]

            # 2D normalized features (42-D) matching preprocessing.py
            coords_2d = np.array([[lm.x, lm.y] for lm in hand_lms], dtype=np.float32)
            coords_3d = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)

            wrist_2d = coords_2d[0]
            scale = float(np.linalg.norm(coords_2d[9] - wrist_2d))
            if scale < 1e-6:
                scale = float(np.ptp(coords_2d - wrist_2d, axis=0).max()) or 1.0

            norm_2d = (coords_2d - wrist_2d) / scale
            feat_42d = norm_2d.flatten()

            # 3D normalized pose for our interactive 3D viewer (+Y up)
            norm_3d = (coords_3d - coords_3d[0]) / scale
            landmarks_3d = [
                [round(float(p[0]), 4), round(float(-p[1]), 4), round(float(-p[2]), 4)]
                for p in norm_3d
            ]

            # Fingertip extension distances relative to wrist->MCP unit scale
            tip_names = [("Thumb", 4), ("Index", 8), ("Middle", 12), ("Ring", 16), ("Pinky", 20)]
            for name, tip_idx in tip_names:
                finger_metrics[name] = round(float(np.linalg.norm(norm_2d[tip_idx])), 2)

            # Bounding box with 15% margin + square pad
            xs = [lm.x * w for hand in detection_result.hand_landmarks for lm in hand]
            ys = [lm.y * h for hand in detection_result.hand_landmarks for lm in hand]
            bw, bh = max(xs) - min(xs), max(ys) - min(ys)
            x1 = max(0, int(round(min(xs) - 0.15 * bw)))
            y1 = max(0, int(round(min(ys) - 0.15 * bh)))
            x2 = min(w, int(round(max(xs) + 0.15 * bw)))
            y2 = min(h, int(round(max(ys) + 0.15 * bh)))

            crop_pil = _crop_and_square_pad(image_rgb, (x1, y1, x2, y2), target_size=(224, 224))
            annotated_img = _draw_2d_skeleton(image_rgb, hand_lms, (x1, y1, x2, y2))

    # ImageNet transform on 224x224 square-padded hand crop
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    x_cnn = tf(crop_pil).unsqueeze(0)

    with torch.no_grad():
        # MobileNetV2 probabilities
        feat_mn = models_bundle["mobilenet_pool"](models_bundle["mobilenet_features"](x_cnn))
        p_mobilenet = F.softmax(models_bundle["m1_head"](feat_mn), dim=-1).squeeze(0).numpy()

        # EfficientNet-B0 probabilities
        feat_eff = models_bundle["effnet_backbone"](x_cnn)
        p_effnet = F.softmax(models_bundle["m2_head"](feat_eff), dim=-1).squeeze(0).numpy()

        # Landmark DNN probabilities
        if feat_42d is not None:
            x_lm = torch.tensor(feat_42d, dtype=torch.float32).unsqueeze(0)
            p_lm = F.softmax(models_bundle["m3_model"](x_lm), dim=-1).squeeze(0).numpy()
        else:
            p_lm = None

    # Select output distribution according to chosen architecture
    if model_mode.startswith("EfficientNet-B0"):
        p_out = p_effnet
        used_mode = "EfficientNet-B0 (OOD Champion)"
    elif model_mode.startswith("MobileNetV2"):
        p_out = p_mobilenet
        used_mode = "MobileNetV2 (Edge CNN)"
    elif model_mode.startswith("Landmark DNN"):
        if p_lm is not None:
            p_out = p_lm
            used_mode = "Landmark DNN (42-D Skeleton)"
        else:
            p_out = p_mobilenet
            used_mode = "MobileNetV2 Fallback (No Hand Detected)"
    else:
        if p_lm is not None:
            p_out = fusion_weight * p_mobilenet + (1.0 - fusion_weight) * p_lm
            used_mode = f"Hybrid Late Fusion (w={fusion_weight:.2f})"
        else:
            p_out = p_mobilenet
            used_mode = "Dynamic Fallback -> MobileNetV2"

    top_indices = np.argsort(p_out)[::-1]
    top1_idx = int(top_indices[0])
    top1_class = CLASSES[top1_idx]
    top1_conf = float(p_out[top1_idx]) * 100.0
    top2_class = CLASSES[int(top_indices[1])]
    top2_conf = float(p_out[int(top_indices[1])]) * 100.0
    margin = top1_conf - top2_conf
    top5 = [(CLASSES[int(i)], round(float(p_out[int(i)]) * 100.0, 2)) for i in top_indices[:5]]

    gradcam_pil = None
    if compute_gradcam:
        try:
            gradcam_pil = _compute_live_gradcam(
                models_bundle["mobilenet_features"],
                models_bundle["mobilenet_pool"],
                models_bundle["m1_head"],
                x_cnn,
                crop_pil,
                top1_idx,
            )
        except Exception:
            gradcam_pil = None

    return {
        "annotated_image": annotated_img,
        "cropped_image": crop_pil,
        "gradcam_image": gradcam_pil,
        "landmarks_detected": landmarks_detected,
        "landmarks_3d": landmarks_3d,
        "finger_metrics": finger_metrics,
        "used_mode": used_mode,
        "top1_class": top1_class,
        "top1_conf": top1_conf,
        "top2_class": top2_class,
        "top2_conf": top2_conf,
        "margin": margin,
        "top5": top5,
        "p_mobilenet": p_mobilenet,
        "p_effnet": p_effnet,
        "p_lm": p_lm,
    }


def get_sign_guidance(
    top1: str,
    conf: float,
    top2: str,
    margin: float,
    kb: dict[str, dict[str, Any]],
    gemini_api_key: str | None = None,
) -> dict[str, Any]:
    """Generates grounded pedagogical feedback, using Gemini API when key is supplied."""
    is_ambiguous = (conf < 85.0) or (margin <= 25.0)
    top1_info = kb.get(top1, {})
    top2_info = kb.get(top2, {})

    desc1 = top1_info.get("description", "Form the hand sign with distinct finger extension.")
    feat1 = top1_info.get("key_features", "Maintain stable hand orientation.")
    conf_note1 = top1_info.get("common_confusion", "")
    desc2 = top2_info.get("description", "Alternative sign posture.")

    if gemini_api_key and is_ambiguous:
        prompt = (
            f"You are an expert Indian Sign Language (ISL) tutor. "
            f"The system recognized sign '{top1}' with {conf:.1f}% confidence, while runner-up is '{top2}' (margin: {margin:.1f}%). "
            f"Verified anatomical descriptions:\n"
            f"- Sign '{top1}': {desc1}\n"
            f"- Sign '{top2}': {desc2}\n"
            f"In 2 concise sentences grounded strictly in these descriptions, explain how to adjust the fingers to clearly distinguish '{top1}' from '{top2}'."
        )
        try:
            from google import genai
            client = genai.Client(api_key=gemini_api_key)
            resp = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
            if getattr(resp, "text", None):
                return {
                    "triggered": True,
                    "type": "Gemini AI Tutor Clarification",
                    "text": resp.text.strip(),
                }
        except Exception:
            try:
                import google.generativeai as genai_legacy
                genai_legacy.configure(api_key=gemini_api_key)
                model = genai_legacy.GenerativeModel("gemini-1.5-flash")
                resp = model.generate_content(prompt)
                if getattr(resp, "text", None):
                    return {
                        "triggered": True,
                        "type": "Gemini AI Tutor Clarification",
                        "text": resp.text.strip(),
                    }
            except Exception:
                pass

    if is_ambiguous:
        text = (
            f"Detected Sign '{top1}' ({conf:.1f}%), close to Sign '{top2}' (margin: {margin:.1f}%).\n"
            f"• Target '{top1}': {desc1}\n"
            f"• Contrast '{top2}': {desc2}"
        )
        if conf_note1:
            text += f"\n• Watch Out: {conf_note1}"
        return {
            "triggered": True,
            "type": "Ambiguity Clarification Alert",
            "text": text,
        }

    return {
        "triggered": False,
        "type": "Verified Posture Confirmation",
        "text": (
            f"Sign '{top1}' recognized cleanly at {conf:.1f}% confidence (margin: {margin:.1f}%).\n"
            f"• Posture Check: {desc1}\n"
            f"• Key Joint Cue: {feat1}"
        ),
    }
