"""
Interactive 3D Custom Components (Streamlit CCv2) for ISL Recognition Studio.
Uses st.components.v2.component() with persistent DOM engines and bidirectional triggers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st
from streamlit.runtime import Runtime


_COMPONENT_CACHE: dict[tuple[int, str], Callable[..., Any]] = {}


def _get_component(name: str, html: str, css: str, js: str) -> Callable[..., Any]:
    """Ensures the CCv2 component is registered in the active Streamlit Runtime."""
    try:
        registry = Runtime.instance().bidi_component_registry
        reg_id = id(registry)
        is_registered = registry.get(name) is not None
    except Exception:
        reg_id = 0
        is_registered = False

    cache_key = (reg_id, name)
    if not is_registered or cache_key not in _COMPONENT_CACHE:
        _COMPONENT_CACHE[cache_key] = st.components.v2.component(
            name, html=html, css=css, js=js
        )
    return _COMPONENT_CACHE[cache_key]

_COMMON_CSS = """
:host {
  display: block;
  width: 100%;
  font-family: var(--st-font, 'Space Grotesk', system-ui, -apple-system, sans-serif);
  color: #f1f5f9;
}
.stage-shell {
  position: relative;
  width: 100%;
  border-radius: 16px;
  overflow: hidden;
  background: radial-gradient(circle at 20% 15%, #111c38 0%, #070b16 60%, #03060d 100%);
  border: 1px solid rgba(56, 189, 248, 0.24);
  box-shadow: 0 18px 45px rgba(2, 6, 23, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.06);
}
canvas {
  display: block;
  width: 100%;
  height: 100%;
  cursor: grab;
  touch-action: none;
}
canvas:active {
  cursor: grabbing;
}
.hud-top {
  position: absolute;
  top: 12px;
  left: 14px;
  right: 14px;
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  pointer-events: none;
  gap: 10px;
  flex-wrap: wrap;
}
.hud-pill {
  pointer-events: auto;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 12px;
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.78);
  backdrop-filter: blur(10px);
  border: 1px solid rgba(148, 163, 184, 0.22);
  font-size: 12px;
  font-weight: 600;
  color: #e2e8f0;
  letter-spacing: 0.02em;
}
.dot-live {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #34d399;
  box-shadow: 0 0 10px #34d399;
}
.controls-bar {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
  pointer-events: auto;
}
.ctrl-btn {
  appearance: none;
  border: 1px solid rgba(56, 189, 248, 0.3);
  background: rgba(15, 23, 42, 0.82);
  color: #cbd5e1;
  font-family: inherit;
  font-size: 11px;
  font-weight: 600;
  padding: 5px 10px;
  border-radius: 999px;
  cursor: pointer;
  transition: all 0.16s ease;
  backdrop-filter: blur(8px);
}
.ctrl-btn:hover {
  border-color: #38bdf8;
  color: #ffffff;
  background: rgba(56, 189, 248, 0.18);
}
.ctrl-btn.active {
  background: rgba(56, 189, 248, 0.25);
  border-color: #38bdf8;
  color: #7dd3fc;
  box-shadow: 0 0 12px rgba(56, 189, 248, 0.22);
}
.hud-bottom {
  position: absolute;
  bottom: 12px;
  left: 14px;
  right: 14px;
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  pointer-events: none;
  gap: 10px;
  flex-wrap: wrap;
}
.hud-card {
  pointer-events: auto;
  background: rgba(10, 15, 30, 0.82);
  backdrop-filter: blur(12px);
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 12px;
  padding: 8px 12px;
  font-size: 11.5px;
  color: #cbd5e1;
}
.hint-text {
  font-size: 11px;
  color: #94a3b8;
  background: rgba(10, 15, 30, 0.68);
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.14);
}
.tooltip {
  position: absolute;
  pointer-events: none;
  display: none;
  padding: 6px 10px;
  border-radius: 8px;
  background: rgba(2, 6, 23, 0.92);
  border: 1px solid rgba(56, 189, 248, 0.45);
  color: #f8fafc;
  font-size: 11.5px;
  font-weight: 500;
  white-space: nowrap;
  z-index: 20;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
}
"""

# =============================================================================
# 1. INTERACTIVE 3D HAND SKELETON & KINEMATICS VIEWER
# =============================================================================
_HAND_3D_HTML = """
<div id="hand-root" class="stage-shell" style="height: 430px;">
  <canvas id="hand-canvas"></canvas>
  <div class="hud-top">
    <div class="hud-pill">
      <span class="dot-live" id="status-dot"></span>
      <span id="hud-title">3D Hand Kinematics</span>
    </div>
    <div class="controls-bar">
      <button type="button" class="ctrl-btn active" id="btn-orbit">Auto-Orbit</button>
      <button type="button" class="ctrl-btn" id="btn-ids">Joint IDs</button>
      <button type="button" class="ctrl-btn active" id="btn-axes">XYZ Axes</button>
      <button type="button" class="ctrl-btn" id="btn-reset">Reset</button>
    </div>
  </div>
  <div class="hud-bottom">
    <div class="hud-card" id="telemetry-box">Drag to rotate · Scroll to zoom</div>
    <div class="hint-text" id="sign-badge-hud">21-Joint Normalized Space</div>
  </div>
  <div class="tooltip" id="hand-tooltip"></div>
</div>
"""

_HAND_3D_JS = """
const CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17]
];

const JOINT_NAMES = [
  "0: Wrist", "1: Thumb CMC", "2: Thumb MCP", "3: Thumb IP", "4: Thumb Tip",
  "5: Index MCP", "6: Index PIP", "7: Index DIP", "8: Index Tip",
  "9: Middle MCP", "10: Middle PIP", "11: Middle DIP", "12: Middle Tip",
  "13: Ring MCP", "14: Ring PIP", "15: Ring DIP", "16: Ring Tip",
  "17: Pinky MCP", "18: Pinky PIP", "19: Pinky DIP", "20: Pinky Tip"
];

function jointColor(idx) {
  if (idx === 0) return "#f8fafc";
  if (idx <= 4) return "#fbbf24";
  if (idx <= 8) return "#38bdf8";
  if (idx <= 12) return "#34d399";
  if (idx <= 16) return "#a78bfa";
  return "#f472b6";
}

function boneColor(a, b) {
  if (a === 0 && b === 17) return "rgba(148, 163, 184, 0.72)";
  const target = Math.max(a, b);
  if (target <= 4) return "#fbbf24";
  if (target <= 8) return "#38bdf8";
  if (target <= 12) return "#34d399";
  if (target <= 16) return "#a78bfa";
  return "#f472b6";
}

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector("#hand-root");
  const canvas = parentElement.querySelector("#hand-canvas");
  if (!root || !canvas) return;

  if (!root._engine) {
    const ctx = canvas.getContext("2d");
    const tooltip = parentElement.querySelector("#hand-tooltip");
    const btnOrbit = parentElement.querySelector("#btn-orbit");
    const btnIds = parentElement.querySelector("#btn-ids");
    const btnAxes = parentElement.querySelector("#btn-axes");
    const btnReset = parentElement.querySelector("#btn-reset");
    const hudTitle = parentElement.querySelector("#hud-title");
    const statusDot = parentElement.querySelector("#status-dot");
    const telemetryBox = parentElement.querySelector("#telemetry-box");
    const signBadgeHud = parentElement.querySelector("#sign-badge-hud");

    const state = {
      data: data || {},
      yaw: 0.42,
      pitch: 0.22,
      zoom: 1.0,
      autoOrbit: true,
      showIds: false,
      showAxes: true,
      dragging: false,
      lastX: 0,
      lastY: 0,
      mouseX: -999,
      mouseY: -999,
      projectedJoints: [],
      t: 0,
    };

    function resize() {
      const rect = root.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(300, Math.floor(rect.width * dpr));
      canvas.height = Math.max(300, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    const ro = new ResizeObserver(resize);
    ro.observe(root);
    resize();

    btnOrbit.onclick = () => {
      state.autoOrbit = !state.autoOrbit;
      btnOrbit.classList.toggle("active", state.autoOrbit);
    };
    btnIds.onclick = () => {
      state.showIds = !state.showIds;
      btnIds.classList.toggle("active", state.showIds);
    };
    btnAxes.onclick = () => {
      state.showAxes = !state.showAxes;
      btnAxes.classList.toggle("active", state.showAxes);
    };
    btnReset.onclick = () => {
      state.yaw = 0.42;
      state.pitch = 0.22;
      state.zoom = 1.0;
    };

    canvas.addEventListener("pointerdown", (e) => {
      state.dragging = true;
      state.lastX = e.clientX;
      state.lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      state.mouseX = e.clientX - rect.left;
      state.mouseY = e.clientY - rect.top;
      if (state.dragging) {
        const dx = e.clientX - state.lastX;
        const dy = e.clientY - state.lastY;
        state.yaw += dx * 0.011;
        state.pitch = Math.max(-1.25, Math.min(1.25, state.pitch + dy * 0.011));
        state.lastX = e.clientX;
        state.lastY = e.clientY;
      }
    });
    canvas.addEventListener("pointerup", (e) => {
      state.dragging = false;
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    });
    canvas.addEventListener("pointerleave", () => {
      state.dragging = false;
      state.mouseX = -999;
      state.mouseY = -999;
      tooltip.style.display = "none";
    });
    canvas.addEventListener("dblclick", () => {
      state.yaw = 0.42;
      state.pitch = 0.22;
      state.zoom = 1.0;
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 0.92 : 1.08;
      state.zoom = Math.max(0.55, Math.min(2.2, state.zoom * factor));
    }, { passive: false });

    function project(pt, w, h, centerY) {
      const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
      const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
      const x1 = pt[0] * cy - pt[2] * sy;
      const z1 = pt[0] * sy + pt[2] * cy;
      const y2 = pt[1] * cp - z1 * sp;
      const z2 = pt[1] * sp + z1 * cp;
      const camDist = 4.2;
      const denom = Math.max(0.6, camDist - z2);
      const scale = (Math.min(w, h) * 0.42 * state.zoom) / (denom / camDist);
      return {
        sx: w * 0.5 + x1 * scale,
        sy: h * 0.56 - (y2 - centerY) * scale,
        z: z2,
        scale
      };
    }

    function applyHud(d) {
      const heightPx = d?.height || 430;
      root.style.height = heightPx + "px";
      hudTitle.textContent = d?.title || "3D Hand Kinematics";
      if (d?.detected === false) {
        statusDot.style.background = "#fbbf24";
        statusDot.style.boxShadow = "0 0 10px #fbbf24";
      } else {
        statusDot.style.background = "#34d399";
        statusDot.style.boxShadow = "0 0 10px #34d399";
      }
      if (d?.sign_label) {
        const confTxt = d.confidence != null ? ` · ${Number(d.confidence).toFixed(1)}%` : "";
        signBadgeHud.textContent = `Sign '${d.sign_label}'${confTxt}`;
      } else {
        signBadgeHud.textContent = "21-Joint Normalized Space";
      }
      if (d?.finger_metrics && Object.keys(d.finger_metrics).length > 0) {
        const parts = Object.entries(d.finger_metrics).map(([k, v]) => `${k[0]}:${v}`);
        telemetryBox.textContent = `Extension Ratio (Wrist→Tip)  ${parts.join("  |  ")}`;
      } else {
        telemetryBox.textContent = d?.subtitle || "Drag to rotate · Scroll to zoom · Double-click to reset";
      }
    }

    function frame() {
      if (!document.contains(canvas)) {
        ro.disconnect();
        return;
      }
      state.t += 0.03;
      if (state.autoOrbit && !state.dragging) {
        state.yaw += 0.0055;
      }

      const w = root.clientWidth || 600;
      const h = root.clientHeight || 430;
      ctx.clearRect(0, 0, w, h);

      const rawPts = state.data?.landmarks_3d;
      if (!rawPts || rawPts.length !== 21) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = "600 14px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Select or upload a hand image to inspect live 3D kinematics", w / 2, h / 2);
        requestAnimationFrame(frame);
        return;
      }

      // Compute centroid Y so hand is centered nicely
      let sumX = 0, sumY = 0, sumZ = 0;
      for (const p of rawPts) { sumX += p[0]; sumY += p[1]; sumZ += p[2]; }
      const cx0 = sumX / 21, cy0 = sumY / 21, cz0 = sumZ / 21;
      const pts = rawPts.map(p => [p[0] - cx0, p[1] - cy0, p[2] - cz0]);
      const wristOffsetY = -cy0;

      // Normalize spatial radius so hand always fits viewport cleanly
      let maxR = 0.01;
      for (const p of pts) {
        maxR = Math.max(maxR, Math.hypot(p[0], p[1], p[2]));
      }
      const normFactor = 1.15 / maxR;
      const scaledPts = pts.map(p => [p[0] * normFactor, p[1] * normFactor, p[2] * normFactor]);

      // 3D Floor Grid
      const gridY = -1.18;
      ctx.lineWidth = 1;
      for (let g = -4; g <= 4; g++) {
        const pA = project([g * 0.35, gridY, -1.4], w, h, 0);
        const pB = project([g * 0.35, gridY, 1.4], w, h, 0);
        ctx.strokeStyle = g === 0 ? "rgba(56, 189, 248, 0.22)" : "rgba(56, 189, 248, 0.08)";
        ctx.beginPath(); ctx.moveTo(pA.sx, pA.sy); ctx.lineTo(pB.sx, pB.sy); ctx.stroke();

        const pC = project([-1.4, gridY, g * 0.35], w, h, 0);
        const pD = project([1.4, gridY, g * 0.35], w, h, 0);
        ctx.strokeStyle = g === 0 ? "rgba(56, 189, 248, 0.22)" : "rgba(56, 189, 248, 0.08)";
        ctx.beginPath(); ctx.moveTo(pC.sx, pC.sy); ctx.lineTo(pD.sx, pD.sy); ctx.stroke();
      }

      // Wrist-centered XYZ axes gizmo
      const projected = scaledPts.map(p => project(p, w, h, 0));
      state.projectedJoints = projected;

      if (state.showAxes) {
        const origin = projected[0];
        const wristRaw = scaledPts[0];
        const axes = [
          { vec: [wristRaw[0] + 0.55, wristRaw[1], wristRaw[2]], col: "#f87171", lbl: "X" },
          { vec: [wristRaw[0], wristRaw[1] + 0.55, wristRaw[2]], col: "#34d399", lbl: "Y" },
          { vec: [wristRaw[0], wristRaw[1], wristRaw[2] + 0.55], col: "#38bdf8", lbl: "Z" }
        ];
        ctx.lineWidth = 1.6;
        for (const ax of axes) {
          const end = project(ax.vec, w, h, 0);
          ctx.strokeStyle = ax.col;
          ctx.beginPath();
          ctx.moveTo(origin.sx, origin.sy);
          ctx.lineTo(end.sx, end.sy);
          ctx.stroke();
          ctx.fillStyle = ax.col;
          ctx.font = "700 10px monospace";
          ctx.fillText(ax.lbl, end.sx + 4, end.sy + 3);
        }
      }

      // Scale normalization reference line: Wrist (0) -> Middle MCP (9)
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(projected[0].sx, projected[0].sy);
      ctx.lineTo(projected[9].sx, projected[9].sy);
      ctx.stroke();
      ctx.restore();

      // Depth-sorted render list (bones + joints)
      const items = [];
      for (const [a, b] of CONNECTIONS) {
        const za = projected[a].z, zb = projected[b].z;
        items.push({ type: "bone", a, b, z: (za + zb) * 0.5 });
      }
      for (let i = 0; i < 21; i++) {
        items.push({ type: "joint", i, z: projected[i].z });
      }
      items.sort((u, v) => u.z - v.z);

      let hoveredIdx = -1;
      let bestDist = 16;
      for (let i = 0; i < 21; i++) {
        const d = Math.hypot(projected[i].sx - state.mouseX, projected[i].sy - state.mouseY);
        if (d < bestDist) {
          bestDist = d;
          hoveredIdx = i;
        }
      }

      for (const it of items) {
        if (it.type === "bone") {
          const p1 = projected[it.a], p2 = projected[it.b];
          const col = boneColor(it.a, it.b);
          const depthRatio = Math.max(0.45, Math.min(1.15, (it.z + 1.5) / 2.6));
          // Glow under-stroke
          ctx.strokeStyle = col;
          ctx.globalAlpha = 0.22 * depthRatio;
          ctx.lineWidth = 9 * depthRatio;
          ctx.lineCap = "round";
          ctx.beginPath(); ctx.moveTo(p1.sx, p1.sy); ctx.lineTo(p2.sx, p2.sy); ctx.stroke();
          // Core bone cylinder
          ctx.globalAlpha = 0.92;
          ctx.lineWidth = 4.2 * depthRatio;
          ctx.beginPath(); ctx.moveTo(p1.sx, p1.sy); ctx.lineTo(p2.sx, p2.sy); ctx.stroke();
          // Specular highlight
          ctx.strokeStyle = "rgba(255,255,255,0.45)";
          ctx.lineWidth = 1.2 * depthRatio;
          ctx.beginPath(); ctx.moveTo(p1.sx, p1.sy); ctx.lineTo(p2.sx, p2.sy); ctx.stroke();
          ctx.globalAlpha = 1.0;
        } else {
          const idx = it.i;
          const p = projected[idx];
          const isTip = idx === 4 || idx === 8 || idx === 12 || idx === 16 || idx === 20;
          const isHovered = idx === hoveredIdx;
          const baseR = idx === 0 ? 7.5 : (isTip ? 6.5 : 4.8);
          const r = (baseR + (isHovered ? 3 : 0)) * Math.max(0.7, Math.min(1.25, (p.z + 1.6) / 2.5));
          const col = jointColor(idx);

          if (isTip || isHovered) {
            const pulse = 1 + 0.28 * Math.sin(state.t * 2 + idx);
            ctx.beginPath();
            ctx.arc(p.sx, p.sy, r * 1.9 * pulse, 0, Math.PI * 2);
            ctx.fillStyle = col;
            ctx.globalAlpha = isHovered ? 0.35 : 0.16;
            ctx.fill();
            ctx.globalAlpha = 1.0;
          }

          const grad = ctx.createRadialGradient(p.sx - r * 0.35, p.sy - r * 0.35, r * 0.1, p.sx, p.sy, r);
          grad.addColorStop(0, "#ffffff");
          grad.addColorStop(0.45, col);
          grad.addColorStop(1, "#0f172a");
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
          ctx.fillStyle = grad;
          ctx.fill();

          if (state.showIds || isHovered) {
            ctx.fillStyle = "#f8fafc";
            ctx.font = "700 10px monospace";
            ctx.textAlign = "left";
            ctx.fillText(String(idx), p.sx + r + 3, p.sy - r * 0.2);
          }
        }
      }

      if (hoveredIdx >= 0) {
        const pt = rawPts[hoveredIdx];
        const pr = projected[hoveredIdx];
        tooltip.style.display = "block";
        tooltip.style.left = Math.min(w - 190, Math.max(8, pr.sx + 12)) + "px";
        tooltip.style.top = Math.max(8, pr.sy - 32) + "px";
        tooltip.textContent = `${JOINT_NAMES[hoveredIdx]} (${pt[0].toFixed(2)}, ${pt[1].toFixed(2)}, ${pt[2].toFixed(2)})`;
      } else {
        tooltip.style.display = "none";
      }

      requestAnimationFrame(frame);
    }

    root._engine = {
      setData(next) {
        state.data = next || {};
        applyHud(state.data);
      }
    };
    applyHud(state.data);
    requestAnimationFrame(frame);
  } else {
    root._engine.setData(data);
  }
}
"""

def render_3d_hand_viewer(
    landmarks_3d: list[list[float]] | None,
    *,
    title: str = "3D Hand Kinematics",
    sign_label: str | None = None,
    confidence: float | None = None,
    detected: bool = True,
    finger_metrics: dict[str, float] | None = None,
    subtitle: str | None = None,
    height: int = 430,
    key: str = "hand_3d_viewer",
):
    """Renders an interactive 3D articulated hand skeleton with live telemetry."""
    comp = _get_component("isl_3d_hand_viewer", _HAND_3D_HTML, _COMMON_CSS, _HAND_3D_JS)
    return comp(
        key=key,
        data={
            "landmarks_3d": landmarks_3d,
            "title": title,
            "sign_label": sign_label,
            "confidence": confidence,
            "detected": detected,
            "finger_metrics": finger_metrics or {},
            "subtitle": subtitle,
            "height": height,
        },
    )


# =============================================================================
# 2. INTERACTIVE 3D MULTIMODAL PIPELINE TOPOLOGY
# =============================================================================
_PIPELINE_3D_HTML = """
<div id="pipe-root" class="stage-shell" style="height: 460px;">
  <canvas id="pipe-canvas"></canvas>
  <div class="hud-top">
    <div class="hud-pill">
      <span class="dot-live"></span>
      <span>8-Stage 3D Multimodal Architecture</span>
    </div>
    <div class="controls-bar">
      <button type="button" class="ctrl-btn active" id="p-orbit">Auto-Orbit</button>
      <button type="button" class="ctrl-btn" id="p-reset">Reset Camera</button>
    </div>
  </div>
  <div class="hud-bottom">
    <div class="hud-card" id="pipe-selected-hud">Click any 3D module node to inspect mathematical details below</div>
    <div class="hint-text">Drag to orbit · Scroll to zoom · Click nodes</div>
  </div>
  <div class="tooltip" id="pipe-tooltip"></div>
</div>
"""

_PIPELINE_3D_JS = """
const NODES = [
  { id: "data",    label: "1. ISL_DATA",        sub: "17,292 imgs · 35 classes", pos: [-1.55,  0.0,  0.0],  col: "#94a3b8", r: 16 },
  { id: "prep",    label: "2. MediaPipe Prep",  sub: "98.32% det · 42-D norm",  pos: [-0.95,  0.0,  0.0],  col: "#38bdf8", r: 17 },
  { id: "splits",  label: "3. 3 Split Protocols", sub: "Std · Signer · BG",       pos: [-0.35, -0.58, 0.35], col: "#fbbf24", r: 14 },
  { id: "cnn",     label: "4A. CNN Branch",     sub: "MobileNetV2 / EffNet-B0", pos: [-0.15,  0.52, -0.32],col: "#818cf8", r: 18 },
  { id: "dnn",     label: "4B. Landmark DNN",   sub: "42 -> 128 -> 64 -> 35",   pos: [-0.15, -0.05, 0.55], col: "#34d399", r: 16 },
  { id: "fusion",  label: "5. Hybrid Fusion",   sub: "w* = 0.69 · 99.96% Acc",  pos: [ 0.52,  0.22, 0.05], col: "#f472b6", r: 21 },
  { id: "xai",     label: "6. Grad-CAM & tSNE", sub: "Saliency & Manifolds",    pos: [ 1.15,  0.52, -0.28],col: "#a78bfa", r: 16 },
  { id: "gemini",  label: "7. Gemini AI Tutor", sub: "Conf<85% | Margin<=25%",   pos: [ 1.25, -0.25, 0.35], col: "#fb923c", r: 17 }
];

const EDGES = [
  [0, 1], [1, 2], [1, 3], [1, 4],
  [2, 3], [2, 4], [3, 5], [4, 5],
  [3, 6], [5, 6], [5, 7]
];

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement.querySelector("#pipe-root");
  const canvas = parentElement.querySelector("#pipe-canvas");
  if (!root || !canvas) return;

  if (!root._engine) {
    const ctx = canvas.getContext("2d");
    const tooltip = parentElement.querySelector("#pipe-tooltip");
    const btnOrbit = parentElement.querySelector("#p-orbit");
    const btnReset = parentElement.querySelector("#p-reset");
    const selectedHud = parentElement.querySelector("#pipe-selected-hud");

    const state = {
      selectedId: data?.selected_stage || "fusion",
      yaw: 0.32,
      pitch: 0.25,
      zoom: 1.0,
      autoOrbit: true,
      dragging: false,
      moved: false,
      lastX: 0,
      lastY: 0,
      mouseX: -999,
      mouseY: -999,
      projectedNodes: [],
      t: 0,
    };

    function resize() {
      const rect = root.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(300, Math.floor(rect.width * dpr));
      canvas.height = Math.max(300, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    const ro = new ResizeObserver(resize);
    ro.observe(root);
    resize();

    btnOrbit.onclick = () => {
      state.autoOrbit = !state.autoOrbit;
      btnOrbit.classList.toggle("active", state.autoOrbit);
    };
    btnReset.onclick = () => {
      state.yaw = 0.32;
      state.pitch = 0.25;
      state.zoom = 1.0;
    };

    canvas.addEventListener("pointerdown", (e) => {
      state.dragging = true;
      state.moved = false;
      state.lastX = e.clientX;
      state.lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      state.mouseX = e.clientX - rect.left;
      state.mouseY = e.clientY - rect.top;
      if (state.dragging) {
        const dx = e.clientX - state.lastX;
        const dy = e.clientY - state.lastY;
        if (Math.hypot(dx, dy) > 2) state.moved = true;
        state.yaw += dx * 0.009;
        state.pitch = Math.max(-1.1, Math.min(1.1, state.pitch + dy * 0.009));
        state.lastX = e.clientX;
        state.lastY = e.clientY;
      }
    });
    canvas.addEventListener("pointerup", (e) => {
      if (!state.moved) {
        let hit = null;
        let best = 28;
        for (const pn of state.projectedNodes) {
          const d = Math.hypot(pn.sx - state.mouseX, pn.sy - state.mouseY);
          if (d < best) { best = d; hit = pn.node; }
        }
        if (hit) {
          state.selectedId = hit.id;
          selectedHud.textContent = `Active Stage: ${hit.label} (${hit.sub})`;
          setTriggerValue("selected_stage", hit.id);
        }
      }
      state.dragging = false;
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    });
    canvas.addEventListener("pointerleave", () => {
      state.dragging = false;
      state.mouseX = -999;
      state.mouseY = -999;
      tooltip.style.display = "none";
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      state.zoom = Math.max(0.6, Math.min(1.9, state.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    }, { passive: false });

    function project(pt, w, h) {
      const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
      const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
      const x1 = pt[0] * cy - pt[2] * sy;
      const z1 = pt[0] * sy + pt[2] * cy;
      const y2 = pt[1] * cp - z1 * sp;
      const z2 = pt[1] * sp + z1 * cp;
      const camDist = 4.8;
      const denom = Math.max(0.8, camDist - z2);
      const scale = (Math.min(w, h) * 0.44 * state.zoom) / (denom / camDist);
      return { sx: w * 0.5 + x1 * scale, sy: h * 0.50 - y2 * scale, z: z2 };
    }

    function frame() {
      if (!document.contains(canvas)) { ro.disconnect(); return; }
      state.t += 0.016;
      if (state.autoOrbit && !state.dragging) state.yaw += 0.0028;

      const w = root.clientWidth || 720;
      const h = root.clientHeight || 460;
      ctx.clearRect(0, 0, w, h);

      // Subtle 3D floor reference grid
      for (let g = -4; g <= 4; g++) {
        const a = project([g * 0.45, -0.95, -1.3], w, h);
        const b = project([g * 0.45, -0.95, 1.3], w, h);
        ctx.strokeStyle = "rgba(56, 189, 248, 0.08)";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
      }

      const proj = NODES.map(n => ({ node: n, ...project(n.pos, w, h) }));
      state.projectedNodes = proj;

      // Draw edges + animated data packets
      EDGES.forEach(([ia, ib], idx) => {
        const p1 = proj[ia], p2 = proj[ib];
        ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(p1.sx, p1.sy); ctx.lineTo(p2.sx, p2.sy); ctx.stroke();

        const prog = (state.t * 0.55 + idx * 0.19) % 1.0;
        const px = p1.sx + (p2.sx - p1.sx) * prog;
        const py = p1.sy + (p2.sy - p1.sy) * prog;
        ctx.beginPath();
        ctx.arc(px, py, 3.3, 0, Math.PI * 2);
        ctx.fillStyle = proj[ib].node.col;
        ctx.fill();
      });

      // Sort nodes back to front
      const sorted = [...proj].sort((u, v) => u.z - v.z);
      let hoverNode = null;
      let bestHover = 28;
      for (const pn of proj) {
        const d = Math.hypot(pn.sx - state.mouseX, pn.sy - state.mouseY);
        if (d < bestHover) { bestHover = d; hoverNode = pn; }
      }

      for (const pn of sorted) {
        const n = pn.node;
        const isSel = n.id === state.selectedId;
        const isHov = hoverNode && hoverNode.node.id === n.id;
        const depthScale = Math.max(0.75, Math.min(1.25, (pn.z + 2.2) / 3.0));
        const r = n.r * depthScale * (isSel ? 1.16 : 1.0);

        if (isSel || isHov) {
          ctx.beginPath();
          ctx.arc(pn.sx, pn.sy, r * 1.7 + 3 * Math.sin(state.t * 3), 0, Math.PI * 2);
          ctx.fillStyle = n.col;
          ctx.globalAlpha = isSel ? 0.28 : 0.18;
          ctx.fill();
          ctx.globalAlpha = 1.0;
        }

        const grad = ctx.createRadialGradient(pn.sx - r * 0.35, pn.sy - r * 0.35, 2, pn.sx, pn.sy, r);
        grad.addColorStop(0, "#ffffff");
        grad.addColorStop(0.42, n.col);
        grad.addColorStop(1, "#0f172a");
        ctx.beginPath();
        ctx.arc(pn.sx, pn.sy, r, 0, Math.PI * 2);
        ctx.fillStyle = grad;
        ctx.fill();
        if (isSel) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.stroke();
        }

        ctx.fillStyle = isSel ? "#ffffff" : "#e2e8f0";
        ctx.font = "700 11.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(n.label, pn.sx, pn.sy - r - 8);
        ctx.fillStyle = "#94a3b8";
        ctx.font = "500 10px sans-serif";
        ctx.fillText(n.sub, pn.sx, pn.sy + r + 14);
      }

      if (hoverNode) {
        tooltip.style.display = "block";
        tooltip.style.left = Math.min(w - 210, Math.max(8, hoverNode.sx + 14)) + "px";
        tooltip.style.top = Math.max(8, hoverNode.sy - 30) + "px";
        tooltip.textContent = `Click to inspect: ${hoverNode.node.label}`;
        canvas.style.cursor = "pointer";
      } else {
        tooltip.style.display = "none";
        canvas.style.cursor = state.dragging ? "grabbing" : "grab";
      }

      requestAnimationFrame(frame);
    }

    root._engine = {
      setData(next) {
        if (next?.selected_stage) {
          state.selectedId = next.selected_stage;
          const found = NODES.find(x => x.id === state.selectedId);
          if (found) selectedHud.textContent = `Active Stage: ${found.label} (${found.sub})`;
        }
      }
    };
    root._engine.setData(data);
    requestAnimationFrame(frame);
  } else {
    root._engine.setData(data);
  }
}
"""

def render_3d_pipeline_stage(
    selected_stage: str = "fusion",
    *,
    key: str = "pipeline_3d_stage",
    on_selected_stage_change: Callable[[], None] | None = None,
):
    """Renders the interactive 3D 8-stage pipeline and returns trigger result."""
    if on_selected_stage_change is None:
        on_selected_stage_change = lambda: None
    comp = _get_component("isl_3d_pipeline_stage", _PIPELINE_3D_HTML, _COMMON_CSS, _PIPELINE_3D_JS)
    return comp(
        key=key,
        data={"selected_stage": selected_stage},
        on_selected_stage_change=on_selected_stage_change,
    )


# =============================================================================
# 3. INTERACTIVE 3D 35-CLASS FEATURE MANIFOLD EXPLORER
# =============================================================================
_MANIFOLD_3D_HTML = """
<div id="mani-root" class="stage-shell" style="height: 480px;">
  <canvas id="mani-canvas"></canvas>
  <div class="hud-top">
    <div class="hud-pill">
      <span class="dot-live"></span>
      <span id="mani-title">3D Latent Landmark Manifold (35 Classes)</span>
    </div>
    <div class="controls-bar">
      <button type="button" class="ctrl-btn active" id="m-orbit">Auto-Orbit</button>
      <button type="button" class="ctrl-btn active" id="m-labels">Class Centroids</button>
      <button type="button" class="ctrl-btn" id="m-reset">Reset</button>
    </div>
  </div>
  <div class="hud-bottom">
    <div class="hud-card" id="mani-stats">PC1 · PC2 · PC3 projection</div>
    <div class="hint-text">Drag to orbit · Scroll to zoom · Click any point to inspect</div>
  </div>
  <div class="tooltip" id="mani-tooltip"></div>
</div>
"""

_MANIFOLD_3D_JS = """
const PALETTE = [
  "#38bdf8", "#818cf8", "#34d399", "#fbbf24", "#f472b6",
  "#a78bfa", "#fb7185", "#2dd4bf", "#60a5fa", "#facc15"
];

function classColor(lbl) {
  let code = 0;
  for (let i = 0; i < lbl.length; i++) code = (code * 31 + lbl.charCodeAt(i)) % PALETTE.length;
  return PALETTE[code];
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement.querySelector("#mani-root");
  const canvas = parentElement.querySelector("#mani-canvas");
  if (!root || !canvas) return;

  if (!root._engine) {
    const ctx = canvas.getContext("2d");
    const tooltip = parentElement.querySelector("#mani-tooltip");
    const btnOrbit = parentElement.querySelector("#m-orbit");
    const btnLabels = parentElement.querySelector("#m-labels");
    const btnReset = parentElement.querySelector("#m-reset");
    const statsHud = parentElement.querySelector("#mani-stats");

    const state = {
      data: data || {},
      yaw: 0.65,
      pitch: 0.35,
      zoom: 1.0,
      autoOrbit: true,
      showLabels: true,
      dragging: false,
      moved: false,
      lastX: 0,
      lastY: 0,
      mouseX: -999,
      mouseY: -999,
      projectedPts: [],
      t: 0,
    };

    function resize() {
      const rect = root.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(300, Math.floor(rect.width * dpr));
      canvas.height = Math.max(300, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    const ro = new ResizeObserver(resize);
    ro.observe(root);
    resize();

    btnOrbit.onclick = () => {
      state.autoOrbit = !state.autoOrbit;
      btnOrbit.classList.toggle("active", state.autoOrbit);
    };
    btnLabels.onclick = () => {
      state.showLabels = !state.showLabels;
      btnLabels.classList.toggle("active", state.showLabels);
    };
    btnReset.onclick = () => {
      state.yaw = 0.65;
      state.pitch = 0.35;
      state.zoom = 1.0;
    };

    canvas.addEventListener("pointerdown", (e) => {
      state.dragging = true;
      state.moved = false;
      state.lastX = e.clientX;
      state.lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      const rect = canvas.getBoundingClientRect();
      state.mouseX = e.clientX - rect.left;
      state.mouseY = e.clientY - rect.top;
      if (state.dragging) {
        const dx = e.clientX - state.lastX;
        const dy = e.clientY - state.lastY;
        if (Math.hypot(dx, dy) > 2) state.moved = true;
        state.yaw += dx * 0.009;
        state.pitch = Math.max(-1.25, Math.min(1.25, state.pitch + dy * 0.009));
        state.lastX = e.clientX;
        state.lastY = e.clientY;
      }
    });
    canvas.addEventListener("pointerup", (e) => {
      if (!state.moved) {
        let hit = null;
        let best = 14;
        for (const p of state.projectedPts) {
          const d = Math.hypot(p.sx - state.mouseX, p.sy - state.mouseY);
          if (d < best) { best = d; hit = p; }
        }
        if (hit) {
          setTriggerValue("selected_class", hit.pt.label);
        }
      }
      state.dragging = false;
      try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    });
    canvas.addEventListener("pointerleave", () => {
      state.dragging = false;
      state.mouseX = -999;
      state.mouseY = -999;
      tooltip.style.display = "none";
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      state.zoom = Math.max(0.55, Math.min(2.4, state.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
    }, { passive: false });

    function project(pt, w, h) {
      const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
      const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
      const x1 = pt[0] * cy - pt[2] * sy;
      const z1 = pt[0] * sy + pt[2] * cy;
      const y2 = pt[1] * cp - z1 * sp;
      const z2 = pt[1] * sp + z1 * cp;
      const camDist = 4.6;
      const denom = Math.max(0.8, camDist - z2);
      const scale = (Math.min(w, h) * 0.42 * state.zoom) / (denom / camDist);
      return { sx: w * 0.5 + x1 * scale, sy: h * 0.52 - y2 * scale, z: z2 };
    }

    function applyHud(d) {
      const ev = d?.explained_variance || [0, 0, 0];
      const count = d?.points?.length || 0;
      statsHud.textContent = `${count} samples · PCA Var: PC1 ${ev[0]}% | PC2 ${ev[1]}% | PC3 ${ev[2]}%`;
    }

    function frame() {
      if (!document.contains(canvas)) { ro.disconnect(); return; }
      state.t += 0.02;
      if (state.autoOrbit && !state.dragging) state.yaw += 0.0032;

      const w = root.clientWidth || 720;
      const h = root.clientHeight || 480;
      ctx.clearRect(0, 0, w, h);

      // 3D wireframe bounding cube [-1.2, 1.2]
      const b = 1.15;
      const corners = [
        [-b,-b,-b],[b,-b,-b],[b,b,-b],[-b,b,-b],
        [-b,-b,b],[b,-b,b],[b,b,b],[-b,b,b]
      ].map(c => project(c, w, h));
      const boxEdges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
      ctx.strokeStyle = "rgba(56, 189, 248, 0.14)";
      ctx.lineWidth = 1;
      for (const [i, j] of boxEdges) {
        ctx.beginPath(); ctx.moveTo(corners[i].sx, corners[i].sy); ctx.lineTo(corners[j].sx, corners[j].sy); ctx.stroke();
      }

      const pts = state.data?.points || [];
      const highlights = new Set(state.data?.highlight_classes || []);
      const hasHighlight = highlights.size > 0;

      const proj = pts.map(pt => ({ pt, ...project([pt.x, pt.y, pt.z], w, h) }));
      proj.sort((u, v) => u.z - v.z);
      state.projectedPts = proj;

      let hovered = null;
      let bestDist = 13;
      for (const p of proj) {
        const d = Math.hypot(p.sx - state.mouseX, p.sy - state.mouseY);
        if (d < bestDist) { bestDist = d; hovered = p; }
      }

      // Compute centroids per class for clean 3D labels
      const centroids = {};
      for (const p of proj) {
        const lbl = p.pt.label;
        const isHi = !hasHighlight || highlights.has(lbl);
        const col = highlights.has(lbl)
          ? (Array.from(highlights).indexOf(lbl) === 0 ? "#38bdf8" : "#fbbf24")
          : classColor(lbl);

        const depthScale = Math.max(0.6, Math.min(1.3, (p.z + 2.0) / 2.6));
        const r = (isHi ? (hasHighlight ? 5.2 : 3.6) : 2.3) * depthScale;

        ctx.globalAlpha = isHi ? 0.88 : 0.14;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();

        if (isHi) {
          if (!centroids[lbl]) centroids[lbl] = { sx: 0, sy: 0, n: 0, col };
          centroids[lbl].sx += p.sx;
          centroids[lbl].sy += p.sy;
          centroids[lbl].n += 1;
        }
      }
      ctx.globalAlpha = 1.0;

      if (state.showLabels) {
        ctx.font = "700 11px monospace";
        ctx.textAlign = "center";
        for (const [lbl, c] of Object.entries(centroids)) {
          const cx = c.sx / c.n;
          const cy = c.sy / c.n;
          ctx.fillStyle = "rgba(2, 6, 23, 0.78)";
          ctx.fillRect(cx - 10, cy - 8, 20, 15);
          ctx.fillStyle = c.col;
          ctx.fillText(lbl, cx, cy + 3);
        }
      }

      if (hovered) {
        ctx.beginPath();
        ctx.arc(hovered.sx, hovered.sy, 8, 0, Math.PI * 2);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 2;
        ctx.stroke();

        tooltip.style.display = "block";
        tooltip.style.left = Math.min(w - 190, Math.max(8, hovered.sx + 12)) + "px";
        tooltip.style.top = Math.max(8, hovered.sy - 32) + "px";
        tooltip.textContent = `Sign '${hovered.pt.label}' · ${hovered.pt.group}`;
        canvas.style.cursor = "pointer";
      } else {
        tooltip.style.display = "none";
        canvas.style.cursor = state.dragging ? "grabbing" : "grab";
      }

      requestAnimationFrame(frame);
    }

    root._engine = {
      setData(next) {
        state.data = next || {};
        applyHud(state.data);
      }
    };
    applyHud(state.data);
    requestAnimationFrame(frame);
  } else {
    root._engine.setData(data);
  }
}
"""

def render_3d_manifold_explorer(
    points: list[dict[str, Any]],
    explained_variance: list[float],
    *,
    highlight_classes: list[str] | None = None,
    key: str = "manifold_3d_explorer",
    on_selected_class_change: Callable[[], None] | None = None,
):
    """Renders the interactive 3D PCA manifold of real 42-D landmarks across 35 classes."""
    if on_selected_class_change is None:
        on_selected_class_change = lambda: None
    comp = _get_component("isl_3d_manifold_explorer", _MANIFOLD_3D_HTML, _COMMON_CSS, _MANIFOLD_3D_JS)
    return comp(
        key=key,
        data={
            "points": points,
            "explained_variance": explained_variance,
            "highlight_classes": highlight_classes or [],
        },
        on_selected_class_change=on_selected_class_change,
    )
