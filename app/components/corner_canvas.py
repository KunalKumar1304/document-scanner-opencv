"""Local HTML/CSS/JS interactive draggable 4-corner canvas component (Phase 12.3 WP-2)."""

from __future__ import annotations

import base64
from collections.abc import MutableMapping
import io
import math
from typing import Any

import numpy as np
import streamlit as st

from app.components.visualizers import to_display_image
from app.state import (
    SessionKeys,
    ensure_session_state,
    set_draft_corners,
)
from src.utils.types import PreprocessedFrame

_CANVAS_STATE_GEN_KEY = "_corner_canvas_state_gen"
_CANVAS_LAST_SNAPSHOT_KEY = "_corner_canvas_last_snapshot"
_CANVAS_SEEN_COMMITS_KEY = "_corner_canvas_seen_commits"
_CANVAS_IMAGE_CACHE_KEY = "_corner_canvas_img_cache"
_CANVAS_DOC_SIG_KEY = "_corner_canvas_doc_sig"
_CANVAS_DOC_GEN_KEY = "_corner_canvas_doc_gen"
_MAX_SEEN_COMMITS = 128

ZOOM_MIN: float = 0.5
ZOOM_DEFAULT: float = 1.0
ZOOM_MAX: float = 4.0
ZOOM_STEP: float = 0.25
VIEWPORT_MIN_HEIGHT_PX: float = 240.0
VIEWPORT_MAX_HEIGHT_RATIO: float = 0.68
PAN_EDGE_MARGIN_MAX_PX: float = 28.0
PAN_EDGE_MARGIN_RATIO: float = 0.15

_CANVAS_HTML = """
<div class="ds-canvas-root"></div>
"""

_CANVAS_CSS = """
.ds-canvas-root {
    width: 100%;
    padding: 12px;
    box-sizing: border-box;
    background: var(--st-secondary-background-color, #1e222a);
    border-radius: 8px;
}
.ds-canvas-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
    font-family: system-ui, -apple-system, sans-serif;
}
.ds-toolbar-controls {
    display: flex;
    align-items: center;
    gap: 6px;
}
.ds-zoom-btn {
    appearance: none;
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: rgba(15, 23, 42, 0.55);
    color: var(--st-text-color, #f8fafc);
    border-radius: 6px;
    padding: 4px 10px;
    min-width: 32px;
    height: 30px;
    font-size: 13px;
    font-weight: 600;
    line-height: 1;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    transition: background-color 120ms ease, border-color 120ms ease;
}
.ds-zoom-btn:hover:not(:disabled) {
    background: rgba(56, 189, 248, 0.18);
    border-color: rgba(56, 189, 248, 0.65);
}
.ds-zoom-btn:disabled {
    opacity: 0.42;
    cursor: not-allowed;
}
.ds-zoom-badge {
    min-width: 54px;
    text-align: center;
    font-size: 12px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    padding: 4px 8px;
    border-radius: 6px;
    background: rgba(15, 23, 42, 0.35);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: var(--st-text-color, #f8fafc);
}
.ds-toolbar-meta {
    font-size: 11px;
    opacity: 0.72;
    color: var(--st-text-color, inherit);
}
.ds-canvas-viewport {
    position: relative;
    width: 100%;
    overflow: hidden;
    border-radius: 4px;
    background: rgba(15, 23, 42, 0.55);
    user-select: none;
    touch-action: none;
    outline: none;
    cursor: crosshair;
}
.ds-canvas-viewport:focus-visible {
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.72);
}
.ds-canvas-viewport.ds-pan-ready {
    cursor: grab;
}
.ds-canvas-viewport.ds-panning {
    cursor: grabbing;
}
.ds-canvas-content {
    position: absolute;
    left: 0;
    top: 0;
    transform-origin: 0 0;
    touch-action: none;
    will-change: transform;
}
.ds-canvas-img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: fill;
    border-radius: 4px;
    pointer-events: none;
    user-select: none;
}
.ds-canvas-svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    overflow: visible;
    touch-action: none;
}
.ds-quad-poly {
    fill: rgba(14, 165, 233, 0.14);
    stroke: #00e676;
    stroke-linejoin: round;
    pointer-events: none;
}
.ds-quad-poly.ds-invalid {
    fill: rgba(249, 115, 22, 0.18);
    stroke: #ff6d00;
}
.ds-handle-hit {
    fill: transparent;
    cursor: grab;
}
.ds-handle-hit.ds-dragging {
    cursor: grabbing;
}
.ds-canvas-viewport.ds-pan-ready .ds-handle-hit,
.ds-canvas-viewport.ds-panning .ds-handle-hit {
    cursor: inherit;
}
.ds-handle-ring {
    fill: rgba(15, 23, 42, 0.85);
    stroke: #38bdf8;
    pointer-events: none;
}
.ds-handle-ring.ds-p0 {
    stroke: #22c55e;
}
.ds-handle-ring.ds-invalid {
    stroke: #fb923c;
}
.ds-handle-dot {
    fill: #ffffff;
    pointer-events: none;
}
.ds-handle-label {
    fill: #ffffff;
    font-family: system-ui, -apple-system, sans-serif;
    font-weight: 700;
    paint-order: stroke;
    stroke: rgba(15, 23, 42, 0.92);
    stroke-linecap: round;
    stroke-linejoin: round;
    pointer-events: none;
}
.ds-canvas-hint {
    margin-top: 8px;
    font-size: 12px;
    opacity: 0.8;
    font-family: system-ui, -apple-system, sans-serif;
    color: var(--st-text-color, inherit);
}
"""

_CANVAS_JS = """
export default function(component) {
    const { data, setTriggerValue, parentElement } = component;
    const root = parentElement.querySelector(".ds-canvas-root");
    if (!root || !data) {
        return undefined;
    }

    if (!parentElement.__dsMountState) {
        const rand = Math.random().toString(36).slice(2, 10);
        parentElement.__dsMountState = {
            mountId: `${Date.now().toString(36)}-${rand}`,
            commitSeq: 0,
            view: null,
        };
    }
    const mountState = parentElement.__dsMountState;

    const width = Math.max(2, Number(data.workingWidth) || 2);
    const height = Math.max(2, Number(data.workingHeight) || 2);
    const maxX = width - 1;
    const maxY = height - 1;
    const stateToken = String(data.stateToken || "0:0");
    const docKey = String(data.documentKey || "1");
    const isValid = Boolean(data.isValid);
    const labels = Array.isArray(data.pointLabels) ? data.pointLabels : ["P0", "P1", "P2", "P3"];
    const slotHints = Array.isArray(data.slotHints) ? data.slotHints : [];
    const corners = (Array.isArray(data.corners) ? data.corners : [[0, 0], [maxX, 0], [maxX, maxY], [0, maxY]])
        .slice(0, 4)
        .map((pt) => [
            Math.max(0, Math.min(maxX, Number(pt[0]) || 0)),
            Math.max(0, Math.min(maxY, Number(pt[1]) || 0)),
        ]);

    const minZoom = Number(data.minZoom) || 0.5;
    const defaultZoom = Number(data.defaultZoom) || 1.0;
    const maxZoom = Number(data.maxZoom) || 4.0;
    const zoomStep = Number(data.zoomStep) || 0.25;
    const vpMinHeightPx = Number(data.vpMinHeightPx) || 240.0;
    const vpMaxHeightRatio = Number(data.vpMaxHeightRatio) || 0.68;
    const panMarginMax = Number(data.panEdgeMarginMaxPx) || 28.0;
    const panMarginRatio = Number(data.panEdgeMarginRatio) || 0.15;

    const clampZoom = (z) => {
        const val = Number(z);
        if (!Number.isFinite(val)) {
            return defaultZoom;
        }
        return Math.min(maxZoom, Math.max(minZoom, val));
    };

    const clampPanAxis = (pan, vpLen, contentLen) => {
        if (contentLen <= vpLen) {
            return (vpLen - contentLen) * 0.5;
        }
        const margin = Math.min(panMarginMax, panMarginRatio * vpLen);
        return Math.min(margin, Math.max(vpLen - contentLen - margin, pan));
    };

    const clampPan = (px, py, vpW, vpH, cw, ch) => [
        clampPanAxis(px, vpW, cw),
        clampPanAxis(py, vpH, ch),
    ];

    const measureAvailWidth = () => {
        const cs = window.getComputedStyle(root);
        const padX = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
        const raw = root.clientWidth > 0
            ? root.clientWidth - padX
            : (parentElement.clientWidth > 0 ? parentElement.clientWidth - padX : 640);
        return Math.max(160, raw);
    };

    const computeLayout = (availW, browserH) => {
        const hCap = Math.max(vpMinHeightPx, vpMaxHeightRatio * Math.max(1, browserH));
        const sFit = Math.min(availW / width, hCap / height);
        const fitW = width * sFit;
        const fitH = height * sFit;
        const vpW = availW;
        const vpH = Math.max(vpMinHeightPx, fitH);
        return { fitW, fitH, vpW, vpH };
    };

    root.replaceChildren();

    // Toolbar
    const toolbar = document.createElement("div");
    toolbar.className = "ds-canvas-toolbar";
    const controlsGroup = document.createElement("div");
    controlsGroup.className = "ds-toolbar-controls";

    const zoomOutBtn = document.createElement("button");
    zoomOutBtn.type = "button";
    zoomOutBtn.className = "ds-zoom-btn";
    zoomOutBtn.textContent = "−";
    zoomOutBtn.title = "Zoom out (25%)";
    zoomOutBtn.setAttribute("aria-label", "Zoom out");

    const zoomBadge = document.createElement("span");
    zoomBadge.className = "ds-zoom-badge";

    const zoomInBtn = document.createElement("button");
    zoomInBtn.type = "button";
    zoomInBtn.className = "ds-zoom-btn";
    zoomInBtn.textContent = "+";
    zoomInBtn.title = "Zoom in (25%)";
    zoomInBtn.setAttribute("aria-label", "Zoom in");

    const fitBtn = document.createElement("button");
    fitBtn.type = "button";
    fitBtn.className = "ds-zoom-btn";
    fitBtn.textContent = "Fit to Screen";
    fitBtn.title = "Reset zoom and pan to fit preview";

    controlsGroup.appendChild(zoomOutBtn);
    controlsGroup.appendChild(zoomBadge);
    controlsGroup.appendChild(zoomInBtn);
    controlsGroup.appendChild(fitBtn);

    const toolbarMeta = document.createElement("span");
    toolbarMeta.className = "ds-toolbar-meta";
    toolbarMeta.textContent = "Scroll: Zoom • Drag empty / Space+Drag / Middle-Click: Pan";

    toolbar.appendChild(controlsGroup);
    toolbar.appendChild(toolbarMeta);
    root.appendChild(toolbar);

    // Viewport + transformed content container
    const viewport = document.createElement("div");
    viewport.className = "ds-canvas-viewport";
    viewport.tabIndex = 0;
    viewport.setAttribute("aria-label", "Interactive corner adjustment preview");

    const content = document.createElement("div");
    content.className = "ds-canvas-content";

    const img = document.createElement("img");
    img.className = "ds-canvas-img";
    img.src = String(data.imageDataUrl || "");
    img.alt = "Working frame corner adjustment preview";
    img.draggable = false;

    const svgNs = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNs, "svg");
    svg.setAttribute("class", "ds-canvas-svg");

    const poly = document.createElementNS(svgNs, "polygon");
    poly.setAttribute("class", isValid ? "ds-quad-poly" : "ds-quad-poly ds-invalid");
    poly.style.strokeWidth = "2";
    svg.appendChild(poly);

    const handleNodes = [];
    for (let idx = 0; idx < 4; idx++) {
        const hit = document.createElementNS(svgNs, "circle");
        hit.setAttribute("class", "ds-handle-hit");
        hit.dataset.index = String(idx);

        const ring = document.createElementNS(svgNs, "circle");
        let ringCls = "ds-handle-ring";
        if (!isValid) {
            ringCls += " ds-invalid";
        } else if (idx === 0) {
            ringCls += " ds-p0";
        }
        ring.setAttribute("class", ringCls);
        ring.setAttribute("r", "6.5");
        ring.style.strokeWidth = "2";

        const dot = document.createElementNS(svgNs, "circle");
        dot.setAttribute("class", "ds-handle-dot");
        dot.setAttribute("r", "2.2");

        const label = document.createElementNS(svgNs, "text");
        label.setAttribute("class", "ds-handle-label");
        label.style.fontSize = "12px";
        label.style.strokeWidth = "3px";
        const hint = slotHints[idx] ? ` (${slotHints[idx]})` : "";
        label.textContent = `${labels[idx] || "P" + idx}${hint}`;

        svg.appendChild(ring);
        svg.appendChild(dot);
        svg.appendChild(label);
        svg.appendChild(hit);
        handleNodes.push({ hit, ring, dot, label });
    }

    content.appendChild(img);
    content.appendChild(svg);
    viewport.appendChild(content);
    root.appendChild(viewport);

    const hintEl = document.createElement("div");
    hintEl.className = "ds-canvas-hint";
    hintEl.textContent = "Drag P0–P3 handles to adjust • Scroll to zoom • Drag empty space, Space+Drag, or Middle-Click to pan • Click Apply Corners & Recalculate.";
    root.appendChild(hintEl);

    let layout = computeLayout(measureAvailWidth(), window.innerHeight || 800);
    let viewState = null;
    const prevView = mountState.view;
    if (prevView && prevView.docKey === docKey) {
        const restoredZoom = clampZoom(prevView.zoom);
        let px = Number(prevView.panX) || 0;
        let py = Number(prevView.panY) || 0;
        if (
            prevView.vpWidth > 0 &&
            prevView.vpHeight > 0 &&
            prevView.fitWidth > 0 &&
            prevView.fitHeight > 0 &&
            (Math.abs(prevView.vpWidth - layout.vpW) > 0.5 ||
                Math.abs(prevView.vpHeight - layout.vpH) > 0.5)
        ) {
            const oldCw = Math.max(1e-6, prevView.fitWidth * restoredZoom);
            const oldCh = Math.max(1e-6, prevView.fitHeight * restoredZoom);
            const fx = (0.5 * prevView.vpWidth - px) / oldCw;
            const fy = (0.5 * prevView.vpHeight - py) / oldCh;
            const newCw = layout.fitW * restoredZoom;
            const newCh = layout.fitH * restoredZoom;
            px = 0.5 * layout.vpW - fx * newCw;
            py = 0.5 * layout.vpH - fy * newCh;
        }
        const [clampedPx, clampedPy] = clampPan(
            px,
            py,
            layout.vpW,
            layout.vpH,
            layout.fitW * restoredZoom,
            layout.fitH * restoredZoom
        );
        viewState = {
            docKey,
            zoom: restoredZoom,
            panX: clampedPx,
            panY: clampedPy,
            vpWidth: layout.vpW,
            vpHeight: layout.vpH,
            fitWidth: layout.fitW,
            fitHeight: layout.fitH,
        };
    } else {
        const [initPx, initPy] = clampPan(
            0,
            0,
            layout.vpW,
            layout.vpH,
            layout.fitW * defaultZoom,
            layout.fitH * defaultZoom
        );
        viewState = {
            docKey,
            zoom: defaultZoom,
            panX: initPx,
            panY: initPy,
            vpWidth: layout.vpW,
            vpHeight: layout.vpH,
            fitWidth: layout.fitW,
            fitHeight: layout.fitH,
        };
    }
    mountState.view = viewState;

    let lastPointerType = "mouse";
    const isCoarseDefault = Boolean(window.matchMedia && window.matchMedia("(pointer: coarse)").matches);

    const syncToolbarUi = () => {
        zoomBadge.textContent = `${Math.round(viewState.zoom * 100)}%`;
        zoomOutBtn.disabled = viewState.zoom <= minZoom + 1e-6;
        zoomInBtn.disabled = viewState.zoom >= maxZoom - 1e-6;
    };

    const applyViewLayout = () => {
        const cw = layout.fitW * viewState.zoom;
        const ch = layout.fitH * viewState.zoom;
        viewport.style.height = `${layout.vpH}px`;
        content.style.width = `${cw}px`;
        content.style.height = `${ch}px`;
        content.style.transform = `translate3d(${viewState.panX}px, ${viewState.panY}px, 0)`;
        svg.setAttribute("viewBox", `0 0 ${cw} ${ch}`);
        viewState.vpWidth = layout.vpW;
        viewState.vpHeight = layout.vpH;
        viewState.fitWidth = layout.fitW;
        viewState.fitHeight = layout.fitH;
        syncToolbarUi();
    };

    const renderGeometry = () => {
        const cw = Math.max(1e-6, layout.fitW * viewState.zoom);
        const ch = Math.max(1e-6, layout.fitH * viewState.zoom);
        const hitRadius = (isCoarseDefault || lastPointerType === "touch") ? 24 : 18;
        const projected = corners.map(([wx, wy]) => [
            (wx / maxX) * cw,
            (wy / maxY) * ch,
        ]);
        poly.setAttribute("points", projected.map(([sx, sy]) => `${sx},${sy}`).join(" "));
        for (let idx = 0; idx < 4; idx++) {
            const [sx, sy] = projected[idx];
            const { hit, ring, dot, label } = handleNodes[idx];
            hit.setAttribute("r", `${hitRadius}`);
            for (const el of [hit, ring, dot]) {
                el.setAttribute("cx", `${sx}`);
                el.setAttribute("cy", `${sy}`);
            }
            const dx = sx > cw * 0.68 ? -12 : 12;
            const dy = sy < ch * 0.14 ? 16 : -10;
            label.setAttribute("text-anchor", sx > cw * 0.68 ? "end" : "start");
            label.setAttribute("x", `${sx + dx}`);
            label.setAttribute("y", `${sy + dy}`);
        }
    };

    applyViewLayout();
    renderGeometry();

    const controller = new AbortController();
    const { signal } = controller;

    // Interaction state machine
    let interactionMode = "idle"; // "idle" | "corner_drag" | "pan" | "pinch"
    let activeIdx = -1;
    let activePointerId = null;
    let startCorner = null;
    let moved = false;
    let panStart = null;
    let pinchState = null;
    let spacePressed = false;
    let isHovered = false;
    const activeTouches = new Map();
    const capturedPointers = new Set();

    const safeAcquireCapture = (pid) => {
        if (typeof pid !== "number") {
            return false;
        }
        try {
            viewport.setPointerCapture(pid);
            if (typeof viewport.hasPointerCapture !== "function" || viewport.hasPointerCapture(pid)) {
                capturedPointers.add(pid);
                return true;
            }
        } catch (_err) {
            // Do not record failed capture acquisition
        }
        return false;
    };

    const safeReleaseCapture = (pid) => {
        if (typeof pid !== "number") {
            return;
        }
        capturedPointers.delete(pid);
        try {
            if (typeof viewport.hasPointerCapture === "function" && viewport.hasPointerCapture(pid)) {
                viewport.releasePointerCapture(pid);
            }
        } catch (_err) {
            // Ignore release errors after disconnect
        }
    };

    const toWorkingCoords = (clientX, clientY) => {
        const rect = viewport.getBoundingClientRect();
        const cw = layout.fitW * viewState.zoom;
        const ch = layout.fitH * viewState.zoom;
        if (!rect || cw <= 0 || ch <= 0) {
            return null;
        }
        const vpX = clientX - rect.left;
        const vpY = clientY - rect.top;
        const rx = ((vpX - viewState.panX) / cw) * maxX;
        const ry = ((vpY - viewState.panY) / ch) * maxY;
        const cx = Math.max(0, Math.min(maxX, rx));
        const cy = Math.max(0, Math.min(maxY, ry));
        return [cx, cy];
    };

    const setZoomAroundCursor = (targetZoom, cursorVpX, cursorVpY) => {
        const oldZoom = viewState.zoom;
        const newZoom = clampZoom(targetZoom);
        const ratio = newZoom / oldZoom;
        const rawPx = cursorVpX - ratio * (cursorVpX - viewState.panX);
        const rawPy = cursorVpY - ratio * (cursorVpY - viewState.panY);
        const [clampedPx, clampedPy] = clampPan(
            rawPx,
            rawPy,
            layout.vpW,
            layout.vpH,
            layout.fitW * newZoom,
            layout.fitH * newZoom
        );
        viewState.zoom = newZoom;
        viewState.panX = clampedPx;
        viewState.panY = clampedPy;
        applyViewLayout();
        renderGeometry();
    };

    const cancelActiveInteraction = (reasonPid) => {
        if (interactionMode === "corner_drag" && (reasonPid === null || reasonPid === activePointerId)) {
            const idx = activeIdx;
            const restorePt = startCorner;
            const pid = activePointerId;
            interactionMode = "idle";
            activeIdx = -1;
            activePointerId = null;
            startCorner = null;
            moved = false;
            if (idx >= 0 && idx < 4) {
                handleNodes[idx].hit.classList.remove("ds-dragging");
                if (restorePt) {
                    corners[idx] = [restorePt[0], restorePt[1]];
                }
            }
            if (pid !== null) {
                safeReleaseCapture(pid);
            }
            renderGeometry();
            return;
        }
        if (interactionMode === "pan" && (reasonPid === null || reasonPid === activePointerId)) {
            const pid = activePointerId;
            interactionMode = "idle";
            activePointerId = null;
            panStart = null;
            viewport.classList.remove("ds-panning");
            if (pid !== null) {
                safeReleaseCapture(pid);
            }
            return;
        }
        if (interactionMode === "pinch") {
            const ps = pinchState;
            interactionMode = "idle";
            pinchState = null;
            if (ps) {
                safeReleaseCapture(ps.p1);
                safeReleaseCapture(ps.p2);
            }
        }
    };

    // Toolbar actions
    zoomInBtn.addEventListener(
        "click",
        () => {
            const nextZ = clampZoom(Math.round((viewState.zoom + zoomStep) * 100) / 100);
            setZoomAroundCursor(nextZ, 0.5 * layout.vpW, 0.5 * layout.vpH);
        },
        { signal }
    );

    zoomOutBtn.addEventListener(
        "click",
        () => {
            const nextZ = clampZoom(Math.round((viewState.zoom - zoomStep) * 100) / 100);
            setZoomAroundCursor(nextZ, 0.5 * layout.vpW, 0.5 * layout.vpH);
        },
        { signal }
    );

    fitBtn.addEventListener(
        "click",
        () => {
            const [fitPx, fitPy] = clampPan(
                0,
                0,
                layout.vpW,
                layout.vpH,
                layout.fitW * defaultZoom,
                layout.fitH * defaultZoom
            );
            viewState.zoom = defaultZoom;
            viewState.panX = fitPx;
            viewState.panY = fitPy;
            applyViewLayout();
            renderGeometry();
        },
        { signal }
    );

    // Handle pointerdown (corner drag)
    for (let idx = 0; idx < 4; idx++) {
        handleNodes[idx].hit.addEventListener(
            "pointerdown",
            (evt) => {
                if (spacePressed || evt.button === 1) {
                    return; // Bubble to viewport for explicit pan
                }
                if (evt.pointerType === "mouse" && evt.button !== 0) {
                    return;
                }
                if (interactionMode !== "idle") {
                    return;
                }
                lastPointerType = evt.pointerType || "mouse";
                if (evt.pointerType === "touch") {
                    activeTouches.set(evt.pointerId, { clientX: evt.clientX, clientY: evt.clientY });
                }
                evt.preventDefault();
                evt.stopPropagation();
                interactionMode = "corner_drag";
                activeIdx = idx;
                activePointerId = evt.pointerId;
                startCorner = [corners[idx][0], corners[idx][1]];
                moved = false;
                handleNodes[idx].hit.classList.add("ds-dragging");
                safeAcquireCapture(evt.pointerId);
                renderGeometry();
            },
            { signal }
        );
    }

    // Viewport pointerdown (pan & pinch transition)
    viewport.addEventListener(
        "pointerdown",
        (evt) => {
            lastPointerType = evt.pointerType || "mouse";
            if (evt.pointerType === "touch") {
                activeTouches.set(evt.pointerId, { clientX: evt.clientX, clientY: evt.clientY });
            }

            if (interactionMode === "corner_drag") {
                // Ignore secondary pointer while dragging a corner
                return;
            }

            if (evt.pointerType === "touch" && activeTouches.size === 2 && activeIdx < 0) {
                const entries = Array.from(activeTouches.entries());
                const [p1, t1] = entries[0];
                const [p2, t2] = entries[1];
                evt.preventDefault();
                activePointerId = null;
                panStart = null;
                viewport.classList.remove("ds-panning");
                safeAcquireCapture(p1);
                safeAcquireCapture(p2);
                const rect = viewport.getBoundingClientRect();
                const d0 = Math.hypot(t2.clientX - t1.clientX, t2.clientY - t1.clientY);
                const mx0 = 0.5 * (t1.clientX + t2.clientX) - rect.left;
                const my0 = 0.5 * (t1.clientY + t2.clientY) - rect.top;
                interactionMode = "pinch";
                pinchState = {
                    p1,
                    p2,
                    d0: Math.max(1, d0),
                    z0: viewState.zoom,
                    px0: viewState.panX,
                    py0: viewState.panY,
                    mx0,
                    my0,
                };
                return;
            }

            if (interactionMode !== "idle") {
                return;
            }
            const isMiddleMouse = evt.pointerType === "mouse" && evt.button === 1;
            const isPrimaryPan = evt.pointerType !== "mouse" || evt.button === 0;
            if (!isMiddleMouse && !isPrimaryPan) {
                return;
            }

            evt.preventDefault();
            if (typeof viewport.focus === "function") {
                try {
                    viewport.focus({ preventScroll: true });
                } catch (_err) {
                    // Ignore focus fallback
                }
            }
            interactionMode = "pan";
            activePointerId = evt.pointerId;
            panStart = {
                x: evt.clientX,
                y: evt.clientY,
                px: viewState.panX,
                py: viewState.panY,
            };
            viewport.classList.add("ds-panning");
            safeAcquireCapture(evt.pointerId);
        },
        { signal }
    );

    viewport.addEventListener(
        "pointermove",
        (evt) => {
            if (evt.pointerType === "touch" && activeTouches.has(evt.pointerId)) {
                activeTouches.set(evt.pointerId, { clientX: evt.clientX, clientY: evt.clientY });
            }

            if (interactionMode === "corner_drag") {
                if (evt.pointerId !== activePointerId || activeIdx < 0) {
                    return;
                }
                const nextPt = toWorkingCoords(evt.clientX, evt.clientY);
                if (!nextPt) {
                    return;
                }
                if (
                    startCorner &&
                    (Math.abs(nextPt[0] - startCorner[0]) >= 0.05 ||
                        Math.abs(nextPt[1] - startCorner[1]) >= 0.05)
                ) {
                    moved = true;
                }
                corners[activeIdx] = nextPt;
                renderGeometry();
                return;
            }

            if (interactionMode === "pan") {
                if (evt.pointerId !== activePointerId || !panStart) {
                    return;
                }
                const dx = evt.clientX - panStart.x;
                const dy = evt.clientY - panStart.y;
                const [clampedPx, clampedPy] = clampPan(
                    panStart.px + dx,
                    panStart.py + dy,
                    layout.vpW,
                    layout.vpH,
                    layout.fitW * viewState.zoom,
                    layout.fitH * viewState.zoom
                );
                viewState.panX = clampedPx;
                viewState.panY = clampedPy;
                applyViewLayout();
                return;
            }

            if (interactionMode === "pinch" && pinchState) {
                if (evt.pointerId !== pinchState.p1 && evt.pointerId !== pinchState.p2) {
                    return;
                }
                const t1 = activeTouches.get(pinchState.p1);
                const t2 = activeTouches.get(pinchState.p2);
                if (!t1 || !t2) {
                    return;
                }
                const rect = viewport.getBoundingClientRect();
                const d1 = Math.hypot(t2.clientX - t1.clientX, t2.clientY - t1.clientY);
                const mx1 = 0.5 * (t1.clientX + t2.clientX) - rect.left;
                const my1 = 0.5 * (t1.clientY + t2.clientY) - rect.top;
                const newZoom = clampZoom(pinchState.z0 * (Math.max(1, d1) / pinchState.d0));
                const ratio = newZoom / pinchState.z0;
                const rawPx = mx1 - ratio * (pinchState.mx0 - pinchState.px0);
                const rawPy = my1 - ratio * (pinchState.my0 - pinchState.py0);
                const [clampedPx, clampedPy] = clampPan(
                    rawPx,
                    rawPy,
                    layout.vpW,
                    layout.vpH,
                    layout.fitW * newZoom,
                    layout.fitH * newZoom
                );
                viewState.zoom = newZoom;
                viewState.panX = clampedPx;
                viewState.panY = clampedPy;
                applyViewLayout();
                renderGeometry();
            }
        },
        { signal }
    );

    const handlePointerUp = (evt) => {
        const pid = evt.pointerId;
        activeTouches.delete(pid);

        if (interactionMode === "pinch" && pinchState && (pid === pinchState.p1 || pid === pinchState.p2)) {
            const { p1, p2 } = pinchState;
            interactionMode = "idle";
            pinchState = null;
            safeReleaseCapture(p1);
            safeReleaseCapture(p2);
            return;
        }

        if (interactionMode === "corner_drag") {
            if (pid !== activePointerId) {
                return;
            }
            const releasedIdx = activeIdx;
            const didMove = moved;
            interactionMode = "idle";
            activeIdx = -1;
            activePointerId = null;
            moved = false;
            startCorner = null;
            if (releasedIdx >= 0 && releasedIdx < 4) {
                handleNodes[releasedIdx].hit.classList.remove("ds-dragging");
            }
            safeReleaseCapture(pid);

            if (!didMove) {
                return;
            }
            mountState.commitSeq += 1;
            setTriggerValue("drag_commit", {
                corners: corners.map((pt) => [pt[0], pt[1]]),
                stateToken: stateToken,
                mountId: mountState.mountId,
                commitSeq: mountState.commitSeq,
            });
            return;
        }

        if (interactionMode === "pan") {
            if (pid !== activePointerId) {
                return;
            }
            interactionMode = "idle";
            activePointerId = null;
            panStart = null;
            viewport.classList.remove("ds-panning");
            safeReleaseCapture(pid);
        }
    };

    const handlePointerCancel = (evt) => {
        const pid = evt.pointerId;
        activeTouches.delete(pid);
        safeReleaseCapture(pid);
        cancelActiveInteraction(pid);
    };

    const handleLostPointerCapture = (evt) => {
        const pid = evt.pointerId;
        if (
            !capturedPointers.has(pid) ||
            (typeof viewport.hasPointerCapture === "function" && viewport.hasPointerCapture(pid))
        ) {
            return;
        }
        capturedPointers.delete(pid);
        activeTouches.delete(pid);
        cancelActiveInteraction(pid);
    };

    viewport.addEventListener("pointerup", handlePointerUp, { signal });
    viewport.addEventListener("pointercancel", handlePointerCancel, { signal });
    viewport.addEventListener("lostpointercapture", handleLostPointerCapture, { signal });

    // Continuous cursor-centered mouse-wheel & trackpad pinch zoom (scoped to viewport)
    viewport.addEventListener(
        "wheel",
        (evt) => {
            evt.preventDefault();
            if (interactionMode === "corner_drag" || interactionMode === "pinch") {
                return;
            }
            let normDeltaY = Number(evt.deltaY) || 0;
            if (evt.deltaMode === 1) {
                normDeltaY *= 16;
            } else if (evt.deltaMode === 2) {
                normDeltaY *= 240;
            }
            if (normDeltaY === 0) {
                return;
            }
            const factor = evt.ctrlKey
                ? Math.exp(-Math.max(-60, Math.min(60, normDeltaY)) * 0.008)
                : Math.exp(-Math.max(-120, Math.min(120, normDeltaY)) * 0.0018);
            const rect = viewport.getBoundingClientRect();
            const cursorVpX = evt.clientX - rect.left;
            const cursorVpY = evt.clientY - rect.top;
            setZoomAroundCursor(viewState.zoom * factor, cursorVpX, cursorVpY);
        },
        { passive: false, signal }
    );

    // Spacebar pan cursor & hover/focus guard
    viewport.addEventListener(
        "pointerenter",
        () => {
            isHovered = true;
        },
        { signal }
    );
    viewport.addEventListener(
        "pointerleave",
        () => {
            isHovered = false;
        },
        { signal }
    );

    const setSpacePressed = (pressed) => {
        if (spacePressed === pressed) {
            return;
        }
        spacePressed = pressed;
        viewport.classList.toggle("ds-pan-ready", spacePressed);
    };

    window.addEventListener(
        "keydown",
        (evt) => {
            if (evt.code !== "Space") {
                return;
            }
            const active = document.activeElement;
            const isViewportActive = active === viewport || viewport.contains(active);
            if (!isHovered && !isViewportActive) {
                return;
            }
            evt.preventDefault();
            setSpacePressed(true);
        },
        { signal }
    );

    window.addEventListener(
        "keyup",
        (evt) => {
            if (evt.code === "Space") {
                setSpacePressed(false);
            }
        },
        { signal }
    );

    window.addEventListener(
        "blur",
        () => {
            setSpacePressed(false);
        },
        { signal }
    );

    // Resize handling (cancels active gesture safely, preserves viewport center)
    const handleResize = () => {
        const nextLayout = computeLayout(measureAvailWidth(), window.innerHeight || 800);
        if (
            Math.abs(nextLayout.vpW - layout.vpW) <= 0.5 &&
            Math.abs(nextLayout.vpH - layout.vpH) <= 0.5 &&
            Math.abs(nextLayout.fitW - layout.fitW) <= 0.5 &&
            Math.abs(nextLayout.fitH - layout.fitH) <= 0.5
        ) {
            return;
        }
        if (interactionMode !== "idle") {
            activeTouches.clear();
            cancelActiveInteraction(null);
        }
        const z = viewState.zoom;
        const oldCw = Math.max(1e-6, layout.fitW * z);
        const oldCh = Math.max(1e-6, layout.fitH * z);
        const fx = (0.5 * layout.vpW - viewState.panX) / oldCw;
        const fy = (0.5 * layout.vpH - viewState.panY) / oldCh;

        layout = nextLayout;
        const newCw = layout.fitW * z;
        const newCh = layout.fitH * z;
        const rawPx = 0.5 * layout.vpW - fx * newCw;
        const rawPy = 0.5 * layout.vpH - fy * newCh;
        const [clampedPx, clampedPy] = clampPan(
            rawPx,
            rawPy,
            layout.vpW,
            layout.vpH,
            newCw,
            newCh
        );
        viewState.panX = clampedPx;
        viewState.panY = clampedPy;
        applyViewLayout();
        renderGeometry();
    };

    let resizeObserver = null;
    if (typeof ResizeObserver === "function") {
        resizeObserver = new ResizeObserver(handleResize);
        resizeObserver.observe(root);
    }
    window.addEventListener("resize", handleResize, { signal });

    return () => {
        if (resizeObserver) {
            resizeObserver.disconnect();
            resizeObserver = null;
        }
        for (const pid of Array.from(capturedPointers)) {
            safeReleaseCapture(pid);
        }
        activeTouches.clear();
        cancelActiveInteraction(null);
        setSpacePressed(false);
        controller.abort();
    };
}
"""

_COMPONENT_NAME = "document_scanner_corner_canvas"


def clamp_zoom(zoom: Any) -> float:
    """Clamp zoom multiplier safely to ``[ZOOM_MIN, ZOOM_MAX]``."""
    if isinstance(zoom, bool) or not isinstance(zoom, (int, float)):
        return ZOOM_DEFAULT
    val = float(zoom)
    if not math.isfinite(val):
        return ZOOM_DEFAULT
    return min(ZOOM_MAX, max(ZOOM_MIN, val))


def step_zoom(zoom: Any, delta: float) -> float:
    """Step zoom by a button increment and round to 2 decimals before clamping."""
    base = clamp_zoom(zoom)
    return clamp_zoom(round((base + float(delta)) * 100.0) / 100.0)


def compute_fitted_preview_size(
    working_width: int,
    working_height: int,
    avail_width: float,
    browser_height: float,
) -> tuple[float, float, float, float]:
    """Compute ``(fit_w, fit_h, vp_w, vp_h)`` preserving aspect ratio and 240px floor."""
    w = max(2.0, float(working_width))
    h = max(2.0, float(working_height))
    aw = max(1.0, float(avail_width))
    bh = max(1.0, float(browser_height))
    h_cap = max(VIEWPORT_MIN_HEIGHT_PX, VIEWPORT_MAX_HEIGHT_RATIO * bh)
    s_fit = min(aw / w, h_cap / h)
    fit_w = w * s_fit
    fit_h = h * s_fit
    vp_w = aw
    vp_h = max(VIEWPORT_MIN_HEIGHT_PX, fit_h)
    return fit_w, fit_h, vp_w, vp_h


def _clamp_pan_axis(pan: float, vp_len: float, content_len: float) -> float:
    """Center when content fits inside viewport; otherwise clamp with small edge margin."""
    if content_len <= vp_len:
        return (vp_len - content_len) * 0.5
    margin = min(PAN_EDGE_MARGIN_MAX_PX, PAN_EDGE_MARGIN_RATIO * vp_len)
    return min(margin, max(vp_len - content_len - margin, float(pan)))


def clamp_pan_offset(
    pan_x: float,
    pan_y: float,
    vp_w: float,
    vp_h: float,
    content_w: float,
    content_h: float,
) -> tuple[float, float]:
    """Clamp pan offset along each axis independently so the document stays accessible."""
    return (
        _clamp_pan_axis(pan_x, float(vp_w), float(content_w)),
        _clamp_pan_axis(pan_y, float(vp_h), float(content_h)),
    )


def compute_cursor_centered_zoom(
    old_zoom: float,
    new_zoom: float,
    pan_x: float,
    pan_y: float,
    cursor_vp_x: float,
    cursor_vp_y: float,
    vp_w: float,
    vp_h: float,
    fit_w: float,
    fit_h: float,
) -> tuple[float, float, float]:
    """Compute ``(clamped_zoom, pan_x, pan_y)`` keeping ``(cursor_vp_x, cursor_vp_y)`` anchored."""
    z_old = clamp_zoom(old_zoom)
    z_new = clamp_zoom(new_zoom)
    ratio = z_new / z_old
    raw_px = float(cursor_vp_x) - ratio * (float(cursor_vp_x) - float(pan_x))
    raw_py = float(cursor_vp_y) - ratio * (float(cursor_vp_y) - float(pan_y))
    clamped_px, clamped_py = clamp_pan_offset(
        raw_px,
        raw_py,
        vp_w,
        vp_h,
        float(fit_w) * z_new,
        float(fit_h) * z_new,
    )
    return z_new, clamped_px, clamped_py


def compute_resize_pan(
    zoom: float,
    old_pan_x: float,
    old_pan_y: float,
    old_vp_w: float,
    old_vp_h: float,
    old_fit_w: float,
    old_fit_h: float,
    new_vp_w: float,
    new_vp_h: float,
    new_fit_w: float,
    new_fit_h: float,
) -> tuple[float, float]:
    """Recalculate clamped pan after resize while keeping viewport center stationary."""
    z = clamp_zoom(zoom)
    old_cw = max(1e-9, float(old_fit_w) * z)
    old_ch = max(1e-9, float(old_fit_h) * z)
    fx = (0.5 * float(old_vp_w) - float(old_pan_x)) / old_cw
    fy = (0.5 * float(old_vp_h) - float(old_pan_y)) / old_ch
    new_cw = float(new_fit_w) * z
    new_ch = float(new_fit_h) * z
    raw_px = 0.5 * float(new_vp_w) - fx * new_cw
    raw_py = 0.5 * float(new_vp_h) - fy * new_ch
    return clamp_pan_offset(raw_px, raw_py, float(new_vp_w), float(new_vp_h), new_cw, new_ch)


def working_to_svg_pixel_coords(
    wx: float,
    wy: float,
    working_width: int,
    working_height: int,
    content_w: float,
    content_h: float,
) -> tuple[float, float]:
    """Project working-frame ``(wx, wy)`` independently onto SVG CSS pixels ``[0, content_w] x [0, content_h]``."""
    max_x = max(1.0, float(int(working_width) - 1))
    max_y = max(1.0, float(int(working_height) - 1))
    return (float(wx) / max_x) * float(content_w), (float(wy) / max_y) * float(content_h)


def working_to_viewport_coords(
    wx: float,
    wy: float,
    working_width: int,
    working_height: int,
    fit_w: float,
    fit_h: float,
    zoom: float,
    pan_x: float,
    pan_y: float,
) -> tuple[float, float]:
    """Convert working-frame coordinates into viewport CSS coordinates."""
    z = clamp_zoom(zoom)
    sx, sy = working_to_svg_pixel_coords(
        wx, wy, working_width, working_height, float(fit_w) * z, float(fit_h) * z
    )
    return float(pan_x) + sx, float(pan_y) + sy


def viewport_to_working_coords(
    vp_x: float,
    vp_y: float,
    working_width: int,
    working_height: int,
    fit_w: float,
    fit_h: float,
    zoom: float,
    pan_x: float,
    pan_y: float,
) -> tuple[float, float]:
    """Convert viewport CSS coordinates into clamped (unrounded) working-frame coordinates."""
    z = clamp_zoom(zoom)
    max_x = max(1.0, float(int(working_width) - 1))
    max_y = max(1.0, float(int(working_height) - 1))
    cw = max(1e-9, float(fit_w) * z)
    ch = max(1e-9, float(fit_h) * z)
    rx = ((float(vp_x) - float(pan_x)) / cw) * max_x
    ry = ((float(vp_y) - float(pan_y)) / ch) * max_y
    return min(max_x, max(0.0, rx)), min(max_y, max(0.0, ry))


def _resolve_canvas_document_key(
    frame: PreprocessedFrame,
    *,
    state: MutableMapping[str, Any] | None = None,
) -> str:
    """Return a monotonic document key that changes only when a new document frame loads."""
    st_map = ensure_session_state(state=state)
    meta = frame.metadata
    doc_sig = (
        st_map.get(SessionKeys.UPLOAD_SIGNATURE),
        id(frame),
        id(frame.working_bgr),
        tuple(frame.working_shape),
        tuple(frame.full_res_shape),
        str(getattr(meta, "source_name", "")),
        getattr(meta, "file_size_bytes", None),
    )
    if st_map.get(_CANVAS_DOC_SIG_KEY) != doc_sig:
        st_map[_CANVAS_DOC_SIG_KEY] = doc_sig
        st_map[_CANVAS_DOC_GEN_KEY] = int(st_map.get(_CANVAS_DOC_GEN_KEY, 0)) + 1
    return str(int(st_map.get(_CANVAS_DOC_GEN_KEY, 1)))


def _get_corner_canvas() -> Any:
    """Register (into the active Streamlit runtime if needed) and return the v2 callable."""
    return st.components.v2.component(
        _COMPONENT_NAME,
        html=_CANVAS_HTML,
        css=_CANVAS_CSS,
        js=_CANVAS_JS,
        isolate_styles=True,
    )


def _snapshot_tuple(version: int, corners: np.ndarray) -> tuple[int, tuple[float, ...]]:
    """Build deterministic comparable snapshot tuple for version + working corners."""
    pts = np.asarray(corners, dtype=np.float64).ravel()
    return (int(version), tuple(round(float(v), 3) for v in pts))


def sync_canvas_state_token(
    corners_working: np.ndarray,
    *,
    state: MutableMapping[str, Any] | None = None,
) -> str:
    """Advance ``_corner_canvas_state_gen`` whenever version or corners change and return token."""
    st_map = ensure_session_state(state=state)
    version = int(st_map.get(SessionKeys.DRAFT_CORNERS_VERSION, 0))
    snap = _snapshot_tuple(version, corners_working)
    if st_map.get(_CANVAS_LAST_SNAPSHOT_KEY) != snap:
        st_map[_CANVAS_LAST_SNAPSHOT_KEY] = snap
        st_map[_CANVAS_STATE_GEN_KEY] = int(st_map.get(_CANVAS_STATE_GEN_KEY, 0)) + 1
    state_gen = int(st_map.get(_CANVAS_STATE_GEN_KEY, 0))
    return f"{version}:{state_gen}"


def _encode_working_frame_data_url(
    frame: PreprocessedFrame,
    *,
    state: MutableMapping[str, Any],
) -> str:
    """Encode ``frame.working_bgr`` to cached base64 PNG data URL without cv2."""
    cache = state.get(_CANVAS_IMAGE_CACHE_KEY)
    cache_key = (id(frame.working_bgr), tuple(frame.working_shape))
    if isinstance(cache, tuple) and len(cache) == 2 and cache[0] == cache_key:
        return str(cache[1])

    pil_img = to_display_image(frame.working_bgr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    data_url = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
    state[_CANVAS_IMAGE_CACHE_KEY] = (cache_key, data_url)
    return data_url


def apply_canvas_drag_commit(
    payload: Any,
    *,
    expected_token: str,
    working_shape: tuple[int, int],
    state: MutableMapping[str, Any] | None = None,
) -> tuple[bool, np.ndarray | None]:
    """Validate and apply one browser corner drag-commit trigger safely.

    Rejects malformed payloads, incorrect shapes, non-finite coordinates, stale
    state tokens, and duplicate ``(mountId, commitSeq)`` triggers. Valid commits
    clamp to ``[0, w_work - 1] x [0, h_work - 1]``, round to ``0.1`` px, preserve
    exact ``P0-P3`` order, update ``DRAFT_CORNERS_WORKING`` with ``bump_version=True``,
    and advance ``_corner_canvas_state_gen``.
    """
    st_map = ensure_session_state(state=state)
    if not isinstance(payload, dict):
        return False, None

    if payload.get("stateToken") != expected_token:
        return False, None

    mount_id = payload.get("mountId")
    commit_seq = payload.get("commitSeq")
    if (
        not isinstance(mount_id, str)
        or not mount_id
        or isinstance(commit_seq, bool)
        or not isinstance(commit_seq, int)
        or commit_seq < 1
    ):
        return False, None

    seen: list[tuple[str, int]] = list(st_map.get(_CANVAS_SEEN_COMMITS_KEY, ()))
    commit_key = (mount_id, int(commit_seq))
    if commit_key in seen:
        return False, None

    raw_corners = payload.get("corners")
    if isinstance(raw_corners, (str, bytes)) or raw_corners is None:
        return False, None
    try:
        arr = np.asarray(raw_corners, dtype=np.float64)
    except (TypeError, ValueError):
        return False, None

    if arr.shape != (4, 2) or not np.all(np.isfinite(arr)):
        return False, None

    h_work, w_work = int(working_shape[0]), int(working_shape[1])
    if h_work < 2 or w_work < 2:
        return False, None

    clamped = np.empty((4, 2), dtype=np.float64)
    clamped[:, 0] = np.clip(arr[:, 0], 0.0, float(w_work - 1))
    clamped[:, 1] = np.clip(arr[:, 1], 0.0, float(h_work - 1))
    rounded = np.ascontiguousarray(np.round(clamped, 1), dtype=np.float64)

    seen.append(commit_key)
    if len(seen) > _MAX_SEEN_COMMITS:
        seen = seen[-_MAX_SEEN_COMMITS:]
    st_map[_CANVAS_SEEN_COMMITS_KEY] = seen

    committed = set_draft_corners(rounded, state=st_map, bump_version=True)
    new_version = int(st_map.get(SessionKeys.DRAFT_CORNERS_VERSION, 0))
    st_map[_CANVAS_LAST_SNAPSHOT_KEY] = _snapshot_tuple(new_version, committed)
    st_map[_CANVAS_STATE_GEN_KEY] = int(st_map.get(_CANVAS_STATE_GEN_KEY, 0)) + 1
    return True, committed


def build_corner_canvas_payload(
    frame: PreprocessedFrame,
    corners_working: np.ndarray,
    *,
    is_valid: bool,
    point_labels: tuple[str, str, str, str] = ("P0", "P1", "P2", "P3"),
    slot_hints: tuple[str, str, str, str] | None = None,
    state_token: str,
    state: MutableMapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON payload passed to the corner-canvas component."""
    st_map = ensure_session_state(state=state)
    h_work, w_work = int(frame.working_shape[0]), int(frame.working_shape[1])
    pts = np.asarray(corners_working, dtype=np.float64)
    return {
        "imageDataUrl": _encode_working_frame_data_url(frame, state=st_map),
        "workingWidth": w_work,
        "workingHeight": h_work,
        "corners": [[round(float(pts[i, 0]), 1), round(float(pts[i, 1]), 1)] for i in range(4)],
        "pointLabels": list(point_labels),
        "slotHints": list(slot_hints) if slot_hints is not None else [],
        "isValid": bool(is_valid),
        "stateToken": str(state_token),
        "documentKey": _resolve_canvas_document_key(frame, state=st_map),
        "minZoom": ZOOM_MIN,
        "defaultZoom": ZOOM_DEFAULT,
        "maxZoom": ZOOM_MAX,
        "zoomStep": ZOOM_STEP,
        "vpMinHeightPx": VIEWPORT_MIN_HEIGHT_PX,
        "vpMaxHeightRatio": VIEWPORT_MAX_HEIGHT_RATIO,
        "panEdgeMarginMaxPx": PAN_EDGE_MARGIN_MAX_PX,
        "panEdgeMarginRatio": PAN_EDGE_MARGIN_RATIO,
    }


def render_draggable_corner_canvas(
    frame: PreprocessedFrame,
    corners_working: np.ndarray,
    *,
    is_valid: bool,
    point_labels: tuple[str, str, str, str] = ("P0", "P1", "P2", "P3"),
    slot_hints: tuple[str, str, str, str] | None = None,
    state_token: str,
    key: str = "manual_corner_canvas",
    state: MutableMapping[str, Any] | None = None,
) -> Any:
    """Mount the draggable corner canvas and return its ``ComponentResult``."""
    payload = build_corner_canvas_payload(
        frame,
        corners_working,
        is_valid=is_valid,
        point_labels=point_labels,
        slot_hints=slot_hints,
        state_token=state_token,
        state=state,
    )
    corner_canvas = _get_corner_canvas()
    return corner_canvas(
        key=key,
        data=payload,
        width="stretch",
        height="content",
        on_drag_commit_change=lambda: None,
    )


__all__ = [
    "ZOOM_MIN",
    "ZOOM_DEFAULT",
    "ZOOM_MAX",
    "ZOOM_STEP",
    "VIEWPORT_MIN_HEIGHT_PX",
    "VIEWPORT_MAX_HEIGHT_RATIO",
    "PAN_EDGE_MARGIN_MAX_PX",
    "PAN_EDGE_MARGIN_RATIO",
    "clamp_zoom",
    "step_zoom",
    "compute_fitted_preview_size",
    "clamp_pan_offset",
    "compute_cursor_centered_zoom",
    "compute_resize_pan",
    "working_to_svg_pixel_coords",
    "working_to_viewport_coords",
    "viewport_to_working_coords",
    "sync_canvas_state_token",
    "apply_canvas_drag_commit",
    "build_corner_canvas_payload",
    "render_draggable_corner_canvas",
]
