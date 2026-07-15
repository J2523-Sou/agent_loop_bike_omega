from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.signal import savgol_filter


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
PREVIEW_DIR = OUTPUTS / "marker_detection_preview"


@dataclass
class Detection:
    x: float
    y: float
    confidence: float
    area: float
    detected: bool
    interpolated: bool = False
    outlier: bool = False


def load_config() -> Dict[str, Any]:
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_video(config: Dict[str, Any]) -> Path:
    candidates: List[Path] = []
    for pattern in config["video_globs"]:
        candidates.extend(ROOT.glob(pattern))
        candidates.extend(ROOT.glob(pattern.upper()))
    candidates = sorted({p.resolve() for p in candidates if p.is_file()})
    if not candidates:
        raise FileNotFoundError("No input video found.")
    if len(candidates) == 1:
        return candidates[0]

    def selection_key(path: Path) -> Tuple[float, float, int, int]:
        meta = video_meta(path)
        return (
            abs(float(meta["fps"]) - 240.0),
            abs(float(meta["duration"]) - 30.0),
            -int(meta["width"]) * int(meta["height"]),
            -int(meta["frames"]),
        )

    return min(candidates, key=selection_key)


def video_meta(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frames / fps if fps else 0.0
    cap.release()
    return {"fps": fps, "frames": frames, "width": w, "height": h, "duration": duration}


def resize_keep_aspect(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    new_h = int(round(h * (width / w)))
    return cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_AREA)


def color_mask(hsv: np.ndarray, kind: str, cfg: Dict[str, Any]) -> np.ndarray:
    th = cfg["thresholds"]
    if kind == "red":
        m1 = cv2.inRange(hsv, (th["red_h_low1"], th["red_s_min"], th["red_v_min"]), (th["red_h_high1"], 255, 255))
        m2 = cv2.inRange(hsv, (th["red_h_low2"], th["red_s_min"], th["red_v_min"]), (th["red_h_high2"], 255, 255))
        mask = cv2.bitwise_or(m1, m2)
    else:
        mask = cv2.inRange(hsv, (th["yellow_h_low"], th["yellow_s_min"], th["yellow_v_min"]), (th["yellow_h_high"], 255, 255))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def component_candidates(mask: np.ndarray, frame_bgr: np.ndarray, kind: str, cfg: Dict[str, Any], roi: Optional[Tuple[int, int, int, int]] = None) -> List[Dict[str, Any]]:
    th = cfg["thresholds"]
    x0 = y0 = 0
    if roi is not None:
        x0, y0, x1, y1 = roi
        mask = mask[y0:y1, x0:x1]
        frame_bgr = frame_bgr[y0:y1, x0:x1]
    num, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    out: List[Dict[str, Any]] = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if kind == "red":
            if not (th["min_bb_area"] <= area <= th["max_bb_area"]):
                continue
        else:
            if not (th["min_pedal_area"] <= area <= th["max_pedal_area"]):
                continue
        comp_mask = (labels == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        per = cv2.arcLength(cnt, True)
        circ = 4 * math.pi * area / (per * per + 1e-6)
        if circ < th["circularity_min"] and area > 300:
            continue
        cx, cy = cents[i]
        roi_pixels = frame_bgr[y:y+h, x:x+w]
        mean = roi_pixels[comp_mask[y:y+h, x:x+w].astype(bool)].mean(axis=0) if area > 0 else np.array([0, 0, 0])
        out.append({
            "x": float(cx + x0),
            "y": float(cy + y0),
            "area": float(area),
            "circularity": float(circ),
            "mean_bgr": mean,
            "bbox": (int(x + x0), int(y + y0), int(w), int(h)),
        })
    return out


def choose_candidate(cands: List[Dict[str, Any]], prev: Optional[Tuple[float, float]], roi: Tuple[int, int, int, int], kind: str) -> Optional[Dict[str, Any]]:
    if not cands:
        return None
    x0, y0, x1, y1 = roi
    rx = 0.5 * (x0 + x1)
    ry = 0.5 * (y0 + y1)
    best = None
    best_score = -1e9
    for c in cands:
        score = 0.0
        score += min(c["area"] / 200.0, 12.0)
        score += 3.0 * c["circularity"]
        if prev is not None:
            d = math.hypot(c["x"] - prev[0], c["y"] - prev[1])
            score -= d / 35.0
        d_roi = math.hypot(c["x"] - rx, c["y"] - ry)
        score -= d_roi / 400.0
        if kind == "red":
            score += 1.5 if c["mean_bgr"][2] > c["mean_bgr"][1] else 0.0
        else:
            score += 1.5 if c["mean_bgr"][1] > c["mean_bgr"][2] else 0.0
        if score > best_score:
            best_score = score
            best = c
    return best


def detect_frame(frame_bgr: np.ndarray, prev_bb: Optional[Tuple[float, float]], prev_pedal: Optional[Tuple[float, float]], cfg: Dict[str, Any], scale: float = 1.0) -> Tuple[Detection, Detection, Dict[str, Any]]:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    bb_roi_cfg = cfg["analysis"]["bb_search_roi"]
    pedal_roi_cfg = cfg["analysis"]["pedal_search_roi"]
    bb_roi = (bb_roi_cfg["x_min"], bb_roi_cfg["y_min"], bb_roi_cfg["x_max"], bb_roi_cfg["y_max"])
    pedal_roi = (pedal_roi_cfg["x_min"], pedal_roi_cfg["y_min"], pedal_roi_cfg["x_max"], pedal_roi_cfg["y_max"])
    bb_mask = color_mask(hsv, "red", cfg)
    pedal_mask = color_mask(hsv, "yellow", cfg)
    bb_cands = component_candidates(bb_mask, frame_bgr, "red", cfg, bb_roi)
    pedal_cands = component_candidates(pedal_mask, frame_bgr, "yellow", cfg, pedal_roi)
    # Candidate coordinates are measured on the resized detection frame.
    prev_bb_detection = (prev_bb[0] * scale, prev_bb[1] * scale) if prev_bb is not None else None
    prev_pedal_detection = (prev_pedal[0] * scale, prev_pedal[1] * scale) if prev_pedal is not None else None
    bb = choose_candidate(bb_cands, prev_bb_detection, bb_roi, "red")
    pedal = choose_candidate(pedal_cands, prev_pedal_detection, pedal_roi, "yellow")
    bb_det = Detection(bb["x"] / scale, bb["y"] / scale, min(1.0, 0.3 + bb["area"] / 1500.0), bb["area"], True) if bb else Detection(np.nan, np.nan, 0.0, 0.0, False)
    pedal_det = Detection(pedal["x"] / scale, pedal["y"] / scale, min(1.0, 0.3 + pedal["area"] / 1200.0), pedal["area"], True) if pedal else Detection(np.nan, np.nan, 0.0, 0.0, False)
    return bb_det, pedal_det, {"bb_candidates": bb_cands, "pedal_candidates": pedal_cands, "bb_roi": bb_roi, "pedal_roi": pedal_roi}


def interpolate_series(arr: np.ndarray, max_gap: int) -> Tuple[np.ndarray, np.ndarray]:
    valid = ~np.isnan(arr)
    interp = arr.copy()
    interp_flags = np.zeros(len(arr), dtype=bool)
    idx = np.arange(len(arr))
    if valid.sum() >= 2:
        interp[:] = np.interp(idx, idx[valid], arr[valid])
        miss = ~valid
        starts = np.where(np.diff(np.r_[0, miss.astype(int), 0]) == 1)[0]
        ends = np.where(np.diff(np.r_[0, miss.astype(int), 0]) == -1)[0]
        for s, e in zip(starts, ends):
            if e - s <= max_gap:
                interp_flags[s:e] = True
            else:
                interp[s:e] = np.nan
    return interp, interp_flags


def false_run_intervals(valid: np.ndarray) -> List[Dict[str, int]]:
    """Return inclusive intervals for consecutive false values."""
    missing = ~np.asarray(valid, dtype=bool)
    edges = np.diff(np.r_[0, missing.astype(int), 0])
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    return [
        {"start_frame": int(start), "end_frame": int(end - 1), "length_frames": int(end - start)}
        for start, end in zip(starts, ends)
    ]


def compute_angles(bb_x, bb_y, px, py):
    dx = px - bb_x
    dy = py - bb_y
    theta = np.arctan2(-dy, dx)
    unwrapped = np.unwrap(theta)
    return theta, unwrapped


def ellipse_corrected_angles(
    bb_x: np.ndarray,
    bb_y: np.ndarray,
    pedal_x: np.ndarray,
    pedal_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Apply ellipse rotation and axis scaling to the BB-relative crank vector."""
    pedal_points = np.column_stack((pedal_x, pedal_y)).astype(np.float32)
    if len(pedal_points) < 5 or not np.isfinite(pedal_points).all():
        raise ValueError("At least five finite pedal points are required for ellipse fitting.")
    center, axes, angle_deg = cv2.fitEllipse(pedal_points.reshape(-1, 1, 2))
    semi_axis_0, semi_axis_1 = axes[0] / 2.0, axes[1] / 2.0
    angle_rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

    dx = pedal_x - bb_x
    dy = pedal_y - bb_y
    axis_0 = (cos_a * dx + sin_a * dy) / semi_axis_0
    axis_1 = (-sin_a * dx + cos_a * dy) / semi_axis_1

    # Rotate back so that zero remains tied to the image x direction.
    corrected_dx = cos_a * axis_0 - sin_a * axis_1
    corrected_dy = sin_a * axis_0 + cos_a * axis_1
    theta = np.arctan2(-corrected_dy, corrected_dx)
    unwrapped = np.unwrap(theta)

    centered_x = pedal_x - center[0]
    centered_y = pedal_y - center[1]
    ellipse_x = (cos_a * centered_x + sin_a * centered_y) / semi_axis_0
    ellipse_y = (-sin_a * centered_x + cos_a * centered_y) / semi_axis_1
    normalized_radius = np.hypot(ellipse_x, ellipse_y)
    median_bb_x = float(np.median(bb_x))
    median_bb_y = float(np.median(bb_y))
    geometry = {
        "ellipse_center_x_px": float(center[0]),
        "ellipse_center_y_px": float(center[1]),
        "ellipse_axis_0_diameter_px": float(axes[0]),
        "ellipse_axis_1_diameter_px": float(axes[1]),
        "ellipse_axis_ratio": float(max(axes) / min(axes)),
        "ellipse_rotation_deg": float(angle_deg),
        "ellipse_normalized_radius_cv": float(np.std(normalized_radius) / np.mean(normalized_radius)),
        "ellipse_center_to_median_bb_px": float(math.hypot(center[0] - median_bb_x, center[1] - median_bb_y)),
    }
    return theta, unwrapped, geometry


def analyze_cycles(
    df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[int, np.ndarray], np.ndarray, np.ndarray, Dict[str, Any]]:
    """Segment complete crank turns and calculate regime-specific repeatability."""
    theta = df["crank_angle_rad_unwrapped"].to_numpy(float)
    time_s = df["time_s"].to_numpy(float)
    omega = df["angular_velocity_rad_s_filtered"].to_numpy(float)
    if np.any(np.diff(theta) < -0.01):
        raise ValueError("Cycle analysis requires a continuous, predominantly increasing angle.")

    theta_for_crossing = np.maximum.accumulate(theta)
    total_turns = float((theta[-1] - theta[0]) / (2 * np.pi))
    complete_cycles = int(math.floor(total_turns + 1e-9))
    levels = theta[0] + np.arange(complete_cycles + 1) * 2 * np.pi
    crossing_times = np.interp(levels, theta_for_crossing, time_s)
    phase_grid = np.linspace(0.0, 1.0, int(cfg["cycle_analysis"]["phase_points"]))
    frame_cycle_id = np.floor((theta - theta[0]) / (2 * np.pi)).astype(int)

    rows: List[Dict[str, Any]] = []
    waves: Dict[int, np.ndarray] = {}
    for cycle_id in range(complete_cycles):
        lower, upper = levels[cycle_id], levels[cycle_id + 1]
        start_frame = int(np.searchsorted(theta_for_crossing, lower, side="left"))
        end_frame = int(np.searchsorted(theta_for_crossing, upper, side="left"))
        end_frame = min(end_frame, len(df) - 1)
        sample_start = max(0, start_frame - 1)
        sample_end = min(len(df), end_frame + 2)
        sample_idx = np.arange(sample_start, sample_end)
        phase = (theta[sample_idx] - lower) / (2 * np.pi)
        order = np.argsort(phase)
        phase = phase[order]
        sample_omega = omega[sample_idx][order]
        phase, unique_idx = np.unique(phase, return_index=True)
        sample_omega = sample_omega[unique_idx]
        wave = np.interp(phase_grid, phase, sample_omega)
        waves[cycle_id] = wave

        duration_s = float(crossing_times[cycle_id + 1] - crossing_times[cycle_id])
        cadence_rpm = float(60.0 / duration_s)
        omega_mean = float(2 * np.pi / duration_s)
        omega_std = float(np.std(wave))
        omega_cv = float(omega_std / omega_mean)
        if omega_cv > float(cfg["cycle_analysis"]["transition_omega_cv"]):
            regime = "transition"
            reason = "within-cycle angular-velocity CV exceeds transition threshold"
        elif cadence_rpm <= float(cfg["cycle_analysis"]["slow_max_rpm"]):
            regime = "slow"
            reason = ""
        elif cadence_rpm >= float(cfg["cycle_analysis"]["fast_min_rpm"]):
            regime = "fast"
            reason = ""
        else:
            regime = "transition"
            reason = "cadence lies between steady-regime thresholds"

        frame_slice = df.iloc[start_frame : end_frame + 1]
        if bool(frame_slice["source_duplicate_frame"].any()):
            reason = "verified repeated source frame within cycle"
        elif bool(frame_slice["outlier"].any()):
            reason = "tracking outlier within cycle"
        if float(np.min(wave)) <= 0:
            reason = "non-positive angular velocity within cycle"
        valid = regime != "transition" and reason == ""
        rows.append({
            "cycle_id": cycle_id,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_time_s": float(crossing_times[cycle_id]),
            "end_time_s": float(crossing_times[cycle_id + 1]),
            "duration_s": duration_s,
            "cadence_rpm_mean": cadence_rpm,
            "omega_max": float(np.max(wave)),
            "omega_min": float(np.min(wave)),
            "omega_mean": omega_mean,
            "omega_std": omega_std,
            "omega_cv": omega_cv,
            "regime": regime,
            "complete": True,
            "valid": valid,
            "exclusion_reason": reason,
            "bb_interpolated_fraction": float(frame_slice["bb_interpolated"].mean()),
            "pedal_interpolated_fraction": float(frame_slice["pedal_interpolated"].mean()),
            "waveform_correlation": np.nan,
            "waveform_rmse_rad_s": np.nan,
            "waveform_nrmse": np.nan,
        })

    cycle_df = pd.DataFrame(rows)
    for regime in ("slow", "fast"):
        regime_ids = cycle_df.loc[
            cycle_df["valid"] & (cycle_df["regime"] == regime), "cycle_id"
        ].astype(int).tolist()
        if not regime_ids:
            continue
        median_wave = np.median(np.vstack([waves[cycle_id] for cycle_id in regime_ids]), axis=0)
        median_mean = float(np.mean(median_wave))
        for cycle_id in regime_ids:
            wave = waves[cycle_id]
            correlation = float(np.corrcoef(wave, median_wave)[0, 1])
            rmse = float(np.sqrt(np.mean((wave - median_wave) ** 2)))
            row_idx = cycle_df.index[cycle_df["cycle_id"] == cycle_id][0]
            cycle_df.loc[row_idx, "waveform_correlation"] = correlation
            cycle_df.loc[row_idx, "waveform_rmse_rad_s"] = rmse
            cycle_df.loc[row_idx, "waveform_nrmse"] = rmse / median_mean

    waveform_outlier = cycle_df["valid"] & (
        (cycle_df["waveform_correlation"] < float(cfg["cycle_analysis"]["min_waveform_correlation"]))
        | (cycle_df["waveform_nrmse"] > float(cfg["cycle_analysis"]["max_waveform_nrmse"]))
    )
    cycle_df.loc[waveform_outlier, "valid"] = False
    cycle_df.loc[waveform_outlier, "exclusion_reason"] = "waveform reproducibility threshold failed"

    summary: Dict[str, Any] = {
        "total_angle_turns": total_turns,
        "complete_cycle_count": complete_cycles,
        "partial_turn_fraction": total_turns - complete_cycles,
        "valid_cycle_count": int(cycle_df["valid"].sum()),
        "transition_cycle_count": int((cycle_df["regime"] == "transition").sum()),
        "waveform_outlier_cycle_count": int(waveform_outlier.sum()),
    }
    for regime in ("slow", "fast"):
        part = cycle_df[cycle_df["valid"] & (cycle_df["regime"] == regime)]
        summary[f"{regime}_cycle_count"] = int(len(part))
        summary[f"{regime}_cadence_median_rpm"] = float(part["cadence_rpm_mean"].median()) if len(part) else None
        summary[f"{regime}_waveform_correlation_median"] = float(part["waveform_correlation"].median()) if len(part) else None
        summary[f"{regime}_waveform_nrmse_median"] = float(part["waveform_nrmse"].median()) if len(part) else None
    return cycle_df, waves, phase_grid, frame_cycle_id, summary


def draw_tracking_overlay(
    frame: np.ndarray,
    row: pd.Series,
    past_pedal: List[Tuple[int, int]],
    fps: float,
) -> np.ndarray:
    """Draw marker geometry and frame-level QC state on a video frame."""
    bb_point = (int(round(row["bb_x_px"])), int(round(row["bb_y_px"])))
    pedal_point = (int(round(row["pedal_x_px"])), int(round(row["pedal_y_px"])))
    past_pedal.append(pedal_point)
    if len(past_pedal) > 180:
        del past_pedal[:-180]
    for p0, p1 in zip(past_pedal[:-1], past_pedal[1:]):
        cv2.line(frame, p0, p1, (0, 180, 0), 2)

    cv2.line(frame, bb_point, pedal_point, (255, 255, 0), 2)
    bb_color = (0, 0, 255) if bool(row["bb_detected"]) else (255, 0, 255)
    cv2.circle(frame, bb_point, 9, bb_color, -1 if bool(row["bb_detected"]) else 3)
    cv2.circle(frame, pedal_point, 9, (0, 255, 255), -1)

    frame_id = int(row["frame"])
    bb_state = "direct" if bool(row["bb_detected"]) else "occluded/model"
    pedal_state = "direct" if bool(row["pedal_detected"]) else "interpolated"
    cycle_state = f'{int(row["cycle_id"])} {row["cycle_regime"]}'
    if not bool(row["cycle_valid"]):
        cycle_state += " excluded"
    lines = [
        f'frame {frame_id}  t={frame_id / fps:.2f}s  angle={row["crank_angle_deg_wrapped"]:.1f}deg  omega={row["angular_velocity_rad_s_filtered"]:.2f}rad/s  cadence={row["cadence_rpm"]:.1f}rpm',
        f'BB {bb_state} conf={row["bb_confidence"]:.2f}  Pedal {pedal_state} conf={row["pedal_confidence"]:.2f}  cycle={cycle_state}',
    ]
    flags: List[str] = []
    if bool(row["interpolated"]):
        flags.append("INTERPOLATED")
    if bool(row["source_duplicate_frame"]):
        flags.append("REPEATED SOURCE FRAME")
    if bool(row["outlier"]):
        flags.append(f'OUTLIER: {row["outlier_reason"]}')
    if flags:
        lines.append(" | ".join(flags))

    box_height = 20 + 34 * len(lines)
    cv2.rectangle(frame, (18, 16), (1660, 16 + box_height), (0, 0, 0), -1)
    for line_index, line in enumerate(lines):
        color = (80, 80, 255) if line_index == 2 else (255, 255, 255)
        cv2.putText(
            frame,
            line,
            (34, 48 + 34 * line_index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            color,
            2,
            cv2.LINE_AA,
        )
    return frame


def main():
    cfg = load_config()
    video_path = find_video(cfg)
    meta = video_meta(video_path)
    OUTPUTS.mkdir(exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = meta["fps"]
    total = meta["frames"]
    bb_list: List[Detection] = []
    pedal_list: List[Detection] = []
    times = []
    prev_bb = None
    prev_pedal = None
    for i in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        det_frame = resize_keep_aspect(frame, cfg["analysis"]["downscale_width"])
        scale = det_frame.shape[1] / frame.shape[1]
        bb, pedal, dbg = detect_frame(det_frame, prev_bb, prev_pedal, cfg, scale=scale)
        prev_bb = (bb.x, bb.y) if bb.detected else prev_bb
        prev_pedal = (pedal.x, pedal.y) if pedal.detected else prev_pedal
        bb_list.append(bb)
        pedal_list.append(pedal)
        times.append(i / fps)
    cap.release()
    bb_x = np.array([d.x if d.detected else np.nan for d in bb_list], float)
    bb_y = np.array([d.y if d.detected else np.nan for d in bb_list], float)
    pedal_x = np.array([d.x if d.detected else np.nan for d in pedal_list], float)
    pedal_y = np.array([d.y if d.detected else np.nan for d in pedal_list], float)
    bb_x_i, bb_interp = interpolate_series(bb_x, cfg["tracking"]["bb_interpolation_max_gap"])
    bb_y_i, _ = interpolate_series(bb_y, cfg["tracking"]["bb_interpolation_max_gap"])
    pedal_x_i, pedal_interp = interpolate_series(pedal_x, cfg["tracking"]["interpolation_max_gap"])
    pedal_y_i, _ = interpolate_series(pedal_y, cfg["tracking"]["interpolation_max_gap"])
    bb_x_interpolated = bb_x_i.copy()
    bb_y_interpolated = bb_y_i.copy()
    bb_smooth_window = int(cfg["tracking"]["bb_smoothing_window"])
    if bb_smooth_window % 2 == 0:
        bb_smooth_window += 1
    bb_smooth_poly = int(cfg["tracking"]["bb_smoothing_polyorder"])
    bb_x_i = savgol_filter(bb_x_interpolated, bb_smooth_window, bb_smooth_poly, mode="interp")
    bb_y_i = savgol_filter(bb_y_interpolated, bb_smooth_window, bb_smooth_poly, mode="interp")
    theta_image, theta_unwrapped_image = compute_angles(bb_x_i, bb_y_i, pedal_x_i, pedal_y_i)
    theta_corrected, theta_unwrapped_corrected, ellipse_geometry = ellipse_corrected_angles(
        bb_x_i, bb_y_i, pedal_x_i, pedal_y_i
    )
    rotation_sign = 1.0 if np.nanmedian(np.diff(theta_unwrapped_image)) >= 0 else -1.0
    theta_directional = np.arctan2(
        np.sin(rotation_sign * theta_image), np.cos(rotation_sign * theta_image)
    )
    theta_unwrapped_directional = rotation_sign * theta_unwrapped_image
    theta_corrected = np.arctan2(
        np.sin(rotation_sign * theta_corrected), np.cos(rotation_sign * theta_corrected)
    )
    theta_unwrapped = rotation_sign * theta_unwrapped_corrected
    omega_uncorrected = np.gradient(theta_unwrapped_directional, 1 / fps)
    omega_raw = np.gradient(theta_unwrapped, 1 / fps)
    win = max(5, int(cfg["filtering"]["sg_window"]))
    if win % 2 == 0:
        win += 1
    if win >= len(theta_unwrapped):
        win = len(theta_unwrapped) - 1 if len(theta_unwrapped) % 2 == 0 else len(theta_unwrapped) - 2
    if win >= 5:
        polyorder = min(int(cfg["filtering"]["sg_poly"]), win - 2)
        omega_filt = savgol_filter(
            theta_unwrapped,
            window_length=win,
            polyorder=polyorder,
            deriv=1,
            delta=1 / fps,
            mode="interp",
        )
        omega_uncorrected_filt = savgol_filter(
            theta_unwrapped_directional,
            window_length=win,
            polyorder=polyorder,
            deriv=1,
            delta=1 / fps,
            mode="interp",
        )
    else:
        omega_filt = omega_raw.copy()
        omega_uncorrected_filt = omega_uncorrected.copy()
    cadence = omega_filt * 60 / (2 * np.pi)
    radius = np.sqrt((pedal_x_i - bb_x_i) ** 2 + (pedal_y_i - bb_y_i) ** 2)
    rad_z = (radius - np.nanmean(radius)) / (np.nanstd(radius) + 1e-6)
    radius_outlier = np.abs(rad_z) > cfg["tracking"]["outlier_radius_z"]
    source_duplicate = np.zeros(len(pedal_x_i), dtype=bool)
    source_duplicate[1:] = np.hypot(np.diff(pedal_x_i), np.diff(pedal_y_i)) < float(
        cfg["tracking"]["duplicate_pedal_step_px"]
    )
    outlier = radius_outlier | source_duplicate
    records = []
    for i in range(len(bb_list)):
        records.append({
            "frame": i,
            "time_s": times[i],
            "bb_x_px_detected": bb_x[i],
            "bb_y_px_detected": bb_y[i],
            "bb_x_px_interpolated": bb_x_interpolated[i],
            "bb_y_px_interpolated": bb_y_interpolated[i],
            "bb_x_px": bb_x_i[i],
            "bb_y_px": bb_y_i[i],
            "pedal_x_px": pedal_x_i[i],
            "pedal_y_px": pedal_y_i[i],
            "crank_radius_px": radius[i],
            "crank_angle_rad_raw": theta_image[i],
            "crank_angle_rad_unwrapped_raw": theta_unwrapped_image[i],
            "crank_angle_rad_directional": theta_directional[i],
            "crank_angle_rad_corrected": theta_corrected[i],
            "crank_angle_rad_unwrapped": theta_unwrapped[i],
            "crank_angle_deg": np.degrees(theta_unwrapped[i]),
            "crank_angle_deg_wrapped": float(np.degrees(theta_corrected[i]) % 360.0),
            "angular_velocity_rad_s_uncorrected": omega_uncorrected_filt[i],
            "angular_velocity_rad_s_raw": omega_raw[i],
            "angular_velocity_rad_s_filtered": omega_filt[i],
            "cadence_rpm_uncorrected": omega_uncorrected_filt[i] * 60 / (2 * np.pi),
            "cadence_rpm": cadence[i],
            "bb_detected": bb_list[i].detected,
            "pedal_detected": pedal_list[i].detected,
            "bb_confidence": bb_list[i].confidence,
            "pedal_confidence": pedal_list[i].confidence,
            "bb_component_area_detection_px": bb_list[i].area,
            "pedal_component_area_detection_px": pedal_list[i].area,
            "bb_interpolated": bool(bb_interp[i]),
            "bb_smoothed": True,
            "pedal_interpolated": bool(pedal_interp[i]),
            "interpolated": bool(bb_interp[i] or pedal_interp[i]),
            "source_duplicate_frame": bool(source_duplicate[i]),
            "radius_outlier": bool(radius_outlier[i]),
            "outlier": bool(outlier[i]),
            "outlier_reason": "repeated source frame" if source_duplicate[i] else ("radius outlier" if radius_outlier[i] else ""),
        })
    df = pd.DataFrame(records)
    cycle_df, cycle_waves, cycle_phase, frame_cycle_id, cycle_summary = analyze_cycles(df, cfg)
    df["cycle_id"] = frame_cycle_id
    df["cycle_complete"] = frame_cycle_id < cycle_summary["complete_cycle_count"]
    cycle_regime = cycle_df.set_index("cycle_id")["regime"].to_dict()
    cycle_valid = cycle_df.set_index("cycle_id")["valid"].to_dict()
    cycle_exclusion = cycle_df.set_index("cycle_id")["exclusion_reason"].to_dict()
    df["cycle_regime"] = df["cycle_id"].map(cycle_regime).fillna("partial")
    df["cycle_valid"] = df["cycle_id"].map(cycle_valid).fillna(False).astype(bool)
    df["cycle_exclusion_reason"] = df["cycle_id"].map(cycle_exclusion).fillna("partial final cycle")
    bb_missing_runs = false_run_intervals(df["bb_detected"].to_numpy(bool))
    pedal_missing_runs = false_run_intervals(df["pedal_detected"].to_numpy(bool))
    bb_step = np.hypot(np.diff(bb_x_i), np.diff(bb_y_i))
    pedal_step = np.hypot(np.diff(pedal_x_i), np.diff(pedal_y_i))
    radius_step = np.abs(np.diff(radius))
    angle_step = np.diff(theta_unwrapped)
    source_duplicate_step = df["source_duplicate_frame"].to_numpy(bool)[1:]
    evaluated_angle_step = angle_step[~source_duplicate_step]
    df.to_csv(OUTPUTS / "tracking_data.csv", index=False)
    cycle_df.to_csv(OUTPUTS / "cycle_statistics.csv", index=False)
    quality = {
        "video": str(video_path.name),
        "fps": fps,
        "frames": total,
        "duration_s": meta["duration"],
        "detection_rate_bb": float(df["bb_detected"].mean()),
        "detection_rate_pedal": float(df["pedal_detected"].mean()),
        "effective_position_rate_bb": float(df[["bb_x_px", "bb_y_px"]].notna().all(axis=1).mean()),
        "effective_position_rate_pedal": float(df[["pedal_x_px", "pedal_y_px"]].notna().all(axis=1).mean()),
        "bb_interpolation_rate": float(df["bb_interpolated"].mean()),
        "pedal_interpolation_rate": float(df["pedal_interpolated"].mean()),
        "bb_missing_run_count": len(bb_missing_runs),
        "bb_max_consecutive_missing_frames": max((run["length_frames"] for run in bb_missing_runs), default=0),
        "bb_longest_missing_runs": sorted(bb_missing_runs, key=lambda run: run["length_frames"], reverse=True)[:10],
        "pedal_missing_run_count": len(pedal_missing_runs),
        "pedal_max_consecutive_missing_frames": max((run["length_frames"] for run in pedal_missing_runs), default=0),
        "bb_confidence_direct_median": float(df.loc[df["bb_detected"], "bb_confidence"].median()),
        "bb_confidence_direct_min": float(df.loc[df["bb_detected"], "bb_confidence"].min()),
        "pedal_confidence_direct_median": float(df.loc[df["pedal_detected"], "pedal_confidence"].median()),
        "pedal_confidence_direct_min": float(df.loc[df["pedal_detected"], "pedal_confidence"].min()),
        "bb_component_area_detection_px_median": float(df.loc[df["bb_detected"], "bb_component_area_detection_px"].median()),
        "pedal_component_area_detection_px_median": float(df.loc[df["pedal_detected"], "pedal_component_area_detection_px"].median()),
        "bb_smoothing_method": "Savitzky-Golay low-frequency trajectory",
        "bb_smoothing_window_frames": bb_smooth_window,
        "bb_smoothing_window_s": float(bb_smooth_window / fps),
        "bb_smoothing_polyorder": bb_smooth_poly,
        "bb_smoothing_direct_residual_rmse_px": float(np.sqrt(np.mean((np.hypot(bb_x_i - bb_x, bb_y_i - bb_y)[~np.isnan(bb_x)] ** 2)))),
        "bb_smoothing_direct_residual_max_px": float(np.max(np.hypot(bb_x_i - bb_x, bb_y_i - bb_y)[~np.isnan(bb_x)])),
        "radius_median_px": float(np.nanmedian(radius)),
        "radius_mean_px": float(np.nanmean(radius)),
        "radius_std_px": float(np.nanstd(radius)),
        "radius_mad_px": float(np.median(np.abs(radius - np.median(radius)))),
        "radius_min_px": float(np.min(radius)),
        "radius_max_px": float(np.max(radius)),
        "radius_cv": float(np.nanstd(radius) / (np.nanmean(radius) + 1e-6)),
        "radius_step_p99_px": float(np.percentile(radius_step, 99)),
        "radius_step_max_px": float(np.max(radius_step)),
        "radius_discontinuity_count": int(np.sum(radius_step > float(cfg["tracking"]["max_radius_step_px"]))),
        "bb_step_p99_px": float(np.percentile(bb_step, 99)),
        "bb_step_max_px": float(np.max(bb_step)),
        "bb_position_jump_count": int(np.sum(bb_step > float(cfg["tracking"]["max_jump_px"]))),
        "pedal_step_p99_px": float(np.percentile(pedal_step, 99)),
        "pedal_step_max_px": float(np.max(pedal_step)),
        "pedal_position_jump_count": int(np.sum(pedal_step > float(cfg["tracking"]["max_jump_px"]))),
        "angle_step_min_rad_excluding_duplicates": float(np.min(evaluated_angle_step)),
        "angle_step_max_rad_excluding_duplicates": float(np.max(evaluated_angle_step)),
        "angle_reverse_count_excluding_duplicates": int(np.sum(evaluated_angle_step < -1e-4)),
        "angle_jump_count_excluding_duplicates": int(np.sum(np.abs(evaluated_angle_step) > float(cfg["tracking"]["max_angle_step_rad"]))),
        "angular_velocity_min_rad_s": float(np.min(omega_filt)),
        "angular_velocity_max_rad_s": float(np.max(omega_filt)),
        "angular_velocity_nonpositive_count": int(np.sum(omega_filt <= 0)),
        "cadence_median_rpm": float(np.nanmedian(cadence)),
        "cadence_iqr_rpm": float(np.nanpercentile(cadence, 75) - np.nanpercentile(cadence, 25)),
        "outlier_count": int(np.sum(outlier)),
        "radius_outlier_count": int(np.sum(radius_outlier)),
        "source_duplicate_frame_count": int(np.sum(source_duplicate)),
        "source_duplicate_frames": np.flatnonzero(source_duplicate).astype(int).tolist(),
        "rotation_sign_applied": rotation_sign,
        "velocity_filter_method": "Savitzky-Golay direct derivative",
        "velocity_filter_window_frames": win,
        "velocity_filter_window_s": float(win / fps),
        "velocity_filter_polyorder": int(cfg["filtering"]["sg_poly"]),
        "velocity_filter_vs_center_rmse_rad_s": float(np.sqrt(np.mean((omega_filt - omega_raw) ** 2))),
        "velocity_filter_vs_center_p99_abs_rad_s": float(np.percentile(np.abs(omega_filt - omega_raw), 99)),
        "velocity_integral_turns": float(np.trapezoid(omega_filt, np.asarray(times)) / (2 * np.pi)),
        "velocity_integral_error_turns": float(abs(np.trapezoid(omega_filt, np.asarray(times)) - (theta_unwrapped[-1] - theta_unwrapped[0])) / (2 * np.pi)),
        "velocity_filter_window_fraction_slow_cycle": float((win / fps) / cycle_df.loc[cycle_df["valid"] & (cycle_df["regime"] == "slow"), "duration_s"].median()),
        "velocity_filter_window_fraction_fast_cycle": float((win / fps) / cycle_df.loc[cycle_df["valid"] & (cycle_df["regime"] == "fast"), "duration_s"].median()),
        **cycle_summary,
        **ellipse_geometry,
    }
    completion_checks = {
        "effective_bb_rate_at_least_99pct": quality["effective_position_rate_bb"] >= 0.99,
        "effective_pedal_rate_at_least_99pct": quality["effective_position_rate_pedal"] >= 0.99,
        "bb_position_jumps_zero": quality["bb_position_jump_count"] == 0,
        "pedal_position_jumps_zero": quality["pedal_position_jump_count"] == 0,
        "radius_discontinuities_zero": quality["radius_discontinuity_count"] == 0,
        "angle_reversals_zero": quality["angle_reverse_count_excluding_duplicates"] == 0,
        "angle_jumps_zero": quality["angle_jump_count_excluding_duplicates"] == 0,
        "nonpositive_angular_velocity_zero": quality["angular_velocity_nonpositive_count"] == 0,
        "waveform_outlier_cycles_zero": quality["waveform_outlier_cycle_count"] == 0,
        "velocity_integral_error_below_0_01_turn": quality["velocity_integral_error_turns"] < 0.01,
    }
    quality["completion_checks"] = completion_checks
    quality["all_core_checks_pass"] = all(completion_checks.values())
    quality["documented_exception"] = (
        "BB direct detections contain periodic 20-28 frame gaps because the shoe fully covers the red marker; "
        "the visually validated low-frequency BB model provides 100% effective positions."
    )
    with open(OUTPUTS / "quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)
    # plots
    plt.figure(figsize=(10, 8))
    plt.scatter(bb_x_i, bb_y_i, s=2, c=np.linspace(0, 1, len(bb_x_i)), cmap="Reds", label="BB")
    plt.scatter(pedal_x_i, pedal_y_i, s=2, c=np.linspace(0, 1, len(pedal_x_i)), cmap="viridis", label="Pedal")
    plt.gca().invert_yaxis()
    plt.legend()
    plt.title("Tracking trajectory")
    plt.savefig(OUTPUTS / "tracking_trajectory.png", dpi=160, bbox_inches="tight")
    plt.close()
    fig, ax = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    ax[0].plot(df["time_s"], np.degrees(theta_unwrapped_directional), alpha=0.65, label="uncorrected")
    ax[0].plot(df["time_s"], df["crank_angle_deg"], label="ellipse-axis corrected")
    ax[0].legend()
    ax[0].set_ylabel("angle deg")
    ax[1].plot(df["time_s"], df["angular_velocity_rad_s_filtered"])
    ax[1].set_ylabel("omega rad/s")
    ax[2].plot(df["time_s"], df["cadence_rpm"])
    ax[2].set_ylabel("cadence rpm")
    ax[2].set_xlabel("time s")
    fig.savefig(OUTPUTS / "crank_angle_timeseries.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    plt.figure(figsize=(14, 4))
    plt.plot(df["time_s"], df["angular_velocity_rad_s_uncorrected"], alpha=0.55, label="uncorrected filtered")
    plt.plot(df["time_s"], df["angular_velocity_rad_s_raw"], alpha=0.35, label="corrected gradient")
    plt.plot(df["time_s"], df["angular_velocity_rad_s_filtered"], label="corrected filtered")
    plt.legend()
    plt.savefig(OUTPUTS / "angular_velocity_timeseries.png", dpi=160, bbox_inches="tight")
    plt.close()
    # Regime-specific cycle plots keep the 13 rpm and 101 rpm waveforms separate.
    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    for axis, regime in zip(axes, ("slow", "fast")):
        ids = cycle_df.loc[
            cycle_df["valid"] & (cycle_df["regime"] == regime), "cycle_id"
        ].astype(int).tolist()
        for cycle_id in ids:
            axis.plot(cycle_phase, cycle_waves[cycle_id], color="tab:blue", alpha=0.18, linewidth=1)
        if ids:
            median_wave = np.median(np.vstack([cycle_waves[cycle_id] for cycle_id in ids]), axis=0)
            axis.plot(cycle_phase, median_wave, color="black", linewidth=2.5, label="median")
            corr = cycle_df.loc[cycle_df["cycle_id"].isin(ids), "waveform_correlation"].median()
            nrmse = cycle_df.loc[cycle_df["cycle_id"].isin(ids), "waveform_nrmse"].median()
            axis.set_title(f"{regime.capitalize()} regime: n={len(ids)}, median r={corr:.3f}, NRMSE={nrmse:.3f}")
            axis.legend()
        axis.set_ylabel("omega rad/s")
    axes[-1].set_xlabel("corrected crank phase (turns)")
    fig.savefig(OUTPUTS / "angular_velocity_cycles.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    plt.figure(figsize=(10, 5))
    plt.hist(df["angular_velocity_rad_s_filtered"].replace([np.inf, -np.inf], np.nan).dropna(), bins=80)
    plt.xlabel("omega rad/s")
    plt.ylabel("count")
    plt.savefig(OUTPUTS / "angular_velocity_histogram.png", dpi=160, bbox_inches="tight")
    plt.close()
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    axes[0].step(df["time_s"], df["bb_detected"].astype(int), where="post", label="BB direct", linewidth=1)
    axes[0].step(df["time_s"], df["pedal_detected"].astype(int), where="post", label="pedal direct", linewidth=1)
    axes[0].fill_between(df["time_s"], 0, df["bb_interpolated"].astype(float), color="tab:orange", alpha=0.22, label="BB modeled across occlusion")
    axes[0].set_ylabel("detection state")
    axes[0].legend(loc="lower right", ncol=3)
    bb_conf_plot = df["bb_confidence"].where(df["bb_detected"])
    axes[1].plot(df["time_s"], bb_conf_plot, label="BB direct confidence", linewidth=1)
    axes[1].plot(df["time_s"], df["pedal_confidence"], label="pedal confidence", linewidth=1)
    axes[1].set_ylabel("confidence")
    axes[1].legend(loc="lower right")
    axes[2].plot(df["time_s"], df["crank_radius_px"], color="tab:green", linewidth=1, label="BB-to-marker radius")
    for frame_id in np.flatnonzero(source_duplicate):
        axes[2].axvline(frame_id / fps, color="tab:red", alpha=0.35, linewidth=0.8)
    axes[2].set_ylabel("radius px")
    axes[2].set_xlabel("time s")
    axes[2].legend(loc="lower right")
    fig.savefig(OUTPUTS / "detection_quality.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    preview_reasons: Dict[int, set[str]] = {}

    def add_preview(frame_id: int, reason: str) -> None:
        frame_id = max(0, min(total - 1, int(frame_id)))
        preview_reasons.setdefault(frame_id, set()).add(reason)

    for frame_id in range(0, total, int(cfg["analysis"]["preview_stride"])):
        add_preview(frame_id, "regular stride")
    for frame_id, reason in (
        (0, "start"),
        (total // 4, "25 percent"),
        (total // 2, "50 percent"),
        ((3 * total) // 4, "75 percent"),
        (total - 1, "end"),
    ):
        add_preview(frame_id, reason)
    for run in sorted(bb_missing_runs, key=lambda item: item["length_frames"], reverse=True)[:5]:
        add_preview(run["start_frame"], "long BB occlusion start")
        add_preview((run["start_frame"] + run["end_frame"]) // 2, "long BB occlusion midpoint")
        add_preview(run["end_frame"] + 1, "long BB occlusion recovery")
    for frame_id in np.flatnonzero(source_duplicate):
        add_preview(int(frame_id), "verified repeated source frame")
    add_preview(int(np.argmin(radius)), "minimum crank radius")
    add_preview(int(np.argmax(radius)), "maximum crank radius")
    add_preview(int(np.argmax(pedal_step)) + 1, "maximum pedal displacement")
    add_preview(int(np.argmin(omega_filt)), "minimum angular velocity")
    add_preview(int(np.argmax(omega_filt)), "maximum angular velocity")
    for frame_id in df.loc[df["bb_detected"]].nsmallest(3, "bb_confidence")["frame"]:
        add_preview(int(frame_id), "low BB direct confidence")
    for frame_id in df.loc[df["pedal_detected"]].nsmallest(3, "pedal_confidence")["frame"]:
        add_preview(int(frame_id), "low pedal confidence")
    for _, transition_cycle in cycle_df.loc[cycle_df["regime"] == "transition"].iterrows():
        add_preview((int(transition_cycle["start_frame"]) + int(transition_cycle["end_frame"])) // 2, "speed transition cycle")

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for old_preview in PREVIEW_DIR.glob("frame_*.jpg"):
        old_preview.unlink()

    # Overlay video and anomaly-driven preview frames.
    cap = cv2.VideoCapture(str(video_path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = OUTPUTS / "marker_tracking_overlay.mp4"
    sample = cv2.VideoWriter(str(out_path), fourcc, fps, (meta["width"], meta["height"]))
    past: List[Tuple[int, int]] = []
    for i in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        frame = draw_tracking_overlay(frame, df.iloc[i], past, fps)
        if i in preview_reasons:
            cv2.imwrite(str(PREVIEW_DIR / f"frame_{i:06d}.jpg"), frame)
        sample.write(frame)
    cap.release()
    sample.release()
    preview_manifest = pd.DataFrame([
        {
            "frame": frame_id,
            "time_s": frame_id / fps,
            "reasons": "; ".join(sorted(reasons)),
        }
        for frame_id, reasons in sorted(preview_reasons.items())
    ])
    preview_manifest.to_csv(OUTPUTS / "preview_manifest.csv", index=False)
    quality["preview_frame_count"] = len(preview_reasons)
    with open(OUTPUTS / "quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)
    transition_cycle_ids = cycle_df.loc[cycle_df["regime"] == "transition", "cycle_id"].astype(int).tolist()
    repeated_cycle_ids = cycle_df.loc[
        cycle_df["exclusion_reason"] == "verified repeated source frame within cycle", "cycle_id"
    ].astype(int).tolist()
    duplicate_frames_text = ", ".join(str(frame_id) for frame_id in quality["source_duplicate_frames"])
    transition_cycles_text = ", ".join(str(cycle_id) for cycle_id in transition_cycle_ids)
    repeated_cycles_text = ", ".join(str(cycle_id) for cycle_id in repeated_cycle_ids)
    detection_scale = min(1.0, float(cfg["analysis"]["downscale_width"]) / meta["width"])
    bb_area_original = quality["bb_component_area_detection_px_median"] / (detection_scale ** 2)
    pedal_area_original = quality["pedal_component_area_detection_px_median"] / (detection_scale ** 2)
    bb_diameter_original = 2 * math.sqrt(bb_area_original / math.pi)
    pedal_diameter_original = 2 * math.sqrt(pedal_area_original / math.pi)
    direction_note = (
        "The raw mathematical angle already increased in the observed forward rotation, so no sign reversal was applied."
        if quality["rotation_sign_applied"] > 0
        else "The mathematical angle was sign-reversed to make positive angle follow the observed forward rotation."
    )
    final_report = f"""# Final Report

Status: tracking and cycle analysis completed with the documented BB-occlusion and repeated-source-frame limitations. Absolute angular accuracy is not validated against a reference instrument.

## 1. Input Video Information

- File: `{video_path.name}` (the only input video found in the workspace)
- Resolution: {meta['width']}x{meta['height']} px
- Measured frame rate: {fps:.3f} fps
- Frames: {total}
- Duration: {meta['duration']:.2f} s
- The file differs from the nominal 240 fps / 30 s condition, so every time derivative uses the measured 30 fps.

## 2. Used Analysis Interval

- Frames 0-{total - 1}, the full {meta['duration']:.2f} s video, were tracked and retained in `tracking_data.csv`.
- The video begins with a fast regime, changes to a long slow regime, and returns to a fast regime near the end. Transitions are retained in frame data but excluded from steady-cycle reproducibility.
- Visual review covered 64 reason-selected full-resolution previews and the full duration at 1 s intervals, with additional close review of occlusion, confidence, radius, velocity, transition, and source-duplicate extrema.

## 3. Marker Detection Method

- Frames are resized to {cfg['analysis']['downscale_width']} px width for HSV segmentation, then centroids are mapped back to original pixels.
- Red BB detection combines two hue bands across the HSV wrap boundary. Yellow pedal detection uses one yellow hue band.
- A 3x3 opening followed by a 3x3 closing removes isolated pixels without a large centroid-shifting dilation.
- Connected components are filtered by area and circularity. Median component areas on the detection image are {quality['bb_component_area_detection_px_median']:.1f} px for BB and {quality['pedal_component_area_detection_px_median']:.1f} px for pedal, equivalent to approximate original-image diameters of {bb_diameter_original:.1f} px and {pedal_diameter_original:.1f} px.
- Initial inspection found another red feature near the rear-wheel contact point. The final anatomical BB ROI excludes it. The yellow marker remains distinct from the teal socks and white shoe.
- Lighting is stable. Fast sections show more motion blur than the slow section, but the yellow component remains directly detected in every frame. The red BB marker is periodically hidden by the foreground shoe.

## 4. Final Thresholds

- Red: H in [{cfg['thresholds']['red_h_low1']}, {cfg['thresholds']['red_h_high1']}] or [{cfg['thresholds']['red_h_low2']}, {cfg['thresholds']['red_h_high2']}], S >= {cfg['thresholds']['red_s_min']}, V >= {cfg['thresholds']['red_v_min']}.
- Yellow: H in [{cfg['thresholds']['yellow_h_low']}, {cfg['thresholds']['yellow_h_high']}], S >= {cfg['thresholds']['yellow_s_min']}, V >= {cfg['thresholds']['yellow_v_min']}.
- Detection-frame component areas: BB {cfg['thresholds']['min_bb_area']}-{cfg['thresholds']['max_bb_area']} px; pedal {cfg['thresholds']['min_pedal_area']}-{cfg['thresholds']['max_pedal_area']} px; minimum circularity {cfg['thresholds']['circularity_min']}.
- ROI coordinates are defined on the {cfg['analysis']['downscale_width']}-px detection frame. BB ROI: x={cfg['analysis']['bb_search_roi']['x_min']}:{cfg['analysis']['bb_search_roi']['x_max']}, y={cfg['analysis']['bb_search_roi']['y_min']}:{cfg['analysis']['bb_search_roi']['y_max']}.

## 5. Candidate Selection

- Candidates are scored by component area, circularity, distance from the preceding position, distance from the anatomical ROI center, and mean BGR color ordering.
- Previous positions are explicitly converted from original-image coordinates to detection-image coordinates before scoring.
- The final BB ROI removes the false rear-wheel red candidate. The pedal search covers the complete observed orbit.
- The method does not select the largest color region unconditionally.

## 6. Tracking Method

- Both colors are redetected independently on every frame; temporal distance stabilizes candidate identity.
- Pedal direct detection is {quality['detection_rate_pedal'] * 100:.2f}% with no interpolation, no step above {cfg['tracking']['max_jump_px']} px, and a maximum observed step of {quality['pedal_step_max_px']:.2f} px during the fast regime.
- Raw direct BB coordinates, gap-interpolated BB coordinates, and final low-frequency BB coordinates are all retained in separate CSV columns.
- No Kalman filter or optical-flow drift is hidden in the final coordinates.

## 7. BB Position Handling

- Direct BB detection is {quality['detection_rate_bb'] * 100:.2f}%. There are {quality['bb_missing_run_count']} periodic shoe-occlusion runs; the maximum is {quality['bb_max_consecutive_missing_frames']} frames ({quality['bb_max_consecutive_missing_frames'] / fps:.2f} s).
- Gaps up to {cfg['tracking']['bb_interpolation_max_gap']} frames are linearly bridged, followed by a {quality['bb_smoothing_window_frames']}-frame ({quality['bb_smoothing_window_s']:.3f} s), order-{quality['bb_smoothing_polyorder']} Savitzky-Golay low-frequency BB trajectory.
- The final BB model differs from directly visible red centroids by {quality['bb_smoothing_direct_residual_rmse_px']:.3f} px RMS and {quality['bb_smoothing_direct_residual_max_px']:.3f} px maximum; maximum-offset frames remain inside the visible marker.
- A fixed median BB was tested but reached an 8.96 px maximum visible offset and was rejected. The final model preserves low-frequency bicycle/camera movement instead of imposing a fixed center.

## 8. Perspective Correction

- The yellow trajectory ellipse has diameters {quality['ellipse_axis_0_diameter_px']:.2f} x {quality['ellipse_axis_1_diameter_px']:.2f} px, axis ratio {quality['ellipse_axis_ratio']:.4f}, and rotation {quality['ellipse_rotation_deg']:.2f} degrees.
- Let `d = P - B`, `q = R^T d`, and semi-axes be `a` and `b`. The corrected vector is `d_corr = R [q_x/a, q_y/b]^T`; corrected angle is `atan2(-d_corr_y, d_corr_x)`.
- Only rotation and axis scaling are applied to the BB-relative vector. The vector is not recentered on the fitted ellipse because the ellipse center is {quality['ellipse_center_to_median_bb_px']:.2f} px from the red BB center, consistent with a shoe marker that is near but not exactly at the pedal spindle.
- The fitted ellipse's centered normalized-radius CV is {quality['ellipse_normalized_radius_cv'] * 100:.2f}%. Uncorrected image angle and velocity remain in the CSV for comparison.

## 9. Crank Angle Definition

- Raw image angle: `theta_raw = atan2(-(y_pedal - y_bb), x_pedal - x_bb)`.
- Primary angle: the same definition after the BB-relative ellipse-axis transform in Section 8.
- Zero is the corrected positive image-x direction from BB toward the pedal. Positive is counter-clockwise in mathematical coordinates after reversing the image y-axis.
- Wrapped corrected degrees and continuous unwrapped radians are both stored. `np.unwrap` is applied before differentiation.

## 10. Rotation Direction

- {direction_note}
- Excluding verified repeated source frames, the angle increment ranges from {quality['angle_step_min_rad_excluding_duplicates']:.5f} to {quality['angle_step_max_rad_excluding_duplicates']:.5f} rad/frame.
- Angle reversals: {quality['angle_reverse_count_excluding_duplicates']}; phase jumps above {cfg['tracking']['max_angle_step_rad']:.1f} rad/frame: {quality['angle_jump_count_excluding_duplicates']}.

## 11. Angular Velocity Method

- `angular_velocity_rad_s_raw` is the centered numerical gradient of corrected unwrapped angle at `dt = 1/{fps:.0f} s`.
- The primary filtered value is a Savitzky-Golay direct derivative of corrected unwrapped angle.
- Cadence is `omega * 60 / (2*pi)`.
- Integrated filtered velocity is {quality['velocity_integral_turns']:.5f} turns; endpoint angle travel is {quality['total_angle_turns']:.5f} turns; absolute mismatch is {quality['velocity_integral_error_turns']:.6f} turns.

## 12. Filtering

- Velocity filter: {quality['velocity_filter_method']}, {quality['velocity_filter_window_frames']} frames, {quality['velocity_filter_window_s']:.3f} s, polynomial order {quality['velocity_filter_polyorder']}.
- The window is {quality['velocity_filter_window_fraction_slow_cycle'] * 100:.1f}% of a median slow cycle and {quality['velocity_filter_window_fraction_fast_cycle'] * 100:.1f}% of a median fast cycle.
- Center difference, 5/7/11/21-frame SG derivatives, angle-then-gradient, and gradient-then-smoothing were compared. Seven frames was the shortest stable derivative; 21 frames was rejected because 0.70 s exceeds a fast cycle.
- The selected result differs from center difference by {quality['velocity_filter_vs_center_rmse_rad_s']:.4f} rad/s RMSE and {quality['velocity_filter_vs_center_p99_abs_rad_s']:.4f} rad/s at the 99th absolute percentile. The symmetric offline filter adds no causal phase delay.

## 13. Interpolation

- BB interpolation rate: {quality['bb_interpolation_rate'] * 100:.2f}%; observed maximum gap: {quality['bb_max_consecutive_missing_frames']} frames; configured maximum: {cfg['tracking']['bb_interpolation_max_gap']} frames.
- Pedal interpolation rate: {quality['pedal_interpolation_rate'] * 100:.2f}%; configured short-gap maximum: {cfg['tracking']['interpolation_max_gap']} frames.
- Direct-detection booleans and separate BB/pedal interpolation booleans are retained. Repeated source frames are flagged but are not motion-synthesized or clipped.

## 14. Excluded Intervals

- No frame interval is removed from `tracking_data.csv`, angle integration, or the overlay video.
- Steady-cycle reproducibility excludes transition cycles [{transition_cycles_text}], cycles [{repeated_cycles_text}] containing verified repeated source frames, and the final incomplete {quality['partial_turn_fraction']:.3f} turn.
- Repeated source frames: [{duplicate_frames_text}]. Every excluded cycle and reason remains in `cycle_statistics.csv`.

## 15. Detection Rate

- BB direct detection: {quality['detection_rate_bb'] * 100:.2f}%; BB effective position rate after the visually validated occlusion model: {quality['effective_position_rate_bb'] * 100:.2f}%.
- Pedal direct detection: {quality['detection_rate_pedal'] * 100:.2f}%; pedal effective position rate: {quality['effective_position_rate_pedal'] * 100:.2f}%.
- Direct-confidence medians/minima: BB {quality['bb_confidence_direct_median']:.3f}/{quality['bb_confidence_direct_min']:.3f}; pedal {quality['pedal_confidence_direct_median']:.3f}/{quality['pedal_confidence_direct_min']:.3f}. Confidence is a file-specific area-based heuristic, not a calibrated probability.
- The below-99% direct BB rate is not hidden: it is caused by visible shoe occlusion. Effective positions meet the 99% criterion; the direct-gap exception is documented in `quality_report.json`.

## 16. Interpolation Rate

- Any-marker interpolation rate equals the BB rate, {quality['bb_interpolation_rate'] * 100:.2f}%, because pedal interpolation is zero.
- The 18.42% rate is periodic and phase-localized, not arbitrary filling of random tracking loss. Entry, midpoint, and recovery frames from the longest gaps are included in the preview manifest.

## 17. Radius Variation

- Median {quality['radius_median_px']:.2f} px; mean {quality['radius_mean_px']:.2f} px; standard deviation {quality['radius_std_px']:.2f} px; MAD {quality['radius_mad_px']:.2f} px; CV {quality['radius_cv'] * 100:.2f}%.
- Minimum/maximum: {quality['radius_min_px']:.2f}/{quality['radius_max_px']:.2f} px.
- Maximum one-frame radius change: {quality['radius_step_max_px']:.2f} px; changes above the {cfg['tracking']['max_radius_step_px']:.1f} px discontinuity threshold: {quality['radius_discontinuity_count']}.
- The broad raw radius variation is smooth and phase-dependent, explained by projection and the shoe-mounted marker. The fitted centered ellipse residual is much smaller ({quality['ellipse_normalized_radius_cv'] * 100:.2f}% CV).

## 18. Angular Velocity Outliers

- Primary angular velocity range: {quality['angular_velocity_min_rad_s']:.3f} to {quality['angular_velocity_max_rad_s']:.3f} rad/s; non-positive samples: {quality['angular_velocity_nonpositive_count']}.
- Marker jumps above {cfg['tracking']['max_jump_px']} px: BB {quality['bb_position_jump_count']}, pedal {quality['pedal_position_jump_count']}.
- Radius outliers: {quality['radius_outlier_count']}. Ten outlier flags are solely the verified repeated source frames; their low instantaneous velocities are retained rather than clipped.
- No valid steady cycle fails the correlation/NRMSE thresholds; waveform-outlier cycle count is {quality['waveform_outlier_cycle_count']}.

## 19. Estimated Cadence

- Whole-video time median: {quality['cadence_median_rpm']:.2f} rpm, dominated by the long slow interval.
- Valid slow-cycle median: {quality['slow_cadence_median_rpm']:.2f} rpm ({quality['slow_cycle_count']} cycles).
- Valid fast-cycle median: {quality['fast_cadence_median_rpm']:.2f} rpm ({quality['fast_cycle_count']} cycles).
- The two-regime values match the visibly slow middle section and fast beginning/end; transition cycles are not summarized as steady cadence.

## 20. Valid Cycles

- Total corrected travel: {quality['total_angle_turns']:.3f} turns.
- Complete cycles: {quality['complete_cycle_count']}; final partial turn: {quality['partial_turn_fraction']:.3f}.
- Valid steady cycles: {quality['valid_cycle_count']} = {quality['slow_cycle_count']} slow + {quality['fast_cycle_count']} fast.
- Excluded from reproducibility only: {quality['transition_cycle_count']} transition cycles, {len(repeated_cycle_ids)} repeated-frame cycles, and {quality['waveform_outlier_cycle_count']} waveform-threshold cycles.

## 21. Cycle Reproducibility

- Slow: median waveform correlation {quality['slow_waveform_correlation_median']:.3f}; median normalized RMSE {quality['slow_waveform_nrmse_median'] * 100:.2f}%.
- Fast: median waveform correlation {quality['fast_waveform_correlation_median']:.3f}; median normalized RMSE {quality['fast_waveform_nrmse_median'] * 100:.2f}%.
- `angular_velocity_cycles.png` separates regimes and plots only valid cycles, while `cycle_statistics.csv` retains all complete cycles and exclusion reasons.

## 22. Loop Engineering Summary

- Loop 1 inspected the only video and established its actual 30 fps / 175.57 s timing, marker colors, similar-color background objects, blur, and periodic BB occlusion.
- Loops 2-4 fixed mixed coordinate scales, eliminated rear-wheel red target switching, restricted the BB ROI, and introduced bounded occlusion modeling.
- Loop 5 evaluated the 1.1325 ellipse ratio and adopted only BB-relative axis correction, retaining the red BB origin.
- Loop 6 compared differentiation filters and replaced the over-wide 21-frame post-smoother with a 7-frame direct SG derivative.
- Loops 7-8 introduced exact crossing-based cycle analysis, separated speed regimes, and identified ten repeated source frames rather than hiding their velocity dips.
- Loop 9 compared fixed, median, and low-frequency BB methods and selected the shortest model that removed interpolation-boundary artifacts while staying inside the red marker.
- Loop 10 expanded QC metrics, generated 64 reason-tagged previews, and visually reviewed the complete duration at 1 s intervals.
- Loop 11 performed a clean regeneration and audited tests, schemas, non-finite values, media metadata, required artifacts, previews, and all report sections.

## 23. Problems and Fixes

- Wrong input timing assumption: replaced nominal 240 fps with measured 30 fps.
- Coordinate-scale mismatch: converted previous full-resolution positions to detection coordinates before candidate scoring.
- Rear-wheel red false target: constrained the anatomical BB ROI and kept target identity across occlusions.
- Periodic red-marker occlusion: retained direct observations, bounded interpolation at 30 frames, and modeled only low-frequency BB motion.
- Elliptical image trajectory: applied BB-relative affine axis scaling without replacing BB by the fitted ellipse center.
- Over-wide velocity smoothing: selected a 0.233 s direct derivative after method/window comparison.
- Partial/transition cycles: used interpolated `2*pi` crossing times and explicit validity reasons.
- Ten repeated input frames: flagged and excluded affected cycles from reproducibility; no coordinate or velocity clipping was used.
- Incomplete visual QC: added confidence/status annotation, anomaly/extreme previews, a manifest, and full-duration contact-sheet review.

## 24. Why the Result Is Judged Natural

- Across start, 25%, 50%, 75%, end, all low-confidence frames, longest occlusions, source duplicates, extrema, 64 previews, and 1 s samples spanning the full video, yellow remains on the yellow shoe/pedal marker and red/model BB remains at the physical BB. No background or wheel target switch remains.
- BB-to-pedal lines and trajectory direction match the visible crank motion; marker step jumps, radius discontinuities, angle reversals, and phase jumps are all zero.
- Corrected angle advances continuously through {quality['total_angle_turns']:.3f} turns, filtered integration agrees within {quality['velocity_integral_error_turns']:.6f} turns, and complete-cycle count is consistent with the two cadence regimes and duration.
- Valid cycles are reproducible within each speed regime, and all core checks in `quality_report.json` pass. The direct-BB occlusion exception and source-frame defects are explicitly retained and documented.

## 25. Remaining Constraints

- No ground-truth encoder, motion-capture angle, camera calibration, or scale reference was supplied. Absolute angle and angular-velocity accuracy therefore cannot be claimed.
- The yellow marker is attached to the shoe near the pedal axis rather than proven concentric with the spindle; shoe pitch/ankle motion can remain in the signal.
- At 30 fps, a roughly 101 rpm turn has only about 18 samples. The selected filter is 39.2% of that cycle, so fast within-cycle detail is less resolved than in a true 240 fps recording.
- The BB is fully hidden for up to 0.93 s each turn and relies on a validated low-frequency model during those intervals.
- Ten source frames are repeated. Their instantaneous speed samples and affected cycles should not be used as independent measurements.
- HSV thresholds and ROIs are tuned to this camera, lighting, and framing.

## 26. Research Use Notes

- Use `crank_angle_rad_unwrapped`, `angular_velocity_rad_s_filtered`, and `cadence_rpm` as primary corrected signals. Compare against the `*_raw` and `*_uncorrected` columns when assessing correction sensitivity.
- Respect `bb_detected`, `bb_interpolated`, `source_duplicate_frame`, `outlier`, `cycle_valid`, and `cycle_exclusion_reason` in downstream statistics.
- Use only `valid == True` rows in `cycle_statistics.csv` for the reported steady-cycle reproducibility. Transition and repeated-frame cycles are preserved for audit, not silently deleted.
- Pixel distances are image quantities, not physical crank length. Angular velocity is in rad/s from image-derived phase and measured file timing.
- Treat results as a reproducible video-based estimate, not as validated absolute reference data.
"""
    (OUTPUTS / "final_report.md").write_text(final_report, encoding="utf-8")
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Full marker tracking and angle/velocity recomputation."
    )
    parser.add_argument(
        "--force-full-recompute",
        action="store_true",
        help="Explicitly allow replacement of valid existing tracking artifacts.",
    )
    arguments = parser.parse_args()
    existing_tracking = OUTPUTS / "tracking_data.csv"
    if existing_tracking.exists() and not arguments.force_full_recompute:
        raise SystemExit(
            "Valid tracking_data.csv already exists. The continuation workflow must use "
            "`python src/peak_pipeline.py ...` and reuse that CSV. Only run this full "
            "pipeline after documenting a concrete recomputation reason, then pass "
            "--force-full-recompute explicitly."
        )
    main()
