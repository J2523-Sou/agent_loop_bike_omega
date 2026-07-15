from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from peak_detection import PeakAnalysisResult


def select_tuning_segments(
    result: PeakAnalysisResult,
    fps: float,
    visualization_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Choose peak-centered excerpts spanning position and speed regimes."""
    df = result.frame_data
    events = result.events
    if events.empty:
        raise ValueError("Cannot select tuning segments without detected peak events.")
    final_frame = int(df["frame"].iloc[-1])
    anchors: List[Tuple[str, int]] = [
        ("start_fast", 0),
        ("video_25_percent", int(round(0.25 * final_frame))),
        ("video_50_percent", int(round(0.50 * final_frame))),
        ("video_75_percent", int(round(0.75 * final_frame))),
        ("end_fast", final_frame),
    ]
    selected: List[Tuple[str, pd.Series]] = []
    for label, anchor in anchors:
        anchor_cycle_id = int(df.loc[anchor, "cycle_id"])
        same_cycle = events[events["cycle_id"] == anchor_cycle_id]
        event_index = (
            same_cycle.index[0]
            if len(same_cycle)
            else (events["peak_frame"] - anchor).abs().idxmin()
        )
        selected.append((label, events.loc[event_index]))

    transition = events[events["cycle_regime"] == "transition"].sort_values(
        "peak_frame"
    )
    transition_labels = (
        "deceleration_fast_drop",
        "deceleration_slow_settling",
        "acceleration_to_fast",
    )
    for label, (_, event) in zip(transition_labels, transition.iterrows()):
        selected.append((label, event))

    pre_context = int(round(float(visualization_cfg["short_clip_pre_context_s"]) * fps))
    post_context = int(round(float(visualization_cfg["short_clip_post_context_s"]) * fps))
    rows: List[Dict[str, Any]] = []
    used_peak_frames: set[int] = set()
    for label, event in selected:
        peak_frame = int(event["peak_frame"])
        if peak_frame in used_peak_frames:
            continue
        used_peak_frames.add(peak_frame)
        start_frame = max(0, int(event["red_start_frame"]) - pre_context)
        end_frame = min(final_frame, peak_frame + post_context)
        rows.append(
            {
                "segment_id": len(rows) + 1,
                "label": label,
                "source_start_frame": start_frame,
                "source_end_frame": end_frame,
                "source_start_time_s": start_frame / fps,
                "source_end_time_s": end_frame / fps,
                "cycle_id": int(event["cycle_id"]),
                "cycle_regime": str(event["cycle_regime"]),
                "peak_frame": peak_frame,
                "peak_time_s": float(event["peak_time_s"]),
            }
        )
    return pd.DataFrame(rows)


def write_threshold_comparison_plot(
    baseline: PeakAnalysisResult,
    candidate: PeakAnalysisResult,
    segments: pd.DataFrame,
    output_path: Path,
    baseline_label: str,
    candidate_label: str,
) -> None:
    """Plot identical representative cycles before and after one threshold change."""
    cycle_ids = list(dict.fromkeys(segments["cycle_id"].astype(int).tolist()))
    fig, axes = plt.subplots(
        len(cycle_ids), 2, figsize=(16, max(4.0, 2.65 * len(cycle_ids))), squeeze=False
    )
    for row_index, cycle_id in enumerate(cycle_ids):
        for column_index, (result, label) in enumerate(
            ((baseline, baseline_label), (candidate, candidate_label))
        ):
            df = result.frame_data
            cycle = df[df["cycle_id"] == cycle_id]
            axis = axes[row_index, column_index]
            time_s = cycle["time_s"].to_numpy(float)
            omega = cycle["angular_velocity_rad_s_filtered"].to_numpy(float)
            axis.plot(time_s, omega, color="#2878B5", linewidth=1.25, label="omega")
            axis.plot(
                time_s,
                cycle["angular_velocity_baseline_rad_s"],
                color="#707070",
                linestyle="--",
                linewidth=1.0,
                label="baseline",
            )
            axis.plot(
                time_s,
                cycle["angular_velocity_peak_threshold_rad_s"],
                color="#E69F00",
                linestyle="--",
                linewidth=1.2,
                label="activation threshold",
            )
            red = cycle[cycle["angular_velocity_peak_red"]]
            axis.scatter(
                red["time_s"],
                red["angular_velocity_rad_s_filtered"],
                color="#D7191C",
                s=13,
                zorder=4,
                label="red rise/peak",
            )
            peaks = cycle[cycle["angular_velocity_peak"]]
            axis.scatter(
                peaks["time_s"],
                peaks["angular_velocity_rad_s_filtered"],
                color="#FF2020",
                edgecolor="black",
                linewidth=0.8,
                s=75,
                zorder=5,
                label="peak frame",
            )
            guard = cycle[cycle["angular_velocity_peak_duplicate_guard"]]
            seconds_per_frame = float(np.median(np.diff(df["time_s"])))
            for frame_id in guard["frame"]:
                axis.axvspan(
                    (float(frame_id) - 0.5) * seconds_per_frame,
                    (float(frame_id) + 0.5) * seconds_per_frame,
                    color="#F4A742",
                    alpha=0.08,
                )
            red_rate = float(cycle["angular_velocity_peak_red"].mean())
            regime = str(cycle["cycle_regime"].iloc[0])
            axis.set_title(
                f"cycle {cycle_id} ({regime}) | {label} | red={red_rate * 100:.1f}%"
            )
            axis.set_ylabel("omega (rad/s)")
            axis.grid(alpha=0.2)
            if row_index == len(cycle_ids) - 1:
                axis.set_xlabel("source time (s)")
            if row_index == 0 and column_index == 0:
                axis.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_peak_timeseries_plot(
    result: PeakAnalysisResult, output_path: Path
) -> None:
    """Create a peak-aware full-duration waveform and per-cycle red-rate plot."""
    df = result.frame_data
    cycle = result.cycle_metrics
    time_s = df["time_s"].to_numpy(float)
    omega = df["angular_velocity_rad_s_filtered"].to_numpy(float)
    baseline = df["angular_velocity_baseline_rad_s"].to_numpy(float)
    threshold = df["angular_velocity_peak_threshold_rad_s"].to_numpy(float)
    red = df["angular_velocity_peak_red"].to_numpy(bool)
    peaks = df["angular_velocity_peak"].to_numpy(bool)
    denominator = np.maximum(threshold - baseline, np.finfo(float).eps)
    normalized = (omega - baseline) / denominator

    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=False)
    axes[0].plot(time_s, omega, color="#2878B5", linewidth=0.9, label="filtered omega")
    axes[0].plot(time_s, baseline, color="#777777", linewidth=0.7, label="cycle baseline")
    axes[0].plot(time_s, threshold, color="#E69F00", linewidth=0.8, label="activation threshold")
    axes[0].scatter(time_s[red], omega[red], color="#D7191C", s=5, label="red rise/peak")
    axes[0].scatter(
        time_s[peaks], omega[peaks], color="#FF2020", edgecolor="black", s=24, label="peak"
    )
    axes[0].set_ylabel("omega (rad/s)")
    axes[0].set_title("Adaptive angular-velocity peak detection")
    axes[0].legend(loc="upper center", ncol=5, fontsize=8)
    axes[0].grid(alpha=0.18)

    axes[1].plot(time_s, normalized, color="#2878B5", linewidth=0.8)
    axes[1].axhline(0.0, color="#777777", linestyle="--", linewidth=0.8, label="baseline")
    axes[1].axhline(1.0, color="#E69F00", linestyle="--", linewidth=0.9, label="activation")
    axes[1].scatter(time_s[red], normalized[red], color="#D7191C", s=5)
    axes[1].set_ylabel("normalized above baseline")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylim(
        min(-1.0, float(np.percentile(normalized, 1))),
        max(2.0, float(np.percentile(normalized, 99))),
    )
    axes[1].grid(alpha=0.18)

    colors = cycle["regime"].map(
        {"slow": "#4C78A8", "fast": "#59A14F", "transition": "#F28E2B", "partial": "#999999"}
    ).fillna("#999999")
    axes[2].bar(
        cycle["cycle_id"],
        cycle["angular_velocity_red_peak_rate"] * 100.0,
        color=colors,
        width=0.82,
    )
    axes[2].axhline(50.0, color="#D7191C", linestyle="--", linewidth=1.0, label="50% rejection limit")
    axes[2].set_ylabel("red frames per cycle (%)")
    axes[2].set_xlabel("cycle id")
    axes[2].set_ylim(0, max(52.0, float(cycle["angular_velocity_red_peak_rate"].max() * 110.0)))
    axes[2].legend(loc="upper right")
    axes[2].grid(axis="y", alpha=0.18)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _put_text(
    image: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    scale: float,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _series_points(
    values: np.ndarray,
    frame_positions: np.ndarray,
    frame_start: int,
    frame_end: int,
    value_min: float,
    value_max: float,
    panel: Tuple[int, int, int, int],
) -> np.ndarray:
    x0, y0, x1, y1 = panel
    x = x0 + (frame_positions - frame_start) * (x1 - x0) / max(1, frame_end - frame_start)
    y = y1 - (values - value_min) * (y1 - y0) / max(
        np.finfo(float).eps, value_max - value_min
    )
    return np.column_stack((np.rint(x), np.rint(y))).astype(np.int32)


def _draw_history_panel(
    frame: np.ndarray,
    frame_id: int,
    df: pd.DataFrame,
    fps: float,
    visualization_cfg: Mapping[str, Any],
) -> None:
    height, width = frame.shape[:2]
    panel_outer = (int(width * 0.535), 18, width - 22, int(height * 0.29))
    ox0, oy0, ox1, oy1 = panel_outer
    cv2.rectangle(frame, (ox0, oy0), (ox1, oy1), (12, 12, 12), -1)
    current_red = bool(df.loc[frame_id, "angular_velocity_peak_red"])
    border = (30, 30, 245) if current_red else (220, 220, 220)
    cv2.rectangle(frame, (ox0, oy0), (ox1, oy1), border, 3 if current_red else 1)

    history_frames = int(round(float(visualization_cfg["history_window_s"]) * fps))
    future_frames = int(round(float(visualization_cfg["plot_lookahead_s"]) * fps))
    if int(df.loc[frame_id, "angular_velocity_peak_id"]) >= 0:
        future_frames = max(
            future_frames,
            int(
                math.ceil(
                    float(df.loc[frame_id, "angular_velocity_peak_lookahead_s"]) * fps
                )
            ),
        )
    source_start = max(0, frame_id - history_frames)
    source_end = min(len(df) - 1, frame_id + future_frames)
    positions = np.arange(source_start, source_end + 1, dtype=int)
    values = df.loc[positions, "angular_velocity_rad_s_filtered"].to_numpy(float)
    baseline = df.loc[positions, "angular_velocity_baseline_rad_s"].to_numpy(float)
    threshold = df.loc[positions, "angular_velocity_peak_threshold_rad_s"].to_numpy(float)
    all_values = np.r_[values, baseline, threshold]
    value_min = float(np.min(all_values))
    value_max = float(np.max(all_values))
    padding = max(0.08 * (value_max - value_min), 0.03)
    value_min -= padding
    value_max += padding
    plot_panel = (ox0 + 18, oy0 + 40, ox1 - 18, oy1 - 22)

    baseline_points = _series_points(
        baseline, positions, source_start, source_end, value_min, value_max, plot_panel
    )
    threshold_points = _series_points(
        threshold, positions, source_start, source_end, value_min, value_max, plot_panel
    )
    omega_points = _series_points(
        values, positions, source_start, source_end, value_min, value_max, plot_panel
    )
    cv2.polylines(frame, [baseline_points], False, (145, 145, 145), 1, cv2.LINE_AA)
    cv2.polylines(frame, [threshold_points], False, (0, 180, 255), 2, cv2.LINE_AA)

    history_mask = positions <= frame_id
    if int(history_mask.sum()) >= 2:
        cv2.polylines(
            frame, [omega_points[history_mask]], False, (255, 220, 110), 2, cv2.LINE_AA
        )
    future_mask = positions >= frame_id
    if int(future_mask.sum()) >= 2:
        cv2.polylines(
            frame, [omega_points[future_mask]], False, (105, 105, 105), 1, cv2.LINE_AA
        )
    red_mask = df.loc[positions, "angular_velocity_peak_red"].to_numpy(bool)
    red_edges = np.diff(np.r_[0, red_mask.astype(np.int8), 0])
    for start, end in zip(np.flatnonzero(red_edges == 1), np.flatnonzero(red_edges == -1)):
        if end - start == 1:
            cv2.circle(frame, tuple(omega_points[start]), 3, (20, 20, 245), -1, cv2.LINE_AA)
        else:
            cv2.polylines(
                frame,
                [omega_points[start:end]],
                False,
                (20, 20, 245),
                4,
                cv2.LINE_AA,
            )
    candidates = df.loc[positions, "angular_velocity_peak_candidate"].to_numpy(bool)
    for point in omega_points[candidates]:
        cv2.circle(frame, tuple(point), 3, (0, 180, 255), -1, cv2.LINE_AA)
    peaks = df.loc[positions, "angular_velocity_peak"].to_numpy(bool)
    for point in omega_points[peaks]:
        cv2.circle(frame, tuple(point), 7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, tuple(point), 4, (20, 20, 245), -1, cv2.LINE_AA)

    cursor_x = int(
        round(
            plot_panel[0]
            + (frame_id - source_start)
            * (plot_panel[2] - plot_panel[0])
            / max(1, source_end - source_start)
        )
    )
    cv2.line(
        frame,
        (cursor_x, plot_panel[1]),
        (cursor_x, plot_panel[3]),
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    current_point = _series_points(
        np.asarray([float(df.loc[frame_id, "angular_velocity_rad_s_filtered"])]),
        np.asarray([frame_id]),
        source_start,
        source_end,
        value_min,
        value_max,
        plot_panel,
    )[0]
    cv2.circle(
        frame,
        tuple(current_point),
        6,
        (20, 20, 245) if current_red else (255, 255, 255),
        -1,
        cv2.LINE_AA,
    )
    _put_text(
        frame,
        f"OMEGA HISTORY  past {float(visualization_cfg['history_window_s']):.1f}s + offline {future_frames / fps:.1f}s",
        (ox0 + 18, oy0 + 29),
        0.55,
        (235, 235, 235),
        1,
    )
    _put_text(
        frame,
        f"{value_min:.2f}",
        (plot_panel[0], plot_panel[3] - 3),
        0.38,
        (180, 180, 180),
        1,
    )
    _put_text(
        frame,
        f"{value_max:.2f} rad/s",
        (plot_panel[0], plot_panel[1] + 12),
        0.38,
        (180, 180, 180),
        1,
    )


def draw_peak_overlay_frame(
    frame: np.ndarray,
    frame_id: int,
    df: pd.DataFrame,
    fps: float,
    past_pedal: List[Tuple[int, int]],
    visualization_cfg: Mapping[str, Any],
    segment_label: Optional[str] = None,
) -> np.ndarray:
    """Draw marker geometry, adaptive thresholds, history, and red peak state."""
    row = df.loc[frame_id]
    height, width = frame.shape[:2]
    bb = (int(round(row["bb_x_px"])), int(round(row["bb_y_px"])))
    pedal = (int(round(row["pedal_x_px"])), int(round(row["pedal_y_px"])))
    past_pedal.append(pedal)
    max_trail = int(round(float(visualization_cfg["trajectory_history_s"]) * fps))
    if len(past_pedal) > max_trail:
        del past_pedal[:-max_trail]
    for first, second in zip(past_pedal[:-1], past_pedal[1:]):
        cv2.line(frame, first, second, (40, 175, 55), 2, cv2.LINE_AA)
    cv2.line(frame, bb, pedal, (255, 235, 70), 3, cv2.LINE_AA)
    cv2.circle(frame, bb, 12, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(frame, bb, 8, (220, 0, 220), -1, cv2.LINE_AA)
    cv2.circle(frame, pedal, 12, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.circle(frame, pedal, 8, (0, 255, 255), -1, cv2.LINE_AA)
    _put_text(frame, "BB", (bb[0] + 14, bb[1] - 12), 0.52, (255, 120, 255), 1)
    _put_text(frame, "PEDAL", (pedal[0] + 14, pedal[1] - 12), 0.52, (0, 255, 255), 1)

    _draw_history_panel(frame, frame_id, df, fps, visualization_cfg)
    is_rising = bool(row["angular_velocity_peak_rising"])
    is_peak = bool(row["angular_velocity_peak"])
    is_red = bool(row["angular_velocity_peak_red"])
    panel_width = int(width * 0.515)
    cv2.rectangle(frame, (18, 18), (panel_width, int(height * 0.29)), (8, 8, 8), -1)
    cv2.rectangle(
        frame,
        (18, 18),
        (panel_width, int(height * 0.29)),
        (20, 20, 245) if is_red else (200, 200, 200),
        4 if is_red else 1,
    )
    omega_color = (20, 20, 245) if is_red else (255, 235, 150)
    state = "PEAK" if is_peak else ("RISING TO PEAK" if is_rising else "NORMAL")
    _put_text(
        frame,
        f"{state}  frame {int(row['frame'])}  t={float(row['time_s']):.3f}s",
        (38, 54),
        0.78,
        omega_color,
        2,
    )
    _put_text(
        frame,
        f"omega={float(row['angular_velocity_rad_s_filtered']):.3f} rad/s   cadence={float(row['cadence_rpm']):.1f} rpm   angle={float(row['crank_angle_deg_wrapped']):.1f} deg",
        (38, 91),
        0.63,
        omega_color,
        2,
    )
    _put_text(
        frame,
        f"baseline={float(row['angular_velocity_baseline_rad_s']):.3f}   activate={float(row['angular_velocity_peak_threshold_rad_s']):.3f}   release={float(row['angular_velocity_peak_release_threshold_rad_s']):.3f} rad/s",
        (38, 126),
        0.58,
        (205, 205, 205),
        1,
    )
    current_peak_id = int(row["angular_velocity_peak_id"])
    if current_peak_id >= 0:
        peak_line = (
            f"peak #{current_peak_id} at {float(row['angular_velocity_peak_time_s']):.3f}s   "
            f"prominence={float(row['angular_velocity_peak_event_prominence_rad_s']):.3f} rad/s   "
            f"lookahead-to-peak={float(row['angular_velocity_peak_lookahead_s']):.3f}s"
        )
    else:
        previous = df.loc[:frame_id]
        previous = previous[previous["angular_velocity_peak"]]
        if len(previous):
            latest = previous.iloc[-1]
            peak_line = (
                f"last peak #{int(latest['angular_velocity_peak_id'])} at "
                f"{float(latest['time_s']):.3f}s"
            )
        else:
            peak_line = "last peak: none"
    _put_text(frame, peak_line, (38, 161), 0.56, omega_color if is_red else (225, 225, 225), 1)
    _put_text(
        frame,
        f"cycle {int(row['cycle_id'])} {row['cycle_regime']}  "
        f"BB={'direct' if bool(row['bb_detected']) else 'occluded/model'} "
        f"conf={float(row['bb_confidence']):.2f}  "
        f"pedal={'direct' if bool(row['pedal_detected']) else 'interpolated'} "
        f"conf={float(row['pedal_confidence']):.2f}",
        (38, 196),
        0.49,
        (225, 225, 225),
        1,
    )
    warning_y = 231
    if bool(row["angular_velocity_peak_duplicate_guard"]):
        _put_text(
            frame,
            "REPEATED-SOURCE SG SUPPORT: peak/red state suppressed",
            (38, warning_y),
            0.58,
            (0, 190, 255),
            2,
        )
    elif bool(row["outlier"]):
        _put_text(frame, "OUTLIER", (38, warning_y), 0.62, (0, 190, 255), 2)
    if segment_label:
        _put_text(
            frame,
            f"SHORT-SECTION CHECK: {segment_label}",
            (38, height - 28),
            0.68,
            (255, 255, 255),
            2,
        )
    if is_peak:
        banner_start = (int(width * 0.37), int(height * 0.34))
        banner_end = (int(width * 0.63), int(height * 0.43))
        cv2.rectangle(frame, banner_start, banner_end, (8, 8, 8), -1)
        cv2.rectangle(frame, banner_start, banner_end, (0, 230, 255), 5)
        _put_text(
            frame,
            f"PEAK #{current_peak_id}  {float(row['time_s']):.3f}s",
            (banner_start[0] + 22, banner_start[1] + 62),
            1.08,
            (20, 20, 245),
            3,
        )
    return frame


def render_peak_overlay(
    video_path: Path,
    result: PeakAnalysisResult,
    output_path: Path,
    fps: float,
    width: int,
    height: int,
    visualization_cfg: Mapping[str, Any],
    segments: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Render either the full source or concatenated short validation excerpts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for peak overlay: {video_path}")
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open peak overlay writer: {output_path}")

    if segments is None:
        ranges = [("full_video", 0, len(result.frame_data) - 1)]
    else:
        ranges = [
            (
                str(row["label"]),
                int(row["source_start_frame"]),
                int(row["source_end_frame"]),
            )
            for _, row in segments.iterrows()
        ]
    frames_written = 0
    for label, start, end in ranges:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        past_pedal: List[Tuple[int, int]] = []
        for frame_id in range(start, end + 1):
            ok, frame = cap.read()
            if not ok:
                writer.release()
                cap.release()
                raise RuntimeError(f"Video read failed at source frame {frame_id}.")
            draw_peak_overlay_frame(
                frame,
                frame_id,
                result.frame_data,
                fps,
                past_pedal,
                visualization_cfg,
                None if segments is None else label,
            )
            writer.write(frame)
            frames_written += 1
    writer.release()
    cap.release()
    return {
        "frames": frames_written,
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "duration_s": float(frames_written / fps),
        "source_ranges": [
            {"label": label, "start_frame": start, "end_frame": end}
            for label, start, end in ranges
        ],
    }
