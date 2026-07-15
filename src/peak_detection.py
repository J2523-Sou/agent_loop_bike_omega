from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences


REQUIRED_INPUT_COLUMNS: Tuple[str, ...] = (
    "frame",
    "time_s",
    "crank_angle_rad_unwrapped",
    "crank_angle_deg_wrapped",
    "angular_velocity_rad_s_filtered",
    "cadence_rpm",
    "cycle_id",
    "cycle_complete",
    "cycle_regime",
    "cycle_valid",
    "source_duplicate_frame",
    "outlier",
)

PEAK_COLUMNS: Tuple[str, ...] = (
    "angular_velocity_baseline_rad_s",
    "angular_velocity_peak_threshold_rad_s",
    "angular_velocity_peak_release_threshold_rad_s",
    "angular_velocity_peak_candidate",
    "angular_velocity_peak_rising",
    "angular_velocity_peak",
    "angular_velocity_peak_red",
    "angular_velocity_peak_id",
    "angular_velocity_peak_time_s",
    "angular_velocity_peak_prominence_rad_s",
    "angular_velocity_peak_normalized_prominence",
    "angular_velocity_peak_event_prominence_rad_s",
    "angular_velocity_peak_event_normalized_prominence",
    "angular_velocity_peak_lookahead_s",
    "angular_velocity_peak_duplicate_guard",
)

PEAK_CYCLE_COLUMNS: Tuple[str, ...] = (
    "angular_velocity_peak_candidate_count",
    "angular_velocity_peak_count",
    "angular_velocity_main_peak_detected",
    "angular_velocity_peak_frame",
    "angular_velocity_peak_time_s",
    "angular_velocity_peak_value_rad_s",
    "angular_velocity_peak_prominence_rad_s",
    "angular_velocity_peak_normalized_prominence",
    "angular_velocity_red_peak_frames",
    "angular_velocity_red_peak_rate",
    "angular_velocity_red_peak_duration_s",
    "angular_velocity_red_peak_longest_run_s",
    "angular_velocity_peak_local_max_error_frames",
    "angular_velocity_peak_near_source_duplicate",
    "angular_velocity_peak_confirmation_lookahead_s",
    "angular_velocity_peak_prominence_lookahead_s",
    "angular_velocity_red_onset_confirmation_lookahead_s",
    "angular_velocity_red_max_consecutive_decrease_frames",
    "angular_velocity_red_max_consecutive_decrease_s",
)


@dataclass(frozen=True)
class PeakAnalysisResult:
    """Peak-enriched frame data and its event/cycle summaries."""

    frame_data: pd.DataFrame
    events: pd.DataFrame
    cycle_metrics: pd.DataFrame
    metrics: Dict[str, Any]


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Required peak-analysis columns are missing: {missing}")


def strip_peak_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return the pre-peak columns, retaining their original order and values."""
    peak_names = set(PEAK_COLUMNS)
    return df.loc[:, [column for column in df.columns if column not in peak_names]].copy()


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Create a stable semantic fingerprint for the existing non-peak data."""
    base = strip_peak_columns(df)
    digest = hashlib.sha256()
    digest.update("\x1f".join(base.columns).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(base, index=True).to_numpy(np.uint64).tobytes())
    return digest.hexdigest()


def _validate_parameters(cfg: Mapping[str, Any]) -> None:
    quantile_names = (
        "baseline_quantile",
        "activation_quantile",
        "prominence_scale_quantile_low",
        "prominence_scale_quantile_high",
    )
    for name in quantile_names:
        value = float(cfg[name])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1; got {value}.")
    if float(cfg["activation_quantile"]) < float(cfg["baseline_quantile"]):
        raise ValueError("activation_quantile must not be below baseline_quantile.")
    if float(cfg["prominence_scale_quantile_high"]) <= float(
        cfg["prominence_scale_quantile_low"]
    ):
        raise ValueError("Prominence scale quantiles are reversed or equal.")
    for name in (
        "min_prominence_normalized",
        "prominence_window_cycle_fraction",
        "min_peak_distance_cycle_fraction",
        "duplicate_guard_s",
        "sustained_decrease_reset_s",
    ):
        if float(cfg[name]) < 0.0:
            raise ValueError(f"{name} must be non-negative.")
    release_ratio = float(cfg["hysteresis_release_ratio"])
    if not 0.0 <= release_ratio < 1.0:
        raise ValueError("hysteresis_release_ratio must be in [0, 1).")


def build_duplicate_guard(
    duplicate_frames: Sequence[bool], fps: float, guard_s: float
) -> np.ndarray:
    """Mask the SG support around verified repeated source frames.

    This mask changes peak eligibility and display state only. It never changes the
    stored angular-velocity values.
    """
    duplicate = np.asarray(duplicate_frames, dtype=bool)
    guard = np.zeros(len(duplicate), dtype=bool)
    radius_frames = int(round(float(guard_s) * float(fps)))
    for frame_id in np.flatnonzero(duplicate):
        start = max(0, int(frame_id) - radius_frames)
        end = min(len(guard), int(frame_id) + radius_frames + 1)
        guard[start:end] = True
    return guard


def _odd_window(cycle_samples: int, fraction: float) -> int:
    window = max(3, int(round(cycle_samples * fraction)))
    if window % 2 == 0:
        window += 1
    return window


def _run_lengths(mask: Sequence[bool]) -> np.ndarray:
    values = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[0, values.astype(np.int8), 0])
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return (ends - starts).astype(int)


def _max_consecutive_decreases_within_mask(
    values: Sequence[float], mask: Sequence[bool]
) -> int:
    """Count decreases only inside contiguous True runs of a display mask."""
    value_array = np.asarray(values, dtype=float)
    mask_array = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[0, mask_array.astype(np.int8), 0])
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    longest = 0
    for start, end in zip(starts, ends):
        if end - start < 2:
            continue
        decreases = np.diff(value_array[start:end]) < 0.0
        longest = max(longest, int(_run_lengths(decreases).max(initial=0)))
    return longest


def _candidate_nms(
    candidate_positions: np.ndarray,
    candidate_prominences: np.ndarray,
    omega: np.ndarray,
    cycle_samples: int,
    min_distance_fraction: float,
) -> List[int]:
    """Keep strongest candidates separated by a dimensionless cycle fraction."""
    if len(candidate_positions) == 0:
        return []
    order = sorted(
        range(len(candidate_positions)),
        key=lambda index: (
            float(omega[int(candidate_positions[index])]),
            float(candidate_prominences[index]),
            -int(candidate_positions[index]),
        ),
        reverse=True,
    )
    chosen: List[int] = []
    min_distance = float(min_distance_fraction) * int(cycle_samples)
    for candidate_index in order:
        position = int(candidate_positions[candidate_index])
        if all(
            abs(position - int(candidate_positions[kept_index])) >= min_distance
            for kept_index in chosen
        ):
            chosen.append(candidate_index)
    return chosen


def analyze_angular_velocity_peaks(
    frame_data: pd.DataFrame,
    peak_cfg: Mapping[str, Any],
    fps: float,
) -> PeakAnalysisResult:
    """Detect cycle-adaptive angular-velocity peaks without recomputing motion.

    A cycle quantile supplies the baseline and activation threshold. Local maxima
    must also pass normalized prominence and cycle-fraction spacing. The red state
    begins at the activation crossing after the last release-threshold/duplicate
    guard reset and ends exactly at the selected local maximum.
    """
    _require_columns(frame_data, REQUIRED_INPUT_COLUMNS)
    _validate_parameters(peak_cfg)
    if fps <= 0:
        raise ValueError(f"fps must be positive; got {fps}.")

    df = strip_peak_columns(frame_data)
    if len(df) < 3:
        raise ValueError("At least three frames are required for peak detection.")
    omega = df["angular_velocity_rad_s_filtered"].to_numpy(float)
    if not np.isfinite(omega).all():
        raise ValueError("angular_velocity_rad_s_filtered contains NaN or Inf.")

    n_frames = len(df)
    baseline = np.full(n_frames, np.nan, dtype=float)
    threshold = np.full(n_frames, np.nan, dtype=float)
    release_threshold = np.full(n_frames, np.nan, dtype=float)
    peak_candidate = np.zeros(n_frames, dtype=bool)
    peak_rising = np.zeros(n_frames, dtype=bool)
    peak_point = np.zeros(n_frames, dtype=bool)
    peak_red = np.zeros(n_frames, dtype=bool)
    peak_id = np.full(n_frames, -1, dtype=int)
    peak_time = np.full(n_frames, np.nan, dtype=float)
    candidate_prominence = np.zeros(n_frames, dtype=float)
    candidate_normalized_prominence = np.zeros(n_frames, dtype=float)
    event_prominence = np.zeros(n_frames, dtype=float)
    event_normalized_prominence = np.zeros(n_frames, dtype=float)
    peak_lookahead_s = np.zeros(n_frames, dtype=float)

    duplicate_guard = build_duplicate_guard(
        df["source_duplicate_frame"].to_numpy(bool),
        fps,
        float(peak_cfg["duplicate_guard_s"]),
    )
    all_local_maxima, _ = find_peaks(omega)
    raw_events: List[Dict[str, Any]] = []

    baseline_q = float(peak_cfg["baseline_quantile"])
    activation_q = float(peak_cfg["activation_quantile"])
    scale_q_low = float(peak_cfg["prominence_scale_quantile_low"])
    scale_q_high = float(peak_cfg["prominence_scale_quantile_high"])
    min_prominence = float(peak_cfg["min_prominence_normalized"])
    prominence_window_fraction = float(peak_cfg["prominence_window_cycle_fraction"])
    min_distance_fraction = float(peak_cfg["min_peak_distance_cycle_fraction"])
    release_ratio = float(peak_cfg["hysteresis_release_ratio"])
    sustained_decrease_reset_s = float(peak_cfg["sustained_decrease_reset_s"])
    sustained_decrease_steps = (
        max(1, int(math.ceil(sustained_decrease_reset_s * fps - 1e-12)))
        if sustained_decrease_reset_s > 0.0
        else 0
    )

    for cycle_id, group in df.groupby("cycle_id", sort=True):
        group_positions = group.index.to_numpy(int)
        if not np.array_equal(group_positions, np.arange(group_positions[0], group_positions[-1] + 1)):
            raise ValueError(f"cycle_id {cycle_id} is not contiguous in tracking_data.csv.")
        clean_positions = group_positions[~duplicate_guard[group_positions]]
        if len(clean_positions) < 3:
            raise ValueError(
                f"cycle_id {cycle_id} has fewer than three unguarded samples; "
                "adaptive peak thresholds cannot be estimated safely."
            )
        clean_omega = omega[clean_positions]
        cycle_baseline = float(np.quantile(clean_omega, baseline_q))
        cycle_threshold = float(np.quantile(clean_omega, activation_q))
        cycle_release = cycle_baseline + release_ratio * (
            cycle_threshold - cycle_baseline
        )
        scale = float(
            np.quantile(clean_omega, scale_q_high)
            - np.quantile(clean_omega, scale_q_low)
        )
        scale = max(scale, np.finfo(float).eps)
        baseline[group_positions] = cycle_baseline
        threshold[group_positions] = cycle_threshold
        release_threshold[group_positions] = cycle_release

        if not bool(group["cycle_complete"].iloc[0]):
            continue

        in_cycle = (all_local_maxima >= group_positions[0]) & (
            all_local_maxima <= group_positions[-1]
        )
        local_positions = all_local_maxima[in_cycle]
        if len(local_positions) == 0:
            continue
        prominence_window = _odd_window(len(group_positions), prominence_window_fraction)
        prominences, left_bases, right_bases = peak_prominences(
            omega, local_positions, wlen=prominence_window
        )
        normalized = prominences / scale
        eligible = (
            (omega[local_positions] >= cycle_threshold)
            & (normalized >= min_prominence)
            & (~duplicate_guard[local_positions])
            & (~df.loc[local_positions, "outlier"].to_numpy(bool))
        )
        eligible_indices = np.flatnonzero(eligible)
        kept_relative = _candidate_nms(
            local_positions[eligible_indices],
            prominences[eligible_indices],
            omega,
            len(group_positions),
            min_distance_fraction,
        )
        kept_indices = eligible_indices[np.asarray(kept_relative, dtype=int)]
        for local_index in kept_indices:
            position = int(local_positions[local_index])
            peak_candidate[position] = True
            candidate_prominence[position] = float(prominences[local_index])
            candidate_normalized_prominence[position] = float(normalized[local_index])

        if len(kept_indices) == 0:
            continue
        selected_local_index = max(
            (int(index) for index in kept_indices),
            key=lambda index: (
                float(omega[int(local_positions[index])]),
                float(prominences[index]),
                -int(local_positions[index]),
            ),
        )
        position = int(local_positions[selected_local_index])
        left_base = max(int(group_positions[0]), int(left_bases[selected_local_index]))
        search_positions = np.arange(left_base, position + 1, dtype=int)
        reset = (
            (omega[search_positions] < cycle_release)
            | duplicate_guard[search_positions]
            | df.loc[search_positions, "outlier"].to_numpy(bool)
        )
        reset_positions = np.flatnonzero(reset)
        start = left_base + (int(reset_positions[-1]) + 1 if len(reset_positions) else 0)
        activation_positions = np.flatnonzero(
            (omega[start : position + 1] >= cycle_threshold)
            & (~duplicate_guard[start : position + 1])
            & (~df.loc[start:position, "outlier"].to_numpy(bool))
        )
        if len(activation_positions):
            start += int(activation_positions[0])
        else:
            start = position
        if sustained_decrease_steps:
            decrease = np.diff(omega[start : position + 1]) < 0.0
            decrease_edges = np.diff(np.r_[0, decrease.astype(np.int8), 0])
            decrease_starts = np.flatnonzero(decrease_edges == 1)
            decrease_ends = np.flatnonzero(decrease_edges == -1)
            sustained_ends = [
                int(end)
                for decrease_start, end in zip(decrease_starts, decrease_ends)
                if int(end - decrease_start) >= sustained_decrease_steps
            ]
            if sustained_ends:
                start += sustained_ends[-1]
                activation_positions = np.flatnonzero(
                    (omega[start : position + 1] >= cycle_threshold)
                    & (~duplicate_guard[start : position + 1])
                    & (~df.loc[start:position, "outlier"].to_numpy(bool))
                )
                if len(activation_positions):
                    start += int(activation_positions[0])
                else:
                    start = position
        confirmation_frame = max(
            int(group_positions[-1]), int(right_bases[selected_local_index])
        )
        raw_events.append(
            {
                "cycle_id": int(cycle_id),
                "cycle_regime": str(group["cycle_regime"].iloc[0]),
                "cycle_valid": bool(group["cycle_valid"].iloc[0]),
                "cycle_start_frame": int(group_positions[0]),
                "cycle_end_frame_inclusive": int(group_positions[-1]),
                "cycle_sample_count": int(len(group_positions)),
                "red_start_frame": int(start),
                "peak_frame": position,
                "peak_time_s": float(df.loc[position, "time_s"]),
                "peak_value_rad_s": float(omega[position]),
                "baseline_rad_s": cycle_baseline,
                "threshold_rad_s": cycle_threshold,
                "release_threshold_rad_s": cycle_release,
                "prominence_rad_s": float(prominences[selected_local_index]),
                "normalized_prominence": float(normalized[selected_local_index]),
                "prominence_left_base_frame": int(left_bases[selected_local_index]),
                "prominence_right_base_frame": int(right_bases[selected_local_index]),
                "cycle_completion_lookahead_frames": int(
                    group_positions[-1] - position
                ),
                "cycle_completion_lookahead_s": float(
                    (group_positions[-1] - position) / fps
                ),
                "confirmation_frame": confirmation_frame,
                "confirmation_lookahead_frames": int(
                    confirmation_frame - position
                ),
                "confirmation_lookahead_s": float(
                    (confirmation_frame - position) / fps
                ),
                "prominence_lookahead_frames": int(
                    max(1, int(right_bases[selected_local_index]) - position)
                ),
                "prominence_lookahead_s": float(
                    max(1, int(right_bases[selected_local_index]) - position) / fps
                ),
                "red_onset_confirmation_lookahead_frames": int(
                    confirmation_frame - start
                ),
                "red_onset_confirmation_lookahead_s": float(
                    (confirmation_frame - start) / fps
                ),
            }
        )

    raw_events.sort(key=lambda event: int(event["peak_frame"]))
    for event_number, event in enumerate(raw_events, start=1):
        start = int(event["red_start_frame"])
        position = int(event["peak_frame"])
        event["peak_id"] = event_number
        eligible_red = np.arange(start, position + 1, dtype=int)
        eligible_red = eligible_red[
            (~duplicate_guard[eligible_red])
            & (~df.loc[eligible_red, "outlier"].to_numpy(bool))
        ]
        rising_positions = eligible_red[eligible_red < position]
        peak_rising[rising_positions] = True
        peak_point[position] = True
        peak_red[eligible_red] = True
        peak_id[eligible_red] = event_number
        peak_time[eligible_red] = float(event["peak_time_s"])
        event_prominence[eligible_red] = float(event["prominence_rad_s"])
        event_normalized_prominence[eligible_red] = float(
            event["normalized_prominence"]
        )
        peak_lookahead_s[eligible_red] = np.maximum(
            0.0,
            float(event["peak_time_s"])
            - df.loc[eligible_red, "time_s"].to_numpy(float),
        )

    df["angular_velocity_baseline_rad_s"] = baseline
    df["angular_velocity_peak_threshold_rad_s"] = threshold
    df["angular_velocity_peak_release_threshold_rad_s"] = release_threshold
    df["angular_velocity_peak_candidate"] = peak_candidate
    df["angular_velocity_peak_rising"] = peak_rising
    df["angular_velocity_peak"] = peak_point
    df["angular_velocity_peak_red"] = peak_red
    df["angular_velocity_peak_id"] = peak_id
    df["angular_velocity_peak_time_s"] = peak_time
    df["angular_velocity_peak_prominence_rad_s"] = candidate_prominence
    df["angular_velocity_peak_normalized_prominence"] = candidate_normalized_prominence
    df["angular_velocity_peak_event_prominence_rad_s"] = event_prominence
    df["angular_velocity_peak_event_normalized_prominence"] = event_normalized_prominence
    df["angular_velocity_peak_lookahead_s"] = peak_lookahead_s
    df["angular_velocity_peak_duplicate_guard"] = duplicate_guard

    events = pd.DataFrame(raw_events)
    cycle_metrics, metrics = summarize_peak_metrics(df, events, peak_cfg, fps)
    return PeakAnalysisResult(df, events, cycle_metrics, metrics)


def _regime_metrics(
    df: pd.DataFrame, cycle_metrics: pd.DataFrame, regime: str, fps: float
) -> Dict[str, Any]:
    if regime == "overall":
        frame_part = df
        cycle_part = cycle_metrics[cycle_metrics["complete"]]
    else:
        frame_part = df[df["cycle_regime"] == regime]
        cycle_part = cycle_metrics[
            cycle_metrics["complete"] & (cycle_metrics["regime"] == regime)
        ]
    run_parts = [
        _run_lengths(group["angular_velocity_peak_red"].to_numpy(bool))
        for _, group in frame_part.groupby("cycle_id", sort=True)
    ]
    nonempty_run_parts = [part for part in run_parts if len(part)]
    lengths = (
        np.concatenate(nonempty_run_parts)
        if nonempty_run_parts
        else np.asarray([], dtype=int)
    )
    peak_counts = cycle_part["angular_velocity_peak_count"]
    return {
        "valid_analysis_frames": int(len(frame_part)),
        "peak_count": int(frame_part["angular_velocity_peak"].sum()),
        "complete_cycle_count": int(len(cycle_part)),
        "peaks_per_complete_cycle": (
            float(peak_counts.sum() / len(cycle_part)) if len(cycle_part) else None
        ),
        "cycles_with_no_peak": int((peak_counts == 0).sum()),
        "cycles_with_multiple_peaks": int((peak_counts > 1).sum()),
        "red_peak_frames": int(frame_part["angular_velocity_peak_red"].sum()),
        "red_peak_rate": (
            float(frame_part["angular_velocity_peak_red"].mean())
            if len(frame_part)
            else None
        ),
        "red_run_count": int(len(lengths)),
        "red_run_duration_s_mean": float(np.mean(lengths) / fps) if len(lengths) else 0.0,
        "red_run_duration_s_median": float(np.median(lengths) / fps) if len(lengths) else 0.0,
        "red_run_duration_s_p95": float(np.percentile(lengths, 95) / fps) if len(lengths) else 0.0,
        "red_run_duration_s_max": float(np.max(lengths) / fps) if len(lengths) else 0.0,
        "cycle_red_rate_median": (
            float(cycle_part["angular_velocity_red_peak_rate"].median())
            if len(cycle_part)
            else None
        ),
        "cycle_red_rate_max": (
            float(cycle_part["angular_velocity_red_peak_rate"].max())
            if len(cycle_part)
            else None
        ),
    }


def summarize_peak_metrics(
    df: pd.DataFrame,
    events: pd.DataFrame,
    peak_cfg: Mapping[str, Any],
    fps: float,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Calculate overall, regime, and per-cycle peak/red-display metrics."""
    sustained_decrease_reset_s = float(peak_cfg["sustained_decrease_reset_s"])
    sustained_decrease_steps = (
        max(1, int(math.ceil(sustained_decrease_reset_s * fps - 1e-12)))
        if sustained_decrease_reset_s > 0.0
        else 0
    )
    rows: List[Dict[str, Any]] = []
    event_by_cycle: Dict[int, pd.DataFrame] = {
        int(cycle_id): group.copy()
        for cycle_id, group in events.groupby("cycle_id", sort=True)
    } if len(events) else {}
    for cycle_id, group in df.groupby("cycle_id", sort=True):
        group_positions = group.index.to_numpy(int)
        event_part = event_by_cycle.get(int(cycle_id), pd.DataFrame())
        peak_positions = group_positions[group["angular_velocity_peak"].to_numpy(bool)]
        red_lengths = _run_lengths(group["angular_velocity_peak_red"].to_numpy(bool))
        if len(peak_positions):
            primary = int(peak_positions[0])
            primary_row = df.loc[primary]
            left = max(0, primary - 1)
            right = min(len(df) - 1, primary + 1)
            local_window = df.loc[left:right, "angular_velocity_rad_s_filtered"].to_numpy(float)
            local_error = 0 if float(primary_row["angular_velocity_rad_s_filtered"]) >= float(np.max(local_window)) else 1
            near_duplicate = bool(
                primary_row["angular_velocity_peak_duplicate_guard"]
            )
            prominence = float(primary_row["angular_velocity_peak_event_prominence_rad_s"])
            normalized_prominence = float(
                primary_row["angular_velocity_peak_event_normalized_prominence"]
            )
        else:
            primary = -1
            primary_row = None
            local_error = -1
            near_duplicate = False
            prominence = math.nan
            normalized_prominence = math.nan
        max_consecutive_decrease = _max_consecutive_decreases_within_mask(
            group["angular_velocity_rad_s_filtered"].to_numpy(float),
            group["angular_velocity_peak_red"].to_numpy(bool),
        )
        rows.append(
            {
                "cycle_id": int(cycle_id),
                "regime": str(group["cycle_regime"].iloc[0]),
                "complete": bool(group["cycle_complete"].iloc[0]),
                "reproducibility_valid": bool(group["cycle_valid"].iloc[0]),
                "source_duplicate_present": bool(group["source_duplicate_frame"].any()),
                "sample_count": int(len(group)),
                "angular_velocity_peak_candidate_count": int(
                    group["angular_velocity_peak_candidate"].sum()
                ),
                "angular_velocity_peak_count": int(
                    group["angular_velocity_peak"].sum()
                ),
                "angular_velocity_main_peak_detected": bool(len(peak_positions) == 1),
                "angular_velocity_peak_frame": primary,
                "angular_velocity_peak_time_s": (
                    float(primary_row["time_s"]) if primary_row is not None else math.nan
                ),
                "angular_velocity_peak_value_rad_s": (
                    float(primary_row["angular_velocity_rad_s_filtered"])
                    if primary_row is not None
                    else math.nan
                ),
                "angular_velocity_peak_prominence_rad_s": prominence,
                "angular_velocity_peak_normalized_prominence": normalized_prominence,
                "angular_velocity_red_peak_frames": int(
                    group["angular_velocity_peak_red"].sum()
                ),
                "angular_velocity_red_peak_rate": float(
                    group["angular_velocity_peak_red"].mean()
                ),
                "angular_velocity_red_peak_duration_s": float(
                    group["angular_velocity_peak_red"].sum() / fps
                ),
                "angular_velocity_red_peak_longest_run_s": (
                    float(np.max(red_lengths) / fps) if len(red_lengths) else 0.0
                ),
                "angular_velocity_peak_local_max_error_frames": local_error,
                "angular_velocity_peak_near_source_duplicate": near_duplicate,
                "angular_velocity_peak_confirmation_lookahead_s": (
                    float(event_part["confirmation_lookahead_s"].iloc[0])
                    if len(event_part)
                    else math.nan
                ),
                "angular_velocity_peak_prominence_lookahead_s": (
                    float(event_part["prominence_lookahead_s"].iloc[0])
                    if len(event_part)
                    else math.nan
                ),
                "angular_velocity_red_onset_confirmation_lookahead_s": (
                    float(event_part["red_onset_confirmation_lookahead_s"].iloc[0])
                    if len(event_part)
                    else math.nan
                ),
                "angular_velocity_red_max_consecutive_decrease_frames": max_consecutive_decrease,
                "angular_velocity_red_max_consecutive_decrease_s": float(
                    max_consecutive_decrease / fps
                ),
            }
        )
    cycle_metrics = pd.DataFrame(rows)

    complete = cycle_metrics[cycle_metrics["complete"]]
    steady = complete[complete["regime"].isin(["slow", "fast"])]
    valid_steady = steady[steady["reproducibility_valid"]]
    selected_frames = np.flatnonzero(df["angular_velocity_peak"].to_numpy(bool))
    separation_fractions: List[float] = []
    for previous, current in zip(selected_frames[:-1], selected_frames[1:]):
        previous_cycle = int(df.loc[previous, "cycle_id"])
        current_cycle = int(df.loc[current, "cycle_id"])
        previous_samples = int(
            cycle_metrics.loc[cycle_metrics["cycle_id"] == previous_cycle, "sample_count"].iloc[0]
        )
        current_samples = int(
            cycle_metrics.loc[cycle_metrics["cycle_id"] == current_cycle, "sample_count"].iloc[0]
        )
        separation_fractions.append(
            float((current - previous) / min(previous_samples, current_samples))
        )
    lookahead_values = complete[
        "angular_velocity_peak_confirmation_lookahead_s"
    ].dropna().to_numpy(float)
    prominence_lookahead_values = complete[
        "angular_velocity_peak_prominence_lookahead_s"
    ].dropna().to_numpy(float)
    onset_lookahead_values = complete[
        "angular_velocity_red_onset_confirmation_lookahead_s"
    ].dropna().to_numpy(float)
    red_mask = df["angular_velocity_peak_red"].to_numpy(bool)
    red_baseline_violations = int(
        np.sum(
            red_mask
            & (
                df["angular_velocity_rad_s_filtered"].to_numpy(float)
                <= df["angular_velocity_baseline_rad_s"].to_numpy(float)
            )
        )
    )
    local_max_errors = complete["angular_velocity_peak_local_max_error_frames"]
    max_red_decrease = int(
        complete["angular_velocity_red_max_consecutive_decrease_frames"].max()
    ) if len(complete) else 0
    summary = {
        "valid_analysis_frames": int(len(df)),
        "candidate_count": int(df["angular_velocity_peak_candidate"].sum()),
        "peak_count": int(df["angular_velocity_peak"].sum()),
        "complete_cycle_count": int(len(complete)),
        "peaks_per_complete_cycle": float(
            df["angular_velocity_peak"].sum() / len(complete)
        ) if len(complete) else None,
        "red_peak_frames": int(red_mask.sum()),
        "red_peak_rate": float(red_mask.mean()),
        "steady_cycle_count": int(len(steady)),
        "valid_steady_cycle_count": int(len(valid_steady)),
        "steady_cycle_peak_miss_count": int(
            (steady["angular_velocity_peak_count"] == 0).sum()
        ),
        "steady_cycle_multiple_peak_count": int(
            (steady["angular_velocity_peak_count"] > 1).sum()
        ),
        "transition_cycle_peak_miss_count": int(
            (
                complete.loc[complete["regime"] == "transition", "angular_velocity_peak_count"]
                == 0
            ).sum()
        ),
        "partial_cycle_peak_count": int(
            cycle_metrics.loc[~cycle_metrics["complete"], "angular_velocity_peak_count"].sum()
        ),
        "steady_cycle_red_rate_over_50_count": int(
            (steady["angular_velocity_red_peak_rate"] > 0.5).sum()
        ),
        "steady_cycle_red_rate_max": float(
            steady["angular_velocity_red_peak_rate"].max()
        ) if len(steady) else None,
        "peak_local_max_error_frames_max": int(
            local_max_errors[local_max_errors >= 0].max()
        ) if bool((local_max_errors >= 0).any()) else None,
        "red_frames_not_above_baseline_count": red_baseline_violations,
        "peak_on_duplicate_guard_count": int(
            (
                df["angular_velocity_peak"]
                & df["angular_velocity_peak_duplicate_guard"]
            ).sum()
        ),
        "candidate_on_duplicate_guard_count": int(
            (
                df["angular_velocity_peak_candidate"]
                & df["angular_velocity_peak_duplicate_guard"]
            ).sum()
        ),
        "red_on_duplicate_guard_count": int(
            (
                df["angular_velocity_peak_red"]
                & df["angular_velocity_peak_duplicate_guard"]
            ).sum()
        ),
        "selected_peak_min_distance_cycle_fraction_observed": (
            float(min(separation_fractions)) if separation_fractions else None
        ),
        "event_confirmation_lookahead_s_median": (
            float(np.median(lookahead_values)) if len(lookahead_values) else None
        ),
        "event_confirmation_lookahead_s_max": (
            float(np.max(lookahead_values)) if len(lookahead_values) else None
        ),
        "prominence_lookahead_s_median": (
            float(np.median(prominence_lookahead_values))
            if len(prominence_lookahead_values)
            else None
        ),
        "prominence_lookahead_s_max": (
            float(np.max(prominence_lookahead_values))
            if len(prominence_lookahead_values)
            else None
        ),
        "red_onset_confirmation_lookahead_s_median": (
            float(np.median(onset_lookahead_values))
            if len(onset_lookahead_values)
            else None
        ),
        "red_onset_confirmation_lookahead_s_max": (
            float(np.max(onset_lookahead_values))
            if len(onset_lookahead_values)
            else None
        ),
        "rise_to_peak_lookahead_s_max": float(
            df["angular_velocity_peak_lookahead_s"].max()
        ),
        "red_max_consecutive_decrease_frames": max_red_decrease,
        "red_max_consecutive_decrease_s": float(max_red_decrease / fps),
        "red_cycles_at_or_above_sustained_decrease_reset": int(
            (
                complete["angular_velocity_red_max_consecutive_decrease_frames"]
                >= sustained_decrease_steps
            ).sum()
        ) if sustained_decrease_steps else int(
            (
                complete["angular_velocity_red_max_consecutive_decrease_frames"]
                >= 3
            ).sum()
        ),
    }
    by_regime = {
        regime: _regime_metrics(df, cycle_metrics, regime, fps)
        for regime in ("overall", "slow", "fast", "transition", "partial")
    }
    completion_checks = {
        "all_complete_cycles_have_one_peak": bool(
            len(complete)
            and (complete["angular_velocity_peak_count"] == 1).all()
        ),
        "all_steady_cycles_have_one_peak": bool(
            len(steady) and (steady["angular_velocity_peak_count"] == 1).all()
        ),
        "transition_cycles_evaluated": bool(
            len(complete[complete["regime"] == "transition"]) == 0
            or (
                complete.loc[
                    complete["regime"] == "transition",
                    "angular_velocity_peak_count",
                ]
                == 1
            ).all()
        ),
        "no_partial_cycle_false_miss": summary["partial_cycle_peak_count"] == 0,
        "steady_cycle_red_rate_at_most_50pct": summary[
            "steady_cycle_red_rate_over_50_count"
        ]
        == 0,
        "peaks_are_local_maxima": summary["peak_local_max_error_frames_max"] == 0,
        "red_frames_are_above_baseline": red_baseline_violations == 0,
        "duplicate_guard_has_no_candidate_peak_or_red": (
            summary["peak_on_duplicate_guard_count"] == 0
            and summary["candidate_on_duplicate_guard_count"] == 0
            and summary["red_on_duplicate_guard_count"] == 0
        ),
        "selected_peak_spacing_meets_cycle_fraction": bool(
            summary["selected_peak_min_distance_cycle_fraction_observed"]
            is not None
            and summary["selected_peak_min_distance_cycle_fraction_observed"]
            >= float(peak_cfg["min_peak_distance_cycle_fraction"])
        ),
        "red_has_no_configured_sustained_decrease": bool(
            sustained_decrease_steps > 0
            and max_red_decrease < sustained_decrease_steps
        ),
    }
    metrics = {
        "summary": summary,
        "by_regime": by_regime,
        "completion_checks": completion_checks,
        "all_peak_checks_pass": bool(all(completion_checks.values())),
    }
    return cycle_metrics, metrics


def merge_peak_cycle_statistics(
    cycle_statistics: pd.DataFrame, cycle_metrics: pd.DataFrame
) -> pd.DataFrame:
    """Append/replace peak columns while preserving the original cycle columns."""
    _require_columns(cycle_statistics, ("cycle_id",))
    base = cycle_statistics.drop(
        columns=[
            column
            for column in PEAK_CYCLE_COLUMNS
            if column in cycle_statistics.columns
        ],
        errors="ignore",
    )
    available = [
        "cycle_id",
        *[
            column
            for column in PEAK_CYCLE_COLUMNS
            if column in cycle_metrics.columns
        ],
    ]
    complete_metrics = cycle_metrics[cycle_metrics["complete"]][available]
    merged = base.merge(complete_metrics, on="cycle_id", how="left", validate="one_to_one")
    if len(merged) != len(base):
        raise AssertionError("Peak cycle merge changed the cycle row count.")
    return merged
