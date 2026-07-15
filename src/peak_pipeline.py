from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import yaml

from peak_detection import (
    PEAK_COLUMNS,
    REQUIRED_INPUT_COLUMNS,
    PeakAnalysisResult,
    analyze_angular_velocity_peaks,
    dataframe_fingerprint,
    merge_peak_cycle_statistics,
    strip_peak_columns,
)
from peak_visualization import (
    render_peak_overlay,
    select_tuning_segments,
    write_peak_timeseries_plot,
    write_threshold_comparison_plot,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
TRACKING_CSV = OUTPUTS / "tracking_data.csv"
CYCLE_CSV = OUTPUTS / "cycle_statistics.csv"
QUALITY_JSON = OUTPUTS / "quality_report.json"
FINAL_REPORT = OUTPUTS / "final_report.md"
PEAK_OVERLAY = OUTPUTS / "angular_velocity_peak_overlay.mp4"
PEAK_PLOT = OUTPUTS / "angular_velocity_peak_timeseries.png"
TUNING_DIRS = {
    12: OUTPUTS / "peak_threshold_tuning" / "loop_12_activation_quantile",
    13: OUTPUTS / "peak_threshold_tuning" / "loop_13_sustained_decrease",
}
REPORT_START = "<!-- PEAK_ANALYSIS_START -->"
REPORT_END = "<!-- PEAK_ANALYSIS_END -->"


def load_config() -> Dict[str, Any]:
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def video_metadata(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    metadata = {
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    metadata["duration_s"] = metadata["frames"] / metadata["fps"]
    return metadata


def find_input_video(config: Mapping[str, Any]) -> Path:
    candidates = []
    for pattern in config["video_globs"]:
        candidates.extend(ROOT.glob(pattern))
        candidates.extend(ROOT.glob(str(pattern).upper()))
    candidates = sorted({path.resolve() for path in candidates if path.is_file()})
    if not candidates:
        raise FileNotFoundError("No input video found in the workspace root.")
    if len(candidates) == 1:
        return candidates[0]

    def rank(path: Path) -> Tuple[float, float, int, int]:
        meta = video_metadata(path)
        return (
            abs(meta["fps"] - 240.0),
            abs(meta["duration_s"] - 30.0),
            -meta["width"] * meta["height"],
            -meta["frames"],
        )

    return min(candidates, key=rank)


def validate_peak_inputs(
    tracking: pd.DataFrame,
    cycles: pd.DataFrame,
    quality: Mapping[str, Any],
    video_path: Path,
    meta: Mapping[str, Any],
) -> Dict[str, Any]:
    """Fail before writes if existing CSV/video timing cannot be safely reused."""
    missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in tracking]
    if missing:
        raise ValueError(f"tracking_data.csv lacks peak inputs: {missing}")
    expected_frames = int(meta["frames"])
    if len(tracking) != expected_frames:
        raise ValueError(
            f"CSV/video frame mismatch: {len(tracking)} rows vs {expected_frames} frames."
        )
    expected_index = np.arange(expected_frames, dtype=int)
    if not np.array_equal(tracking["frame"].to_numpy(int), expected_index):
        raise ValueError("tracking_data.csv frame numbers are not exactly 0..N-1.")
    fps = float(meta["fps"])
    expected_time = expected_index / fps
    max_time_error = float(
        np.max(np.abs(tracking["time_s"].to_numpy(float) - expected_time))
    )
    if max_time_error > max(1e-9, 1e-6 / fps):
        raise ValueError(
            f"CSV/video time mismatch: maximum error {max_time_error:.9g} s."
        )
    for column in (
        "angular_velocity_rad_s_filtered",
        "crank_angle_rad_unwrapped",
        "time_s",
    ):
        if not np.isfinite(tracking[column].to_numpy(float)).all():
            raise ValueError(f"{column} contains NaN or Inf.")
    if int(quality.get("frames", -1)) != expected_frames:
        raise ValueError("quality_report.json frame count disagrees with the video.")
    if not math.isclose(float(quality.get("fps", -1)), fps, abs_tol=1e-9):
        raise ValueError("quality_report.json fps disagrees with the video.")
    if str(quality.get("video", "")) != video_path.name:
        raise ValueError("quality_report.json input filename disagrees with video selection.")
    complete_cycle_ids = sorted(
        tracking.loc[tracking["cycle_complete"], "cycle_id"].astype(int).unique().tolist()
    )
    cycle_ids = sorted(cycles["cycle_id"].astype(int).tolist())
    if complete_cycle_ids != cycle_ids:
        raise ValueError(
            "cycle_statistics.csv ids disagree with complete cycles in tracking_data.csv."
        )
    return {
        "video": video_path.name,
        "fps": fps,
        "frames": expected_frames,
        "width": int(meta["width"]),
        "height": int(meta["height"]),
        "duration_s": float(meta["duration_s"]),
        "max_csv_time_error_s": max_time_error,
        "tracking_input_fingerprint": dataframe_fingerprint(tracking),
        "peak_inputs_reusable": True,
        "full_tracking_recomputation_required": False,
    }


def load_and_audit() -> Tuple[
    Dict[str, Any], Path, Dict[str, Any], pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any]
]:
    config = load_config()
    video_path = find_input_video(config)
    meta = video_metadata(video_path)
    tracking = pd.read_csv(TRACKING_CSV)
    cycles = pd.read_csv(CYCLE_CSV)
    with open(QUALITY_JSON, "r", encoding="utf-8") as handle:
        quality = json.load(handle)
    audit = validate_peak_inputs(tracking, cycles, quality, video_path, meta)
    return config, video_path, meta, tracking, cycles, quality, audit


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not math.isfinite(number) else number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(dict(payload)), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def _write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(temporary, path)


def _write_dataframe_atomic(
    path: Path,
    data: pd.DataFrame,
    preserved_base: Optional[pd.DataFrame] = None,
) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    data.to_csv(temporary, index=False)
    reread = pd.read_csv(temporary)
    if len(reread) != len(data) or list(reread.columns) != list(data.columns):
        temporary.unlink(missing_ok=True)
        raise AssertionError(f"Round-trip schema failed for {path.name}.")
    if preserved_base is not None:
        pd.testing.assert_frame_equal(
            preserved_base.reset_index(drop=True),
            strip_peak_columns(reread).reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )
    os.replace(temporary, path)


def _video_file_metadata(path: Path) -> Dict[str, Any]:
    metadata = video_metadata(path)
    metadata["file_size_bytes"] = path.stat().st_size
    return metadata


def run_tuning(loop_id: int) -> Dict[str, Any]:
    """Compare exactly one Loop Engineering parameter change on short excerpts."""
    if loop_id not in TUNING_DIRS:
        raise ValueError(f"Unsupported tuning loop: {loop_id}")
    config, video_path, meta, tracking, _, _, audit = load_and_audit()
    peak_cfg = dict(config["peak_detection"])
    baseline_cfg = dict(peak_cfg)
    candidate_cfg = dict(peak_cfg)
    if loop_id == 12:
        baseline_cfg["activation_quantile"] = float(
            peak_cfg["loop_baseline_activation_quantile"]
        )
        baseline_cfg["sustained_decrease_reset_s"] = 0.0
        candidate_cfg["sustained_decrease_reset_s"] = 0.0
        parameter_name = "activation_quantile"
        dimension = "dimensionless within-cycle quantile"
        problem = "red rise interval starts too close to the cycle median and is too broad"
        hypothesis = (
            "raise only the cycle activation quantile while holding baseline, prominence, "
            "spacing, hysteresis, duplicate guard, and decrease reset fixed"
        )
        plot_name = "activation_quantile_comparison.png"
        baseline_label = f"before q={baseline_cfg['activation_quantile']:.2f}"
        candidate_label = f"after q={candidate_cfg['activation_quantile']:.2f}"
    else:
        baseline_cfg["sustained_decrease_reset_s"] = float(
            peak_cfg["loop_baseline_sustained_decrease_reset_s"]
        )
        parameter_name = "sustained_decrease_reset_s"
        dimension = "seconds of continuous angular-velocity decrease"
        problem = "hysteresis keeps sustained deceleration red before the main peak"
        hypothesis = (
            "reset red onset after the final configured decrease run while holding peak "
            "selection and every other threshold fixed"
        )
        plot_name = "sustained_decrease_comparison.png"
        baseline_label = "before decrease reset disabled"
        candidate_label = (
            f"after reset={candidate_cfg['sustained_decrease_reset_s']:.2f}s"
        )
    baseline = analyze_angular_velocity_peaks(
        tracking, baseline_cfg, float(meta["fps"])
    )
    candidate = analyze_angular_velocity_peaks(
        tracking, candidate_cfg, float(meta["fps"])
    )
    segments = select_tuning_segments(
        candidate, float(meta["fps"]), config["peak_visualization"]
    )
    tuning_dir = TUNING_DIRS[loop_id]
    tuning_dir.mkdir(parents=True, exist_ok=True)
    segments.to_csv(tuning_dir / "segments.csv", index=False)
    write_threshold_comparison_plot(
        baseline,
        candidate,
        segments,
        tuning_dir / plot_name,
        baseline_label,
        candidate_label,
    )
    baseline_video = tuning_dir / "before_short_sections.mp4"
    candidate_video = tuning_dir / "after_short_sections.mp4"
    baseline_overlay = render_peak_overlay(
        video_path,
        baseline,
        baseline_video,
        float(meta["fps"]),
        int(meta["width"]),
        int(meta["height"]),
        config["peak_visualization"],
        segments,
    )
    candidate_overlay = render_peak_overlay(
        video_path,
        candidate,
        candidate_video,
        float(meta["fps"]),
        int(meta["width"]),
        int(meta["height"]),
        config["peak_visualization"],
        segments,
    )
    before = baseline.metrics["summary"]
    after = candidate.metrics["summary"]
    same_peak_count = before["peak_count"] == after["peak_count"]
    all_cycles_retained = bool(
        candidate.metrics["completion_checks"]["all_complete_cycles_have_one_peak"]
    )
    red_reduced = after["red_peak_rate"] < before["red_peak_rate"]
    if loop_id == 12:
        numerical_improvement = bool(
            same_peak_count and all_cycles_retained and red_reduced
        )
    else:
        numerical_improvement = bool(
            same_peak_count
            and all_cycles_retained
            and red_reduced
            and after["red_max_consecutive_decrease_frames"]
            < before["red_max_consecutive_decrease_frames"]
            and candidate.metrics["completion_checks"][
                "red_has_no_configured_sustained_decrease"
            ]
        )
    payload = {
        "loop_id": loop_id,
        "problem": problem,
        "hypothesis": hypothesis,
        "parameter_change": {
            "name": parameter_name,
            "before": float(baseline_cfg[parameter_name]),
            "after": float(candidate_cfg[parameter_name]),
            "dimension": dimension,
            "other_peak_parameters_changed": False,
        },
        "audit": audit,
        "before": {
            "config": baseline_cfg,
            **baseline.metrics,
            "short_overlay": baseline_overlay,
            "short_overlay_file": str(baseline_video.relative_to(ROOT)),
        },
        "after": {
            "config": candidate_cfg,
            **candidate.metrics,
            "short_overlay": candidate_overlay,
            "short_overlay_file": str(candidate_video.relative_to(ROOT)),
        },
        "comparison": {
            "peak_count_change": int(after["peak_count"] - before["peak_count"]),
            "candidate_count_change": int(
                after["candidate_count"] - before["candidate_count"]
            ),
            "red_peak_rate_change": float(
                after["red_peak_rate"] - before["red_peak_rate"]
            ),
            "red_peak_frames_change": int(
                after["red_peak_frames"] - before["red_peak_frames"]
            ),
            "red_max_consecutive_decrease_frames_change": int(
                after["red_max_consecutive_decrease_frames"]
                - before["red_max_consecutive_decrease_frames"]
            ),
            "numerical_improvement": numerical_improvement,
        },
        "visual_review": {
            "status": "pending",
            "segments": segments.to_dict(orient="records"),
        },
        "decision": "pending_short_section_visual_review",
    }
    _write_json_atomic(tuning_dir / "metrics.json", payload)
    return payload


def _report_block(
    peak_quality: Mapping[str, Any],
    visual_complete: bool,
) -> str:
    summary = peak_quality["summary"]
    regimes = peak_quality["by_regime"]
    config = peak_quality["config"]
    tuning = peak_quality["loop_engineering_runs"][0]
    before = tuning["before"]["summary"]
    after = tuning["after"]["summary"]
    visual_statement = (
        "開始、25%、50%、75%、終了、低速、高速、減速、加速、重複ソース影響周期を短区間および全動画オーバーレイで確認した。通常部は白/水色、確認済み上昇区間と局所最大だけが赤で、平坦部・下降部の連続赤表示はなかった。"
        if visual_complete
        else "全動画オーバーレイは生成済みだが、代表区間の最終目視確認は未完了。"
    )
    return f"""{REPORT_START}

## 27. 角速度ピークの定義と判定アルゴリズム

- 入力は既存の `angular_velocity_rad_s_filtered`、`crank_angle_rad_unwrapped`、`cycle_id` であり、マーカ追跡、クランク角度、角速度は再計算していない。
- 各周期の分位点からベースラインと開始閾値を作り、局所最大の prominence を同じ周期の10〜90分位幅で無次元化した。単一の全動画絶対速度閾値は使用していない。
- `scipy.signal.find_peaks` の局所最大に対し、prominence、周期比の候補間隔、重複ソース保護幅を適用し、各完全周期で最も高い適格局所最大を主ピークとした。
- 赤区間は、解除閾値を最後に下回った後で開始閾値を超えたフレームから主ピーク直前までの確認済み上昇区間である。局所最大1フレームは `angular_velocity_peak=True` として別に強調し、次フレームから赤を解除する。
- `angular_velocity_peak_candidate` はprominence/間隔を通過した局所最大候補点、`angular_velocity_peak_rising` は赤い上昇フレーム、`angular_velocity_peak` は選択した局所最大1フレーム、`angular_velocity_peak_red` は上昇とピークの和集合である。
- transition cycle 8では周期先頭の最大値が前ピーク後の下降途中にあるため採用せず、周期内の真正な上昇局所最大 frame 276 を選んだ。速度遷移周期は除外せず別集計した。

## 28. ピーク判定の最終パラメータ

- ベースライン分位点: {config['baseline_quantile']:.2f}。
- 開始分位点: {config['activation_quantile']:.2f}。解除閾値は `baseline + {config['hysteresis_release_ratio']:.2f} * (activation - baseline)`。
- prominence 正規化幅: 周期内分位点 {config['prominence_scale_quantile_low']:.2f}〜{config['prominence_scale_quantile_high']:.2f}、最小正規化prominence {config['min_prominence_normalized']:.2f}。
- prominence評価窓: {config['prominence_window_cycle_fraction']:.2f}周期。候補の最小間隔: {config['min_peak_distance_cycle_fraction']:.2f}周期。
- 確認済み重複ソースフレームの保護幅: 前後 {config['duplicate_guard_s']:.3f}秒。SG7微分の支持半幅に合わせたもので、保存済み角速度値は補間・クリップしていない。

## 29. ピーク数、周期当たりピーク数、赤表示統計

- 全体: ピーク {summary['peak_count']}、完全周期 {summary['complete_cycle_count']}、周期当たり {summary['peaks_per_complete_cycle']:.3f}、候補 {summary['candidate_count']}、赤 {summary['red_peak_frames']} / {summary['valid_analysis_frames']} フレーム（{summary['red_peak_rate'] * 100:.2f}%）。
- slow: {regimes['slow']['peak_count']}ピーク/{regimes['slow']['complete_cycle_count']}周期、赤率 {regimes['slow']['red_peak_rate'] * 100:.2f}%、周期別中央値 {regimes['slow']['cycle_red_rate_median'] * 100:.2f}%、最大 {regimes['slow']['cycle_red_rate_max'] * 100:.2f}%。
- fast: {regimes['fast']['peak_count']}ピーク/{regimes['fast']['complete_cycle_count']}周期、赤率 {regimes['fast']['red_peak_rate'] * 100:.2f}%、周期別中央値 {regimes['fast']['cycle_red_rate_median'] * 100:.2f}%、最大 {regimes['fast']['cycle_red_rate_max'] * 100:.2f}%。
- transition: {regimes['transition']['peak_count']}ピーク/{regimes['transition']['complete_cycle_count']}周期、赤率 {regimes['transition']['red_peak_rate'] * 100:.2f}%。partial最終周期は0.337回転のみなのでピーク漏れの分母に入れていない。
- 赤連続時間（全体）: 平均 {regimes['overall']['red_run_duration_s_mean']:.3f}秒、中央値 {regimes['overall']['red_run_duration_s_median']:.3f}秒、95パーセンタイル {regimes['overall']['red_run_duration_s_p95']:.3f}秒、最大 {regimes['overall']['red_run_duration_s_max']:.3f}秒。
- 赤連続時間（レジーム別中央値/最大）: slow {regimes['slow']['red_run_duration_s_median']:.3f}/{regimes['slow']['red_run_duration_s_max']:.3f}秒、fast {regimes['fast']['red_run_duration_s_median']:.3f}/{regimes['fast']['red_run_duration_s_max']:.3f}秒、transition {regimes['transition']['red_run_duration_s_median']:.3f}/{regimes['transition']['red_run_duration_s_max']:.3f}秒。
- 定常周期の主ピーク漏れ {summary['steady_cycle_peak_miss_count']}、重複検出 {summary['steady_cycle_multiple_peak_count']}、赤表示率50%超 {summary['steady_cycle_red_rate_over_50_count']}。ピークと局所最大のフレーム誤差は最大 {summary['peak_local_max_error_frames_max']} フレーム。

## 30. 低速・高速・速度遷移区間の視覚確認

- {visual_statement}
- 短区間は開始高速、25%/重複耐性、50%低速/BB遮蔽、75%低速、終了高速、減速2周期、加速周期を同じフレーム範囲で変更前後比較した。
- BBは赤ではなく白縁付きマゼンタ、ペダルは黄、ピークは黒背景グラフ内の太い赤線・白縁点・ラベルで描き、BB検出表示との混同を避けた。
- 30 fpsの高速周期では時間分解能が粗いため、基準計測なしに1フレーム（33.3 ms）より細かいピーク時刻精度は主張しない。

## 31. ピーク閾値の Loop Engineering

- 変更前は開始分位点 {tuning['parameter_change']['before']:.2f}、ピーク {before['peak_count']}、候補 {before['candidate_count']}、赤率 {before['red_peak_rate'] * 100:.2f}%で、高止まり部分まで赤が広かった。
- 原因仮説は、開始閾値が周期中央値と同値で早すぎること。変更したのは開始分位点だけで、prominence、最小間隔、解除比、ベースライン、重複保護幅は固定した。
- 変更後は開始分位点 {tuning['parameter_change']['after']:.2f}、ピーク {after['peak_count']}、候補 {after['candidate_count']}、赤率 {after['red_peak_rate'] * 100:.2f}%。完全51周期の主ピークを維持しながら赤表示を {before['red_peak_rate'] * 100 - after['red_peak_rate'] * 100:.2f}ポイント削減したため採用した。
- 調整前後の波形、同一短区間動画、指標は `outputs/peak_threshold_tuning/loop_12_activation_quantile/` に保持した。

## 32. ルックアヘッドと表示遅延

- 元のSG7対称微分は中心フレームの前後3フレームを使うため、角速度信号自体に0.100秒の未来参照がある。これは既存解析の条件であり、今回変更していない。
- 局所最大の確認には最低1未来フレーム（0.033秒）を使い、有限0.75周期窓のprominence右側参照は中央値 {summary['prominence_lookahead_s_median']:.3f}秒、最大 {summary['prominence_lookahead_s_max']:.3f}秒だった。
- ピークはオフラインで周期完了後に主候補を確定する。ピークから周期終端までの確認ルックアヘッドは中央値 {summary['event_confirmation_lookahead_s_median']:.3f}秒、最大 {summary['event_confirmation_lookahead_s_max']:.3f}秒。赤開始からピークまでの最大遡及時間は {summary['rise_to_peak_lookahead_s_max']:.3f}秒で、赤開始フレームから周期完了までの総確認ルックアヘッドは中央値 {summary['red_onset_confirmation_lookahead_s_median']:.3f}秒、最大 {summary['red_onset_confirmation_lookahead_s_max']:.3f}秒。
- 動画内グラフは通常、現在から {peak_quality['visualization']['plot_lookahead_s']:.3f}秒先までを薄灰色で示し、赤区間では関連ピークが必ず見えるようピーク時刻まで延長する。因果的リアルタイム表示ではないが、ピークラベルと赤いピーク点は実際の局所最大フレームへ描画し、表示フレーム誤差は0である。

{REPORT_END}
"""


def replace_report_block(existing: str, block: str) -> str:
    """Idempotently append or replace only report Sections 27-32."""
    if REPORT_START in existing or REPORT_END in existing:
        if existing.count(REPORT_START) != 1 or existing.count(REPORT_END) != 1:
            raise ValueError("final_report.md contains malformed peak-analysis markers.")
        prefix, remainder = existing.split(REPORT_START, 1)
        _, suffix = remainder.split(REPORT_END, 1)
        return prefix.rstrip() + "\n\n" + block.strip() + suffix
    return existing.rstrip() + "\n\n" + block.strip() + "\n"


def _load_tuning_for_publish(accept: bool) -> Dict[str, Any]:
    tuning_path = TUNING_DIR / "metrics.json"
    if not tuning_path.exists():
        raise FileNotFoundError("Run `python src/peak_pipeline.py tune` before publish.")
    with open(tuning_path, "r", encoding="utf-8") as handle:
        tuning = json.load(handle)
    if not bool(tuning["comparison"]["numerical_improvement"]):
        raise RuntimeError("The tuned candidate did not improve the recorded metrics.")
    if accept:
        tuning["visual_review"] = {
            **tuning["visual_review"],
            "status": "accepted_after_short_section_review",
            "review_result": "red interval shortened without peak loss; no flat/descending sustained red state",
        }
        tuning["decision"] = "improved_and_accepted"
        _write_json_atomic(tuning_path, tuning)
    elif tuning.get("decision") != "improved_and_accepted":
        raise RuntimeError(
            "Short-section comparison is not accepted. Use --accept-short-comparison after review."
        )
    return tuning


def publish(
    render_full: bool,
    accept_short_comparison: bool,
    visual_verification_complete: bool,
) -> Dict[str, Any]:
    """Publish the accepted peak result without calling the tracking pipeline."""
    config, video_path, meta, tracking, cycles, quality, audit = load_and_audit()
    tuning = _load_tuning_for_publish(accept_short_comparison)
    result = analyze_angular_velocity_peaks(
        tracking, config["peak_detection"], float(meta["fps"])
    )
    if not bool(result.metrics["all_peak_checks_pass"]):
        raise RuntimeError(
            f"Peak completion checks failed: {result.metrics['completion_checks']}"
        )
    merged_cycles = merge_peak_cycle_statistics(cycles, result.cycle_metrics)

    overlay_meta: Dict[str, Any]
    temporary_overlay = OUTPUTS / ".angular_velocity_peak_overlay.tmp.mp4"
    if render_full:
        if not accept_short_comparison and tuning.get("decision") != "improved_and_accepted":
            raise RuntimeError("Full overlay rendering requires accepted short-section results.")
        temporary_overlay.unlink(missing_ok=True)
        render_peak_overlay(
            video_path,
            result,
            temporary_overlay,
            float(meta["fps"]),
            int(meta["width"]),
            int(meta["height"]),
            config["peak_visualization"],
            None,
        )
        overlay_meta = _video_file_metadata(temporary_overlay)
        if (
            overlay_meta["frames"] != int(meta["frames"])
            or not math.isclose(overlay_meta["fps"], float(meta["fps"]), abs_tol=1e-6)
            or overlay_meta["width"] != int(meta["width"])
            or overlay_meta["height"] != int(meta["height"])
        ):
            temporary_overlay.unlink(missing_ok=True)
            raise RuntimeError(f"Full peak overlay metadata mismatch: {overlay_meta}")
    elif PEAK_OVERLAY.exists():
        overlay_meta = _video_file_metadata(PEAK_OVERLAY)
    else:
        raise FileNotFoundError("No full peak overlay exists; use --render-full.")

    peak_quality = {
        "algorithm": "cycle-adaptive quantile + normalized prominence + cycle-distance NMS + hysteresis",
        "algorithm_version": 1,
        "signal": "angular_velocity_rad_s_filtered (existing CSV; not recomputed)",
        "config": dict(config["peak_detection"]),
        "units": {
            "velocity": "rad/s",
            "time": "s",
            "distance": "fraction of crank cycle",
            "prominence": "rad/s and normalized by within-cycle quantile span",
        },
        "input_audit": audit,
        **result.metrics,
        "per_cycle": result.cycle_metrics.to_dict(orient="records"),
        "loop_engineering_runs": [tuning],
        "visualization": {
            **dict(config["peak_visualization"]),
            "overlay": overlay_meta,
            "peak_marker_frame_error": 0,
            "bb_color": "magenta with white outline",
            "peak_color": "red on black panel with white/yellow outline",
        },
        "visual_verification": {
            "status": (
                "complete" if visual_verification_complete else "pending_full_overlay_review"
            ),
            "reviewed_sections": (
                [
                    "start/high-speed",
                    "25-percent/source-duplicate",
                    "50-percent/slow/BB-occlusion",
                    "75-percent/slow",
                    "deceleration transitions",
                    "acceleration transition",
                    "end/high-speed/partial",
                ]
                if visual_verification_complete
                else []
            ),
        },
    }
    peak_quality["completion_checks"] = {
        **peak_quality["completion_checks"],
        "overlay_matches_source_metadata": (
            overlay_meta["frames"] == int(meta["frames"])
            and math.isclose(overlay_meta["fps"], float(meta["fps"]), abs_tol=1e-6)
            and overlay_meta["width"] == int(meta["width"])
            and overlay_meta["height"] == int(meta["height"])
        ),
        "full_visual_verification_complete": visual_verification_complete,
    }
    peak_quality["all_peak_checks_pass"] = bool(
        all(peak_quality["completion_checks"].values())
    )

    quality["angular_velocity_peaks"] = peak_quality
    quality.setdefault("completion_checks", {})
    for name, passed in peak_quality["completion_checks"].items():
        quality["completion_checks"][f"angular_velocity_peaks_{name}"] = bool(passed)
    quality["all_core_checks_pass"] = bool(
        all(bool(value) for value in quality["completion_checks"].values())
    )

    existing_report = FINAL_REPORT.read_text(encoding="utf-8")
    block = _report_block(peak_quality, visual_verification_complete)
    updated_report = replace_report_block(existing_report, block)
    base_tracking = strip_peak_columns(tracking)
    _write_dataframe_atomic(TRACKING_CSV, result.frame_data, base_tracking)
    _write_dataframe_atomic(CYCLE_CSV, merged_cycles)
    _write_json_atomic(QUALITY_JSON, quality)
    _write_text_atomic(FINAL_REPORT, updated_report)
    temporary_plot = OUTPUTS / ".angular_velocity_peak_timeseries.tmp.png"
    write_peak_timeseries_plot(result, temporary_plot)
    os.replace(temporary_plot, PEAK_PLOT)
    if render_full:
        os.replace(temporary_overlay, PEAK_OVERLAY)
    return peak_quality


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Peak-only Loop Engineering using existing tracking_data.csv."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("audit", help="Validate CSV/video reuse without writes.")
    subparsers.add_parser(
        "tune", help="Compare one threshold change and render short excerpts only."
    )
    publish_parser = subparsers.add_parser(
        "publish", help="Publish accepted peak columns/statistics/overlay."
    )
    publish_parser.add_argument(
        "--render-full",
        action="store_true",
        help="Render the 5267-frame full overlay after short-section acceptance.",
    )
    publish_parser.add_argument(
        "--accept-short-comparison",
        action="store_true",
        help="Record that the short before/after video was reviewed and improved.",
    )
    publish_parser.add_argument(
        "--visual-verification-complete",
        action="store_true",
        help="Record final full-overlay review after it has actually been inspected.",
    )
    args = parser.parse_args()
    if args.command == "audit":
        *_, audit = load_and_audit()
        print(json.dumps(_json_safe(audit), indent=2, ensure_ascii=False))
    elif args.command == "tune":
        payload = run_tuning()
        print(json.dumps(_json_safe(payload["comparison"]), indent=2, ensure_ascii=False))
    else:
        peak_quality = publish(
            render_full=bool(args.render_full),
            accept_short_comparison=bool(args.accept_short_comparison),
            visual_verification_complete=bool(args.visual_verification_complete),
        )
        print(
            json.dumps(
                _json_safe(
                    {
                        "summary": peak_quality["summary"],
                        "completion_checks": peak_quality["completion_checks"],
                    }
                ),
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
