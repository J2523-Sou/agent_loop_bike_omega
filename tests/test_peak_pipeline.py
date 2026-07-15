from __future__ import annotations

import sys
import subprocess
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from peak_detection import (  # noqa: E402
    PEAK_COLUMNS,
    analyze_angular_velocity_peaks,
    build_duplicate_guard,
    merge_peak_cycle_statistics,
    strip_peak_columns,
)
from peak_pipeline import (  # noqa: E402
    REPORT_END,
    REPORT_START,
    replace_report_block,
    validate_peak_inputs,
)


def peak_config() -> dict:
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)["peak_detection"]


def synthetic_cycles(
    specifications: list[tuple[int, str, float, float]],
    fps: float = 30.0,
    include_partial: bool = False,
) -> pd.DataFrame:
    rows = []
    frame = 0
    angle = 0.0
    for cycle_id, regime, base, amplitude in specifications:
        samples = 120 if regime == "slow" else 24
        phase = np.arange(samples, dtype=float) / samples
        omega = base + amplitude * np.cos(2 * np.pi * (phase - 0.80))
        for sample, value in enumerate(omega):
            rows.append(
                {
                    "frame": frame,
                    "time_s": frame / fps,
                    "crank_angle_rad_unwrapped": angle,
                    "crank_angle_deg_wrapped": float((phase[sample] * 360.0) % 360.0),
                    "angular_velocity_rad_s_filtered": float(value),
                    "cadence_rpm": float(value * 60.0 / (2 * np.pi)),
                    "cycle_id": cycle_id,
                    "cycle_complete": True,
                    "cycle_regime": regime,
                    "cycle_valid": True,
                    "source_duplicate_frame": False,
                    "outlier": False,
                }
            )
            angle += float(value / fps)
            frame += 1
    if include_partial:
        cycle_id = max(item[0] for item in specifications) + 1
        for sample in range(8):
            value = 3.0 + 0.5 * np.sin(sample)
            rows.append(
                {
                    "frame": frame,
                    "time_s": frame / fps,
                    "crank_angle_rad_unwrapped": angle,
                    "crank_angle_deg_wrapped": float(sample * 20.0),
                    "angular_velocity_rad_s_filtered": float(value),
                    "cadence_rpm": float(value * 60.0 / (2 * np.pi)),
                    "cycle_id": cycle_id,
                    "cycle_complete": False,
                    "cycle_regime": "partial",
                    "cycle_valid": False,
                    "source_duplicate_frame": False,
                    "outlier": False,
                }
            )
            angle += float(value / fps)
            frame += 1
    return pd.DataFrame(rows)


class PeakDetectionUnitTests(unittest.TestCase):
    def test_adapts_to_slow_and_fast_cycles(self) -> None:
        data = synthetic_cycles(
            [
                (0, "slow", 1.3, 0.3),
                (1, "slow", 1.4, 0.4),
                (2, "fast", 10.0, 2.0),
                (3, "fast", 11.0, 1.5),
            ]
        )

        result = analyze_angular_velocity_peaks(data, peak_config(), 30.0)

        counts = result.frame_data.groupby("cycle_id")["angular_velocity_peak"].sum()
        self.assertEqual(counts.to_dict(), {0: 1, 1: 1, 2: 1, 3: 1})
        self.assertTrue(result.metrics["all_peak_checks_pass"])

    def test_monotonic_deceleration_is_not_called_a_peak(self) -> None:
        data = synthetic_cycles([(0, "slow", 1.3, 0.3)])
        data["angular_velocity_rad_s_filtered"] = np.linspace(2.0, 1.0, len(data))

        result = analyze_angular_velocity_peaks(data, peak_config(), 30.0)

        self.assertEqual(int(result.frame_data["angular_velocity_peak"].sum()), 0)
        self.assertEqual(int(result.frame_data["angular_velocity_peak_red"].sum()), 0)
        self.assertTrue(
            np.isfinite(result.frame_data["angular_velocity_baseline_rad_s"]).all()
        )

    def test_red_rise_ends_exactly_at_single_peak(self) -> None:
        data = synthetic_cycles([(0, "slow", 1.3, 0.35)])
        result = analyze_angular_velocity_peaks(data, peak_config(), 30.0)
        enriched = result.frame_data
        peak_frame = int(enriched.loc[enriched["angular_velocity_peak"], "frame"].iloc[0])
        red_frames = enriched.loc[enriched["angular_velocity_peak_red"], "frame"].to_numpy(int)

        self.assertEqual(int(red_frames.max()), peak_frame)
        self.assertTrue(bool(enriched.loc[peak_frame, "angular_velocity_peak_red"]))
        self.assertFalse(bool(enriched.loc[peak_frame, "angular_velocity_peak_rising"]))
        if peak_frame + 1 < len(enriched):
            self.assertFalse(
                bool(enriched.loc[peak_frame + 1, "angular_velocity_peak_red"])
            )
        red = enriched[enriched["angular_velocity_peak_red"]]
        self.assertTrue(
            (
                red["angular_velocity_rad_s_filtered"]
                > red["angular_velocity_baseline_rad_s"]
            ).all()
        )

    def test_partial_cycle_is_not_counted_as_a_miss_or_peak(self) -> None:
        data = synthetic_cycles([(0, "slow", 1.3, 0.35)], include_partial=True)

        result = analyze_angular_velocity_peaks(data, peak_config(), 30.0)

        partial = result.frame_data[~result.frame_data["cycle_complete"]]
        self.assertEqual(int(partial["angular_velocity_peak"].sum()), 0)
        self.assertEqual(result.metrics["summary"]["partial_cycle_peak_count"], 0)
        self.assertTrue(
            result.metrics["completion_checks"]["no_partial_cycle_false_miss"]
        )

    def test_duplicate_guard_uses_configured_time_width(self) -> None:
        duplicate = np.zeros(30, dtype=bool)
        duplicate[10] = True

        guard = build_duplicate_guard(duplicate, fps=30.0, guard_s=0.10)

        self.assertEqual(np.flatnonzero(guard).tolist(), list(range(7, 14)))

    def test_existing_columns_are_unchanged_in_memory(self) -> None:
        data = synthetic_cycles([(0, "slow", 1.3, 0.35)])
        original = data.copy(deep=True)

        result = analyze_angular_velocity_peaks(data, peak_config(), 30.0)

        pd.testing.assert_frame_equal(strip_peak_columns(result.frame_data), original)
        self.assertTrue(set(PEAK_COLUMNS).issubset(result.frame_data.columns))


class PeakDetectionProjectRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = pd.read_csv(ROOT / "outputs" / "tracking_data.csv")
        cls.result = analyze_angular_velocity_peaks(
            cls.data, peak_config(), fps=30.0
        )

    def test_all_complete_cycles_and_transitions_have_one_peak(self) -> None:
        counts = self.result.cycle_metrics.set_index("cycle_id")[
            "angular_velocity_peak_count"
        ]
        self.assertTrue((counts.loc[:50] == 1).all())
        transition = self.result.events.loc[
            self.result.events["cycle_regime"] == "transition", "peak_frame"
        ].astype(int).tolist()
        self.assertEqual(transition, [138, 276, 5134])

    def test_duplicate_support_has_no_candidate_peak_or_red(self) -> None:
        enriched = self.result.frame_data
        guard = enriched["angular_velocity_peak_duplicate_guard"]
        self.assertFalse(bool(enriched.loc[guard, "angular_velocity_peak_candidate"].any()))
        self.assertFalse(bool(enriched.loc[guard, "angular_velocity_peak"].any()))
        self.assertFalse(bool(enriched.loc[guard, "angular_velocity_peak_red"].any()))
        duplicate_frames = np.flatnonzero(enriched["source_duplicate_frame"].to_numpy(bool))
        peak_frames = np.flatnonzero(enriched["angular_velocity_peak"].to_numpy(bool))
        for duplicate_frame in duplicate_frames:
            self.assertTrue(np.all(np.abs(peak_frames - duplicate_frame) > 3))

    def test_steady_cycles_stay_below_half_red(self) -> None:
        steady = self.result.cycle_metrics[
            self.result.cycle_metrics["regime"].isin(["slow", "fast"])
        ]
        self.assertTrue((steady["angular_velocity_red_peak_rate"] <= 0.5).all())
        self.assertEqual(
            self.result.metrics["summary"]["peak_local_max_error_frames_max"], 0
        )


class PeakPublishingUtilityTests(unittest.TestCase):
    def test_existing_tracking_blocks_accidental_full_recompute(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(ROOT / "src" / "main.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("peak_pipeline.py", completed.stdout + completed.stderr)

    def test_report_block_replacement_is_idempotent_and_preserves_prefix(self) -> None:
        existing = "# report\n\n## 1. Existing\nunchanged\n"
        block_one = f"{REPORT_START}\n## 27. Peak\none\n{REPORT_END}\n"
        block_two = f"{REPORT_START}\n## 27. Peak\ntwo\n{REPORT_END}\n"

        first = replace_report_block(existing, block_one)
        second = replace_report_block(first, block_two)

        self.assertTrue(second.startswith(existing.rstrip()))
        self.assertEqual(second.count(REPORT_START), 1)
        self.assertEqual(second.count(REPORT_END), 1)
        self.assertIn("two", second)
        self.assertNotIn("\none\n", second)

    def test_cycle_merge_preserves_original_rows_and_columns(self) -> None:
        cycles = pd.DataFrame(
            {"cycle_id": [0, 1], "duration_s": [4.0, 0.6], "valid": [True, True]}
        )
        data = synthetic_cycles(
            [(0, "slow", 1.3, 0.3), (1, "fast", 10.0, 2.0)]
        )
        result = analyze_angular_velocity_peaks(data, peak_config(), 30.0)

        merged = merge_peak_cycle_statistics(cycles, result.cycle_metrics)

        self.assertEqual(len(merged), len(cycles))
        self.assertEqual(merged.columns[:3].tolist(), cycles.columns.tolist())
        self.assertTrue((merged["angular_velocity_peak_count"] == 1).all())

    def test_alignment_audit_rejects_time_mismatch(self) -> None:
        tracking = synthetic_cycles([(0, "slow", 1.3, 0.3)])
        tracking.loc[5, "time_s"] += 0.01
        cycles = pd.DataFrame({"cycle_id": [0]})
        quality = {"frames": len(tracking), "fps": 30.0, "video": "input.mov"}
        meta = {
            "frames": len(tracking),
            "fps": 30.0,
            "width": 100,
            "height": 100,
            "duration_s": len(tracking) / 30.0,
        }

        with self.assertRaisesRegex(ValueError, "time mismatch"):
            validate_peak_inputs(
                tracking,
                cycles,
                quality,
                Path("input.mov"),
                meta,
            )


if __name__ == "__main__":
    unittest.main()
