from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import main  # noqa: E402


class GeometryTests(unittest.TestCase):
    def test_image_y_is_reversed_and_angle_unwraps(self) -> None:
        bb_x = np.zeros(5)
        bb_y = np.zeros(5)
        pedal_x = np.array([1.0, 0.0, -1.0, 0.0, 1.0])
        pedal_y = np.array([0.0, -1.0, 0.0, 1.0, 0.0])

        _, unwrapped = main.compute_angles(bb_x, bb_y, pedal_x, pedal_y)

        np.testing.assert_allclose(unwrapped, np.linspace(0.0, 2 * np.pi, 5), atol=1e-12)

    def test_ellipse_axis_correction_preserves_turn_count(self) -> None:
        phase = np.linspace(0.0, 4 * np.pi, 361)
        rotation = math.radians(27.0)
        cos_a, sin_a = math.cos(rotation), math.sin(rotation)
        local_x = 120.0 * np.cos(phase)
        local_y = -70.0 * np.sin(phase)
        pedal_x = 500.0 + cos_a * local_x - sin_a * local_y
        pedal_y = 400.0 + sin_a * local_x + cos_a * local_y
        bb_x = np.full_like(pedal_x, 500.0)
        bb_y = np.full_like(pedal_y, 400.0)

        _, unwrapped, geometry = main.ellipse_corrected_angles(
            bb_x, bb_y, pedal_x, pedal_y
        )

        turns = abs((unwrapped[-1] - unwrapped[0]) / (2 * np.pi))
        self.assertAlmostEqual(turns, 2.0, places=4)
        self.assertAlmostEqual(geometry["ellipse_axis_ratio"], 120.0 / 70.0, places=3)
        self.assertLess(geometry["ellipse_normalized_radius_cv"], 1e-5)


class TrackingUtilityTests(unittest.TestCase):
    def test_interpolation_respects_maximum_gap(self) -> None:
        values = np.array([0.0, np.nan, np.nan, 3.0, np.nan, np.nan, np.nan, 7.0])

        interpolated, flags = main.interpolate_series(values, max_gap=2)

        np.testing.assert_allclose(interpolated[:4], [0.0, 1.0, 2.0, 3.0])
        self.assertTrue(flags[1:3].all())
        self.assertTrue(np.isnan(interpolated[4:7]).all())
        self.assertFalse(flags[4:7].any())

    def test_false_run_intervals_are_inclusive(self) -> None:
        valid = np.array([True, False, False, True, False, True])

        intervals = main.false_run_intervals(valid)

        self.assertEqual(
            intervals,
            [
                {"start_frame": 1, "end_frame": 2, "length_frames": 2},
                {"start_frame": 4, "end_frame": 4, "length_frames": 1},
            ],
        )


class CycleAnalysisTests(unittest.TestCase):
    def test_complete_cycles_and_duplicate_exclusion(self) -> None:
        config = main.load_config()
        time_s = np.linspace(0.0, 20.0, 401)
        base_phase = 2 * np.pi * 0.2 * time_s
        angle = base_phase + 0.04 * np.sin(base_phase)
        omega = np.gradient(angle, time_s)
        frame_count = len(time_s)
        duplicate = np.zeros(frame_count, dtype=bool)
        duplicate[130] = True
        frame_outlier = duplicate.copy()
        df = pd.DataFrame(
            {
                "frame": np.arange(frame_count),
                "time_s": time_s,
                "crank_angle_rad_unwrapped": angle,
                "angular_velocity_rad_s_filtered": omega,
                "source_duplicate_frame": duplicate,
                "outlier": frame_outlier,
                "bb_interpolated": np.zeros(frame_count, dtype=bool),
                "pedal_interpolated": np.zeros(frame_count, dtype=bool),
            }
        )

        cycle_df, _, _, _, summary = main.analyze_cycles(df, config)

        self.assertEqual(summary["complete_cycle_count"], 4)
        self.assertEqual(summary["slow_cycle_count"], 3)
        self.assertEqual(summary["valid_cycle_count"], 3)
        excluded = cycle_df.loc[~cycle_df["valid"], "exclusion_reason"].tolist()
        self.assertEqual(excluded, ["verified repeated source frame within cycle"])


if __name__ == "__main__":
    unittest.main()
