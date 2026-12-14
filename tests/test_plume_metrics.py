import unittest

import pandas as pd

from sro_sto_plume.plume_metrics import incident_velocity_frames


class IncidentVelocityFramesTest(unittest.TestCase):
    def test_preserves_distinct_events_and_includes_both_endpoints(self):
        frames = pd.DataFrame({
            "Sample Name": ["G1", "G1", "G1", "G2", "G1", "G1", "G1"],
            "Plume Index": [1, 1, 2, 1, 1, 1, 1],
            "Time (µs)": [3, 3, 3, 3, 3.5, 2.5, 4],
            "Distance (m)": [0.028, 0.028, 0.028, 0.028, 0.029, 0.0279, 0.0291],
            "Velocity (m/s)": 6000,
            "Area (a.u.)": 15000,
            "Threshold": 200,
        })
        result = incident_velocity_frames(frames)
        self.assertEqual(result.index.tolist(), [0, 2, 3, 4])
