from __future__ import annotations

import unittest

import pandas as pd

from prepstreet.lgnd_aef import (
    EMBEDDING_DIM,
    assign_samples_to_chips,
    build_feature_frame,
    chip_bounds,
)


def make_chip(chip_id: str, min_lon: float, min_lat: float, size: float = 0.003) -> dict:
    max_lon, max_lat = min_lon + size, min_lat + size
    return {
        "chip_id": chip_id,
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [min_lon, min_lat], [min_lon, max_lat], [max_lon, max_lat],
                [max_lon, min_lat], [min_lon, min_lat],
            ]],
        },
    }


class ChipBoundsTests(unittest.TestCase):
    def test_bounds_from_polygon(self) -> None:
        chip_id, min_lon, min_lat, max_lon, max_lat = chip_bounds(make_chip("c1", -83.29, 29.44))
        self.assertEqual(chip_id, "c1")
        self.assertAlmostEqual(min_lon, -83.29)
        self.assertAlmostEqual(max_lat, 29.443)


class AssignmentTests(unittest.TestCase):
    def test_samples_assigned_to_containing_chip(self) -> None:
        chips = [make_chip("west", -83.290, 29.440), make_chip("east", -83.287, 29.440)]
        locations = pd.DataFrame(
            {
                "sample_id": ["a", "b", "c"],
                "lon": [-83.289, -83.2855, -83.999],
                "lat": [29.441, 29.441, 29.441],
            }
        )
        assignment, assigned = assign_samples_to_chips(locations, chips)
        self.assertEqual(assignment.tolist()[:2], ["west", "east"])
        self.assertFalse(assigned.iloc[2])


class FeatureFrameTests(unittest.TestCase):
    def test_frame_has_64_columns_and_joins_by_chip(self) -> None:
        locations = pd.DataFrame(
            {"sample_id": ["a", "b"], "lon": [0.0, 0.0], "lat": [0.0, 0.0]}
        )
        assignment = pd.Series(["c1", "c2"], index=locations.index)
        embeddings = {"c1": list(range(EMBEDDING_DIM))}
        frame = build_feature_frame(locations, assignment, embeddings)
        self.assertEqual(frame.loc[0, "lgnd_aef2022_e00"], 0)
        self.assertEqual(frame.loc[0, "lgnd_aef2022_e63"], 63)
        self.assertTrue(pd.isna(frame.loc[1, "lgnd_aef2022_e00"]))
        self.assertEqual(
            sum(col.startswith("lgnd_aef2022_e") for col in frame.columns), EMBEDDING_DIM
        )


if __name__ == "__main__":
    unittest.main()
