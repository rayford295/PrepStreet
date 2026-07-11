from __future__ import annotations

import unittest

from prepstreet.alphaearth import (
    EMBEDDING_BANDS,
    chunked,
    feature_columns,
    guard_year,
    rows_from_ee_features,
)


class GuardTests(unittest.TestCase):
    def test_pre_event_years_pass(self) -> None:
        guard_year(2023)
        guard_year(2022)

    def test_event_year_blocked(self) -> None:
        with self.assertRaises(ValueError):
            guard_year(2024)
        with self.assertRaises(ValueError):
            guard_year(2025)

    def test_explicit_override_allows_leakage_probe(self) -> None:
        guard_year(2024, allow_event_year=True)


class ChunkTests(unittest.TestCase):
    def test_chunking_covers_all_items(self) -> None:
        chunks = chunked(list(range(10)), 4)
        self.assertEqual([len(c) for c in chunks], [4, 4, 2])
        self.assertEqual(sum(chunks, []), list(range(10)))


class FeatureColumnTests(unittest.TestCase):
    def test_point_and_neighborhood_columns(self) -> None:
        cols = feature_columns(2023, neighborhood_m=30)
        self.assertEqual(len(cols), 128)
        self.assertIn("ae2023_e00", cols)
        self.assertIn("ae2023_nbhd30m_e63", cols)


class RowAssemblyTests(unittest.TestCase):
    def make_feature(self, sample_id: str, value: float) -> dict:
        props = {"sample_id": sample_id}
        props.update({band: value + index for index, band in enumerate(EMBEDDING_BANDS)})
        return {"properties": props}

    def test_rows_join_point_and_neighborhood_by_sample_id(self) -> None:
        points = [self.make_feature("a", 0.0), self.make_feature("b", 100.0)]
        neighborhoods = [self.make_feature("b", 200.0), self.make_feature("a", 50.0)]
        rows = rows_from_ee_features(points, neighborhoods, year=2023, neighborhood_m=30)
        by_id = {row["sample_id"]: row for row in rows}
        self.assertEqual(by_id["a"]["ae2023_e00"], 0.0)
        self.assertEqual(by_id["a"]["ae2023_nbhd30m_e00"], 50.0)
        self.assertEqual(by_id["b"]["ae2023_e63"], 163.0)
        self.assertEqual(by_id["b"]["ae2023_nbhd30m_e63"], 263.0)

    def test_missing_neighborhood_yields_none(self) -> None:
        rows = rows_from_ee_features(
            [self.make_feature("a", 1.0)], [], year=2023, neighborhood_m=30
        )
        self.assertIsNone(rows[0]["ae2023_nbhd30m_e00"])


if __name__ == "__main__":
    unittest.main()
