import unittest

from hotair_meadow_rank.aeronaut_pref_prep import (
    KNOTS_TO_MPS,
    AeronautPrefPrepService,
)


class TestAeronautPrefPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.service = AeronautPrefPrepService()

    def test_knots_to_mps_conversion(self) -> None:
        payload = {
            "request_id": "req-knots",
            "pilot_id": "P-01",
            "basket_load_kg": 400.0,
            "preferred_terrains": ["valley"],
            "candidates": [
                {
                    "meadow_id": "M-1",
                    "terrain": "valley",
                    "wind_sector": "NE",
                    "launch_utc": "2026-06-15T06:00:00Z",
                    "lapse_rate_c_per_100m": 1.5,
                    "surface_wind_knots": 5.0,
                    "shear_index": 0.25,
                    "dewpoint_spread_c": 5.0,
                    "slope_deg": 2.0,
                }
            ],
        }
        res = self.service.prepare_batch(payload)
        self.assertEqual(len(res.prepared), 1)
        self.assertTrue(res.prepared[0].unit_converted)
        self.assertAlmostEqual(res.prepared[0].features["surface_wind_mps"], 5.0 * KNOTS_TO_MPS, places=5)

    def test_timezone_offset_normalized_to_utc(self) -> None:
        payload = {
            "request_id": "req-tz",
            "pilot_id": "P-02",
            "basket_load_kg": 380.0,
            "candidates": [
                {
                    "meadow_id": "M-TZ",
                    "terrain": "terrace",
                    "wind_sector": "E",
                    "launch_utc": "2026-06-15T14:15:00+08:00",
                    "lapse_rate_c_per_100m": 1.4,
                    "surface_wind_mps": 2.2,
                    "shear_index": 0.28,
                    "dewpoint_spread_c": 4.9,
                    "slope_deg": 2.5,
                }
            ],
        }
        res = self.service.prepare_batch(payload)
        self.assertEqual(res.prepared[0].launch_utc_norm, "2026-06-15T06:15:00Z")

    def test_sentinel_values_quarantined(self) -> None:
        payload = {
            "request_id": "req-sentinel",
            "pilot_id": "P-03",
            "basket_load_kg": 410.0,
            "candidates": [
                {
                    "meadow_id": "M-BAD",
                    "terrain": "valley",
                    "wind_sector": "N",
                    "launch_utc": "2026-06-15T06:00:00Z",
                    "lapse_rate_c_per_100m": "N/A",
                    "surface_wind_mps": -999,
                    "shear_index": 0.2,
                    "dewpoint_spread_c": 4.5,
                    "slope_deg": 2.0,
                }
            ],
        }
        res = self.service.prepare_batch(payload)
        self.assertEqual(len(res.prepared), 0)
        self.assertEqual(len(res.rejected), 1)
        self.assertEqual(res.rejected[0].reason_code, "INVALID_UNIT_OR_SENTINEL")

    def test_duplicate_meadow_id_rejected(self) -> None:
        row = {
            "meadow_id": "M-DUP",
            "terrain": "ridge",
            "wind_sector": "S",
            "launch_utc": "2026-06-15T06:00:00Z",
            "lapse_rate_c_per_100m": 1.4,
            "surface_wind_mps": 2.4,
            "shear_index": 0.29,
            "dewpoint_spread_c": 4.7,
            "slope_deg": 3.0,
        }
        res = self.service.prepare_batch({"basket_load_kg": 400.0, "candidates": [row, dict(row)]})
        self.assertEqual(len(res.prepared), 1)
        self.assertEqual(len(res.rejected), 1)

    def test_load_penalty_increases_with_slope_and_load(self) -> None:
        base_row = {
            "meadow_id": "M-SLP",
            "terrain": "ridge",
            "wind_sector": "W",
            "launch_utc": "2026-06-15T06:00:00Z",
            "lapse_rate_c_per_100m": 1.5,
            "surface_wind_mps": 2.0,
            "shear_index": 0.25,
            "dewpoint_spread_c": 5.0,
            "slope_deg": 6.5,
        }
        light = self.service.prepare_batch({"basket_load_kg": 350.0, "candidates": [base_row]})
        heavy = self.service.prepare_batch({"basket_load_kg": 750.0, "candidates": [base_row]})
        self.assertEqual(light.prepared[0].load_penalty, 0.0)
        self.assertGreater(heavy.prepared[0].load_penalty, 0.5)

    def test_invalid_wind_sector_rejected(self) -> None:
        res = self.service.prepare_batch(
            {
                "basket_load_kg": 400.0,
                "candidates": [
                    {
                        "meadow_id": "M-WIND",
                        "terrain": "basin",
                        "wind_sector": "NNW",
                        "launch_utc": "2026-06-15T06:00:00Z",
                        "lapse_rate_c_per_100m": 1.5,
                        "surface_wind_mps": 2.0,
                        "shear_index": 0.2,
                        "dewpoint_spread_c": 4.5,
                        "slope_deg": 2.0,
                    }
                ],
            }
        )
        self.assertEqual(len(res.prepared), 0)
        self.assertEqual(res.rejected[0].reason_code, "INVALID_UNIT_OR_SENTINEL")


if __name__ == "__main__":
    unittest.main()
