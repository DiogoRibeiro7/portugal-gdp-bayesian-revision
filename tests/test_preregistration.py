"""Tests for the pre-registered forecast.

``test_frozen_forecast_matches_its_checksum`` is the guard that makes the
pre-registration mean something: any edit to the forecast after it was frozen
fails CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pt_gdp_bayes.preregistration import (
    ForecastInputs,
    build_forecast,
    file_sha256,
    quantile_score,
    rebenchmark_detected,
    score_forecast,
    simulate_rebenchmark,
    write_frozen,
)

PREREGISTRATION = Path(__file__).resolve().parents[1] / "preregistration"


def inputs(routine_sd: float = 0.0) -> ForecastInputs:
    return ForecastInputs(
        gdp_meur={2024: 290_000.0, 2025: 300_000.0},
        na_employment={2024: 5_000_000.0, 2025: 5_100_000.0},
        na_employees={2024: 4_200_000.0, 2025: 4_300_000.0},
        na_wages_meur={2024: 100_000.0, 2025: 105_000.0},
        na_population={2024: 10_000_000.0, 2025: 10_100_000.0},
        demographic_population={2024: 10_600_000.0, 2025: 10_700_000.0},
        published_index=80.0,
        purchasing_power_parity=0.84,
        reference_gdp_pc_pps=40_000.0,
        routine_revision_sd=routine_sd,
    )


def test_frozen_forecast_matches_its_checksum() -> None:
    recorded, name = (PREREGISTRATION / "SHA256SUMS").read_text().split()
    assert file_sha256(PREREGISTRATION / name) == recorded


def test_frozen_forecast_registers_all_four_capture_views() -> None:
    document = json.loads((PREREGISTRATION / "forecast_2027-03.json").read_text())
    assert set(document["forecasts"]) == {"wage_drift_trend", "wage_drift_level", "pure_denominator", "no_capture"}
    assert document["forecasts"]["pure_denominator"]["phi"]["median"] == 1.0


def test_full_capture_leaves_gdp_where_it_is() -> None:
    draws = simulate_rebenchmark(np.ones(2_000), inputs(), target_year=2025, previous_year=2024)
    assert draws["gdp_2025_meur"] == pytest.approx(np.full(2_000, 300_000.0))


def test_no_capture_adds_the_uncounted_workers_output() -> None:
    full = simulate_rebenchmark(np.ones(4_000), inputs(), target_year=2025, previous_year=2024)
    none = simulate_rebenchmark(np.zeros(4_000), inputs(), target_year=2025, previous_year=2024)
    extra = np.mean(none["gdp_2025_meur"]) - np.mean(full["gdp_2025_meur"])
    # 600k residents x ~0.66 employed x 0.8 relative productivity x output per worker
    expected = 600_000 * 0.861 * 0.765 * 0.8 * 300_000.0 / 5_100_000.0
    assert extra == pytest.approx(expected, rel=0.05)


def test_employment_is_revised_up_whatever_capture_is() -> None:
    full = simulate_rebenchmark(np.ones(4_000), inputs(), target_year=2025, previous_year=2024)
    none = simulate_rebenchmark(np.zeros(4_000), inputs(), target_year=2025, previous_year=2024)
    assert np.median(full["na_employment_2025_ths"]) == pytest.approx(np.median(none["na_employment_2025_ths"]))
    assert np.median(full["na_employment_2025_ths"]) > 5_100.0


def test_rebenchmark_detection() -> None:
    assert not rebenchmark_detected(10_804_160, 11_405_627)
    assert rebenchmark_detected(11_390_000, 11_405_627)


def test_quantile_score_is_lowest_at_the_centre() -> None:
    levels = np.round(np.arange(0.01, 1.0, 0.01), 2)
    quantiles = np.linspace(-2, 2, len(levels))
    assert quantile_score(levels, quantiles, 0.0) < quantile_score(levels, quantiles, 1.5)


def test_scoring_and_the_overwrite_guard(tmp_path: Path) -> None:
    document = build_forecast(
        {"half": np.full(1_000, 0.5)}, inputs(routine_sd=0.005), target_year=2025, previous_year=2024,
        created_utc="2026-12-04T00:00:00Z",
    )
    path, checksum = tmp_path / "forecast.json", tmp_path / "SHA256SUMS"
    write_frozen(document, path, checksum)
    with pytest.raises(FileExistsError):
        write_frozen(document, path, checksum)

    median = document["forecasts"]["half"]["quantities"]["gdp_2025_meur"]["quantiles"][49]
    rows = score_forecast(document, {"gdp_2025_meur": median, "not_forecast": 1.0})
    assert len(rows) == 1
    assert rows[0]["pit"] == pytest.approx(0.5, abs=0.01)
    assert rows[0]["covered_90"]
