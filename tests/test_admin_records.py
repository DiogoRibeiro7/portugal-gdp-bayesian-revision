"""Tests for the wage-drift test against social security records.

The test that matters most is
``test_level_model_reads_a_pre_existing_trend_as_capture``: on data with a
drift that predates the population gap and no capture at all, the level model
reports high capture and the trend model does not. That is the reason the
trend model is the default.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pt_gdp_bayes.admin_records import (
    CaptureNuisance,
    capture_posterior_from_wage_drift,
    expected_log_drift,
    headcount_cross_check,
    sample_from_grid,
    uncounted_employee_share,
    wage_drift_frame,
)
from pt_gdp_bayes.data_sources import load_admin_remuneration

DATA = Path(__file__).resolve().parents[1] / "data"

#: Fixed nuisance values so synthetic data can be generated from the identity exactly.
EXACT = CaptureNuisance(relative_spread=0.0, relative_wage_spread=0.0)


def synthetic_frame(phi: float, *, trend_per_year: float, noise_sd: float, seed: int = 3) -> pd.DataFrame:
    years = np.arange(2012, 2026)
    employees = np.linspace(3.8e6, 4.6e6, len(years))
    gap = np.where(years >= 2022, np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3.0e5, 4.9e5, 6.0e5, 6.0e5]), 0.0)
    share = uncounted_employee_share(
        gap, employees,
        working_age_share=EXACT.working_age_share,
        employment_rate=EXACT.employment_rate,
        employee_share=EXACT.employee_share,
    )
    rng = np.random.default_rng(seed)
    log_ratio = (
        0.15
        + trend_per_year * (years - years.mean())
        + expected_log_drift(phi, share, EXACT.relative_wage)
        + rng.normal(0, noise_sd, len(years))
    )
    return pd.DataFrame({"year": years, "gap": gap, "na_employees": employees, "log_ratio": log_ratio})


class TestAdminRemuneration:
    def test_first_release_keeps_published_levels(self) -> None:
        frame = load_admin_remuneration(DATA / "admin_remuneration.csv").set_index("year")
        assert frame.loc[2025, "admin_mean_monthly"] == pytest.approx(1694.0)
        assert frame.loc[2019, "admin_mean_monthly"] == pytest.approx(1276.0)

    def test_derived_years_follow_their_stated_growth(self) -> None:
        frame = load_admin_remuneration(DATA / "admin_remuneration.csv").set_index("year")
        assert frame.loc[2015, "admin_mean_monthly"] == pytest.approx(1505.0 / 1.277)
        assert frame.loc[2018, "admin_mean_monthly"] == pytest.approx(1276.0 / 1.027)

    def test_chained_vintage_carries_later_revisions_back(self) -> None:
        frame = load_admin_remuneration(DATA / "admin_remuneration.csv", vintage="chained").set_index("year")
        assert frame.loc[2024, "admin_mean_monthly"] == pytest.approx(1694.0 / 1.056)
        assert frame.loc[2023, "admin_mean_monthly"] == pytest.approx(1694.0 / 1.056 / 1.063)

    def test_rejects_an_unknown_vintage(self) -> None:
        with pytest.raises(ValueError):
            load_admin_remuneration(DATA / "admin_remuneration.csv", vintage="latest")


class TestIdentity:
    def test_no_gap_means_no_drift(self) -> None:
        assert expected_log_drift(0.0, 0.0, 0.8) == pytest.approx(0.0)
        assert expected_log_drift(1.0, 0.0, 0.8) == pytest.approx(0.0)

    def test_capture_raises_the_drift(self) -> None:
        assert expected_log_drift(1.0, 0.07, 0.8) > expected_log_drift(0.0, 0.07, 0.8)

    def test_without_capture_only_the_composition_effect_remains(self) -> None:
        # Equal wages: the admin average is unchanged, and so is R.
        assert expected_log_drift(0.0, 0.07, 1.0) == pytest.approx(0.0)
        # Lower wages pull the admin average down, so R rises a little.
        assert expected_log_drift(0.0, 0.07, 0.8) == pytest.approx(-np.log(1 - 0.2 * 0.07))

    def test_rejects_shares_outside_the_unit_interval(self) -> None:
        with pytest.raises(ValueError):
            expected_log_drift(0.5, 1.0, 0.8)


class TestPosterior:
    @pytest.mark.parametrize("truth", [0.2, 0.8])
    def test_recovers_capture_from_synthetic_data(self, truth: float) -> None:
        frame = synthetic_frame(truth, trend_per_year=0.005, noise_sd=0.002)
        result = capture_posterior_from_wage_drift(frame, nuisance=EXACT, n_draws=3)
        assert result.q05 <= truth <= result.q95
        assert result.median == pytest.approx(truth, abs=0.2)

    def test_level_model_reads_a_pre_existing_trend_as_capture(self) -> None:
        frame = synthetic_frame(0.0, trend_per_year=0.01, noise_sd=0.002)
        trend = capture_posterior_from_wage_drift(frame, nuisance=EXACT, n_draws=3)
        level = capture_posterior_from_wage_drift(frame, trend=False, nuisance=EXACT, n_draws=3)
        assert trend.median < 0.25
        assert level.median > 0.75
        assert trend.bic < level.bic

    def test_posterior_is_a_distribution_on_the_grid(self) -> None:
        frame = synthetic_frame(0.5, trend_per_year=0.0, noise_sd=0.003)
        result = capture_posterior_from_wage_drift(frame, n_draws=20)
        assert result.posterior.sum() == pytest.approx(1.0)
        assert np.all(result.posterior[(result.phi_grid < 0) | (result.phi_grid > 1)] == 0)
        draws = sample_from_grid(result, 5_000)
        assert np.median(draws) == pytest.approx(result.median, abs=0.05)

    def test_needs_enough_years(self) -> None:
        frame = synthetic_frame(0.5, trend_per_year=0.0, noise_sd=0.003).tail(3)
        with pytest.raises(ValueError):
            capture_posterior_from_wage_drift(frame, n_draws=3)


class TestFrame:
    def test_ratio_and_missing_gap_years(self) -> None:
        wages = pd.DataFrame({"year": [2021, 2022], "na_wages": [1.2e10, 1.3e10], "na_employees": [1e6, 1e6]})
        admin = pd.DataFrame({"year": [2021, 2022], "admin_mean_monthly": [1000.0, 1000.0]})
        gap = pd.DataFrame({"year": [2022], "gap": [5e4]})
        frame = wage_drift_frame(na_wages=wages, admin_remuneration=admin, population_gap=gap)
        assert frame["ratio"].tolist() == pytest.approx([1.0, 1.3e10 / 1e6 / 12_000])
        assert frame["gap"].tolist() == [0.0, 5e4]


def test_headcount_cross_check_arithmetic() -> None:
    employees = pd.DataFrame({"year": [2019, 2023], "na_employees": [4.0e6, 4.2e6]})
    check = headcount_cross_check(admin_growth=0.13, na_employees=employees, start_year=2019, end_year=2023)
    assert check["na_growth"] == pytest.approx(0.05)
    assert check["missing_employees"] == pytest.approx(4.0e6 * 1.13 - 4.2e6)
