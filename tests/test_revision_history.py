"""Tests for the rebenchmarking record and the prior sensitivity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pt_gdp_bayes.admin_records import CaptureNuisance, capture_posterior_from_wage_drift, expected_log_drift
from pt_gdp_bayes.revision_history import (
    load_revision_episodes,
    prior_sensitivity,
    reweight_posterior,
    usable_episodes,
)

DATA = Path(__file__).resolve().parents[1] / "data"


def test_no_documented_episode_separates_the_population_effect() -> None:
    # If an episode with a published population effect is added, this fails on
    # purpose: the prior in revision_history should then be built from it.
    episodes = load_revision_episodes(DATA / "revision_episodes.csv")
    assert len(episodes) >= 4
    assert usable_episodes(episodes).empty


def test_every_episode_has_a_source() -> None:
    episodes = load_revision_episodes(DATA / "revision_episodes.csv")
    assert episodes["url"].str.startswith("https://").all()


@pytest.fixture
def result():
    years = np.arange(2014, 2026)
    gap = np.where(years >= 2022, 5e5, 0.0)
    employees = np.full(len(years), 4.4e6)
    share = gap * 0.861 * 0.765 * 0.845 / (employees + gap * 0.861 * 0.765 * 0.845)
    rng = np.random.default_rng(5)
    log_ratio = 0.15 + expected_log_drift(0.5, share, 0.8) + rng.normal(0, 0.006, len(years))
    frame = pd.DataFrame({"year": years, "gap": gap, "na_employees": employees, "log_ratio": log_ratio})
    nuisance = CaptureNuisance(relative_spread=0.0, relative_wage_spread=0.0)
    return capture_posterior_from_wage_drift(frame, nuisance=nuisance, n_draws=2)


def test_a_uniform_prior_leaves_the_posterior_unchanged(result) -> None:
    assert reweight_posterior(result, 1.0, 1.0) == pytest.approx(result.posterior)


def test_a_high_prior_pulls_the_posterior_up(result) -> None:
    table = prior_sensitivity(result).set_index("prior")
    assert table.loc["production-side judgement Beta(4,1)", "mean"] > table.loc["uniform Beta(1,1)", "mean"]
