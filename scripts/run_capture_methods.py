"""Estimate statistical capture from social security records, and pre-register the March 2027 forecast.

Runs the three capture methods added after the original analysis:

1. the wage-drift test against social security records (``admin_records``),
2. the revision-history record and the prior sensitivity (``revision_history``),
3. the pre-registered forecast of the March 2027 rebenchmark (``preregistration``).

Writes tables to ``outputs/``. With ``--freeze`` it also writes
``preregistration/forecast_2027-03.json`` and its checksum, once: an existing
forecast is never overwritten.

Usage
-----
    python scripts/run_capture_methods.py
    python scripts/run_capture_methods.py --freeze
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from pt_gdp_bayes.admin_records import (  # noqa: E402
    FIRST_GAP_YEAR,
    CaptureNuisance,
    capture_posterior_from_wage_drift,
    headcount_cross_check,
    sample_from_grid,
    wage_drift_frame,
    wage_drift_sensitivity,
)
from pt_gdp_bayes.data_sources import (  # noqa: E402
    default_cache_dir,
    fetch_eurostat_national_accounts_employment,
    fetch_eurostat_national_accounts_population,
    fetch_eurostat_national_accounts_wages,
    fetch_eurostat_population,
    fetch_eurostat_pps_inputs,
    fetch_oecd_employment_rate_by_birthplace,
    get_known_value,
    load_admin_remuneration,
    load_known_observations,
)
from pt_gdp_bayes.preregistration import ForecastInputs, build_forecast, write_frozen  # noqa: E402
from pt_gdp_bayes.reconciliation import derive_purchasing_power_parity  # noqa: E402
from pt_gdp_bayes.revision_history import (  # noqa: E402
    load_revision_episodes,
    prior_sensitivity,
    usable_episodes,
)

TARGET_YEAR = 2025
PREVIOUS_YEAR = 2024
FORECAST_PATH = PROJECT_ROOT / "preregistration" / "forecast_2027-03.json"
CHECKSUM_PATH = PROJECT_ROOT / "preregistration" / "SHA256SUMS"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-download every series")
    parser.add_argument("--freeze", action="store_true", help="write the pre-registered forecast")
    parser.add_argument("--draws", type=int, default=2_000, help="nuisance draws for the wage-drift test")
    return parser.parse_args()


def value(frame: pd.DataFrame, column: str, year: int) -> float:
    rows = frame.loc[frame["year"] == year, column]
    if rows.empty or pd.isna(rows.iloc[0]):
        raise ValueError(f"{column} has no value for {year}; refresh the cache")
    return float(rows.iloc[0])


def main() -> None:
    args = parse_args()
    cache = default_cache_dir(PROJECT_ROOT)
    observations = load_known_observations(PROJECT_ROOT / "data" / "known_observations.csv")

    wages = fetch_eurostat_national_accounts_wages(cache_dir=cache, refresh=args.refresh)
    employment = fetch_eurostat_national_accounts_employment(cache_dir=cache, refresh=args.refresh)
    population = fetch_eurostat_population(cache_dir=cache, refresh=args.refresh).merge(
        fetch_eurostat_national_accounts_population(cache_dir=cache, refresh=args.refresh), on="year"
    )
    population["gap"] = np.where(
        population["year"] >= FIRST_GAP_YEAR, population["population_avg"] - population["na_population"], 0.0
    )
    migrant = fetch_oecd_employment_rate_by_birthplace("PRT", cache_dir=cache, refresh=args.refresh)
    employment_rate = float(migrant.loc[migrant["year"] >= 2022, "foreign_born"].mean()) / 100.0
    nuisance = CaptureNuisance(
        working_age_share=get_known_value(observations, "migrant_working_age_share", TARGET_YEAR),
        employment_rate=employment_rate,
        relative_wage=get_known_value(observations, "migrant_relative_productivity", TARGET_YEAR),
    )

    # --- Method 1: wage drift against social security records ----------------
    frames = {
        vintage: wage_drift_frame(
            na_wages=wages,
            admin_remuneration=load_admin_remuneration(PROJECT_ROOT / "data" / "admin_remuneration.csv",
                                                       vintage=vintage),
            population_gap=population,
        )
        for vintage in ("first_release", "chained")
    }
    trend = capture_posterior_from_wage_drift(frames["first_release"], nuisance=nuisance, n_draws=args.draws)
    level = capture_posterior_from_wage_drift(
        frames["first_release"], trend=False, nuisance=nuisance, n_draws=args.draws
    )
    sensitivity = wage_drift_sensitivity(frames, n_draws=max(300, args.draws // 4))
    cross_check = headcount_cross_check(
        admin_growth=get_known_value(observations, "ss_registered_employees_growth_2019_2023", 2023),
        na_employees=wages,
        start_year=2019,
        end_year=2023,
    )

    print("=" * 78)
    print("METHOD 1. WAGE DRIFT AGAINST SOCIAL SECURITY RECORDS")
    print("=" * 78)
    print(trend.summary())
    print(level.summary())
    print(f"BIC difference (level - trend): {level.bic - trend.bic:+.1f}; positive favours the trend model.")
    print(
        f"Headcount cross-check 2019-2023: employees registered with Social Security "
        f"+{cross_check['admin_growth'] * 100:.1f}%, national-accounts employees "
        f"+{cross_check['na_growth'] * 100:.1f}%, a gap of {cross_check['missing_employees']:,.0f} employees."
    )
    print(sensitivity.round(3).to_string(index=False))

    # --- Method 4: what history says, and what the prior does ---------------
    episodes = load_revision_episodes(PROJECT_ROOT / "data" / "revision_episodes.csv")
    priors = prior_sensitivity(trend)
    print()
    print("=" * 78)
    print("METHOD 4. EARLIER REBENCHMARKINGS AND PRIOR SENSITIVITY")
    print("=" * 78)
    print(
        f"{len(episodes)} episodes documented, {len(usable_episodes(episodes))} with the population "
        f"effect on GDP stated separately. History cannot supply an informative prior."
    )
    print(priors.round(3).to_string(index=False))

    outputs = PROJECT_ROOT / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    trend.table.to_csv(outputs / "wage_drift_table.csv", index=False)
    pd.DataFrame({"phi": trend.phi_grid, "posterior_trend": trend.posterior,
                  "posterior_level": level.posterior}).to_csv(outputs / "wage_drift_posterior.csv", index=False)
    sensitivity.to_csv(outputs / "wage_drift_sensitivity.csv", index=False)
    priors.to_csv(outputs / "prior_sensitivity.csv", index=False)

    # --- Method 5: the pre-registered forecast --------------------------------
    pps = fetch_eurostat_pps_inputs("PT", cache_dir=cache, refresh=args.refresh)
    target = pps.loc[pps["year"] == TARGET_YEAR].iloc[0]
    years = (PREVIOUS_YEAR, TARGET_YEAR)
    inputs = ForecastInputs(
        gdp_meur={y: value(pps, "gdp_meur", y) for y in years},
        na_employment={y: value(employment, "na_employment", y) for y in years},
        na_employees={y: value(wages, "na_employees", y) for y in years},
        na_wages_meur={y: value(wages, "na_wages", y) / 1e6 for y in years},
        na_population={y: value(population, "na_population", y) for y in years},
        demographic_population={y: value(population, "population_avg", y) for y in years},
        published_index=float(target["published_index"]),
        purchasing_power_parity=derive_purchasing_power_parity(
            gdp_pc_eur=float(target["gdp_pc_eur"]), gdp_pc_pps=float(target["gdp_pc_pps"])
        ),
        reference_gdp_pc_pps=float(target["eu_gdp_pc_pps"]),
        working_age_share=nuisance.working_age_share,
        employment_rate=nuisance.employment_rate,
        relative_productivity=get_known_value(observations, "migrant_relative_productivity", TARGET_YEAR),
        relative_wage=nuisance.relative_wage,
    )
    n = 20_000
    phi_draws = {
        "wage_drift_trend": np.clip(sample_from_grid(trend, n), 0.0, 1.0),
        "wage_drift_level": np.clip(sample_from_grid(level, n), 0.0, 1.0),
        "pure_denominator": np.ones(n),
        "no_capture": np.zeros(n),
    }
    document = build_forecast(
        phi_draws, inputs, target_year=TARGET_YEAR, previous_year=PREVIOUS_YEAR,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        notes={
            "primary": "wage_drift_trend",
            "phi": "share of the uncounted residents' output (proxied by their wages) already in the accounts",
            "scoring": "scripts/score_preregistration.py, run monthly by .github/workflows/score-preregistration.yml",
        },
    )

    print()
    print("=" * 78)
    print("METHOD 5. FORECAST OF THE MARCH 2027 REBENCHMARK")
    print("=" * 78)
    for name, forecast in document["forecasts"].items():
        quantities = forecast["quantities"]
        def band(key: str, fmt: str = "{:,.1f}") -> str:
            q = quantities[key]["quantiles"]
            return f"{fmt.format(q[49])} [{fmt.format(q[4])}, {fmt.format(q[94])}]"
        print(
            f"{name:18s} phi {forecast['phi']['median']:.2f} | GDP {TARGET_YEAR} "
            f"{band(f'gdp_{TARGET_YEAR}_meur', '{:,.0f}')} M EUR | index {band(f'pps_index_{TARGET_YEAR}')}"
        )

    if args.freeze:
        digest = write_frozen(document, FORECAST_PATH, CHECKSUM_PATH)
        print(f"\nForecast frozen at {FORECAST_PATH.relative_to(PROJECT_ROOT)} (sha256 {digest[:16]}...)")


if __name__ == "__main__":
    main()
