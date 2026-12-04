"""A forecast of the March 2027 rebenchmark, written down before it happens.

INE has scheduled the revision of the 2021-2026 national accounts onto the June
2026 population for March 2027. That revision will show how much of the
uncounted residents' output the accounts were missing, which is *phi*
measured directly. Everything in this project that estimates *phi* can be
scored against it, but only if the forecast is fixed before the outcome is
known. This module builds that forecast, stores it with a hash so any later edit
is visible, and scores it once Eurostat publishes the rebenchmarked series.

Four forecasts are registered side by side:

``wage_drift_trend``
    The primary forecast: *phi* from the wage-drift test with a pre-existing
    trend (:mod:`pt_gdp_bayes.admin_records`).
``wage_drift_level``
    The same test without the trend. The two disagree, and the outcome will say
    which specification was right.
``pure_denominator``
    *phi* = 1: GDP unchanged, only the population moves (the viral 77% claim).
``no_capture``
    *phi* = 0: GDP revised up by the full output of the uncounted workers.

Each forecast is a set of quantiles for quantities Eurostat will publish after
the rebenchmark. The quantities that do not depend on *phi* (population and
employment) are there to check that the rebenchmark happened the way the model
assumes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

QUANTILE_LEVELS = np.round(np.arange(0.01, 1.0, 0.01), 2)

#: The rebenchmark is detected when the national-accounts population for the
#: target year moves to within this distance of the demographic population.
REBENCHMARK_TOLERANCE = 0.015


@dataclass(frozen=True)
class ForecastInputs:
    """Published values the forecast is built from, as of the freeze date."""

    gdp_meur: dict[int, float]
    na_employment: dict[int, float]
    na_employees: dict[int, float]
    na_wages_meur: dict[int, float]
    na_population: dict[int, float]
    demographic_population: dict[int, float]
    published_index: float
    purchasing_power_parity: float
    reference_gdp_pc_pps: float
    working_age_share: float = 0.861
    employment_rate: float = 0.765
    employee_share: float = 0.845
    relative_productivity: float = 0.80
    relative_wage: float = 0.80
    #: Level noise from everything else the March revision brings (new source
    #: data, routine updates). An assumption, stated rather than estimated.
    routine_revision_sd: float = 0.005

    def gap(self, year: int) -> float:
        return max(0.0, self.demographic_population[year] - self.na_population[year])


def _beta(mean: float, relative_sd: float, size: int, rng: np.random.Generator) -> FloatArray:
    var = min((mean * relative_sd) ** 2, 0.99 * mean * (1 - mean))
    conc = mean * (1 - mean) / var - 1.0
    return rng.beta(mean * conc, (1 - mean) * conc, size=size)


def simulate_rebenchmark(
    phi: FloatArray,
    inputs: ForecastInputs,
    *,
    target_year: int,
    previous_year: int,
    random_seed: int = 2027,
) -> dict[str, FloatArray]:
    """Draw the rebenchmarked quantities for each draw of *phi*.

    For each year the uncounted workers are ``gap * working_age_share *
    employment_rate``. Their output, at ``relative_productivity`` times the
    accounts' output per worker, is added to GDP in proportion ``1 - phi``.
    Employment gains the workers whatever *phi* is, because the Labour Force
    Survey is reweighted onto the new population. The wage bill gains the
    uncounted employees' wages in proportion ``1 - phi``.
    """

    phi = np.asarray(phi, dtype=float)
    n = phi.size
    rng = np.random.default_rng(random_seed)
    working_age = _beta(inputs.working_age_share, 0.06, n, rng)
    employment_rate = _beta(inputs.employment_rate, 0.06, n, rng)
    employee_share = _beta(inputs.employee_share, 0.06, n, rng)
    productivity = rng.lognormal(np.log(inputs.relative_productivity), 0.12, n)
    relative_wage = rng.lognormal(np.log(inputs.relative_wage), 0.12, n)
    # How the reweighted survey allocates the added residents to employment.
    allocation = rng.lognormal(0.0, 0.15, n)
    common_noise = rng.normal(0.0, inputs.routine_revision_sd, n)

    out: dict[str, FloatArray] = {}
    gdp_new: dict[int, FloatArray] = {}
    for year in (previous_year, target_year):
        workers = inputs.gap(year) * working_age * employment_rate
        output_per_worker = inputs.gdp_meur[year] / inputs.na_employment[year]
        extra = (1.0 - phi) * workers * output_per_worker * productivity
        year_noise = rng.normal(0.0, inputs.routine_revision_sd / 2, n)
        gdp_new[year] = (inputs.gdp_meur[year] + extra) * (1.0 + common_noise + year_noise)
        out[f"gdp_{year}_meur"] = gdp_new[year]

    year = target_year
    workers = inputs.gap(year) * working_age * employment_rate
    out[f"na_employment_{year}_ths"] = (inputs.na_employment[year] + workers * allocation) / 1_000.0
    wage_per_employee = inputs.na_wages_meur[year] / inputs.na_employees[year]
    uncounted_employees = workers * employee_share
    out[f"na_wages_{year}_meur"] = (
        inputs.na_wages_meur[year] + (1.0 - phi) * uncounted_employees * wage_per_employee * relative_wage
    ) * (1.0 + rng.normal(0.0, inputs.routine_revision_sd, n))
    population = inputs.demographic_population[year] * (1.0 + rng.normal(0.0, 0.002, n))
    out[f"na_population_{year}"] = population
    # PPP and the EU reference are held at their current values; their own
    # updates are folded into a small extra noise term.
    out[f"pps_index_{year}"] = (
        gdp_new[year] * 1e6 / population / inputs.purchasing_power_parity / inputs.reference_gdp_pc_pps * 100.0
    ) * (1.0 + rng.normal(0.0, inputs.routine_revision_sd, n))
    out[f"nominal_gdp_growth_{year}_pct"] = (gdp_new[year] / gdp_new[previous_year] - 1.0) * 100.0
    return out


def summarise_draws(draws: dict[str, FloatArray]) -> dict[str, dict[str, object]]:
    """Quantiles at 1% steps plus the mean, for each forecast quantity."""

    return {
        name: {
            "mean": float(np.mean(values)),
            "quantile_levels": QUANTILE_LEVELS.tolist(),
            "quantiles": np.quantile(values, QUANTILE_LEVELS).round(6).tolist(),
        }
        for name, values in draws.items()
    }


def build_forecast(
    phi_draws: dict[str, FloatArray],
    inputs: ForecastInputs,
    *,
    target_year: int,
    previous_year: int,
    created_utc: str,
    notes: dict[str, str] | None = None,
) -> dict[str, object]:
    """Assemble the forecast document for every registered *phi* distribution."""

    forecasts = {}
    for name, phi in phi_draws.items():
        draws = simulate_rebenchmark(phi, inputs, target_year=target_year, previous_year=previous_year)
        forecasts[name] = {
            "phi": {
                "mean": float(np.mean(phi)),
                "q05": float(np.quantile(phi, 0.05)),
                "median": float(np.median(phi)),
                "q95": float(np.quantile(phi, 0.95)),
            },
            "quantities": summarise_draws(draws),
        }
    return {
        "event": "INE rebenchmark of the 2021-2026 national accounts onto the June 2026 population",
        "expected": "March 2027 (INE), then Eurostat",
        "created_utc": created_utc,
        "target_year": target_year,
        "previous_year": previous_year,
        "inputs": {
            "gdp_meur": inputs.gdp_meur,
            "na_employment": inputs.na_employment,
            "na_employees": inputs.na_employees,
            "na_wages_meur": inputs.na_wages_meur,
            "na_population": inputs.na_population,
            "demographic_population": inputs.demographic_population,
            "published_index": inputs.published_index,
            "purchasing_power_parity": inputs.purchasing_power_parity,
            "reference_gdp_pc_pps": inputs.reference_gdp_pc_pps,
            "working_age_share": inputs.working_age_share,
            "employment_rate": inputs.employment_rate,
            "employee_share": inputs.employee_share,
            "relative_productivity": inputs.relative_productivity,
            "relative_wage": inputs.relative_wage,
            "routine_revision_sd": inputs.routine_revision_sd,
        },
        "notes": notes or {},
        "forecasts": forecasts,
    }


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_frozen(document: dict[str, object], path: str | Path, checksum_path: str | Path) -> str:
    """Write the forecast once and record its hash. Refuses to overwrite."""

    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; a pre-registered forecast is not rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1, sort_keys=False) + "\n")
    digest = file_sha256(path)
    Path(checksum_path).write_text(f"{digest}  {path.name}\n")
    return digest


def rebenchmark_detected(na_population: float, demographic_population: float,
                         tolerance: float = REBENCHMARK_TOLERANCE) -> bool:
    """True once the accounts' population sits on the demographic basis."""

    return abs(na_population / demographic_population - 1.0) <= tolerance


def _cdf_at(levels: FloatArray, quantiles: FloatArray, value: float) -> float:
    if value <= quantiles[0]:
        return float(levels[0] / 2)
    if value >= quantiles[-1]:
        return float(1 - (1 - levels[-1]) / 2)
    return float(np.interp(value, quantiles, levels))


def quantile_score(levels: FloatArray, quantiles: FloatArray, value: float) -> float:
    """Average pinball loss over the stored quantiles, times two (approximates the CRPS)."""

    levels = np.asarray(levels, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    diff = value - quantiles
    loss = np.where(diff >= 0, levels * diff, (levels - 1) * diff)
    return float(2.0 * loss.mean())


def score_forecast(document: dict[str, object], outcomes: dict[str, float]) -> list[dict[str, object]]:
    """Score every registered forecast against the published outcomes.

    Returns one row per forecast and quantity with the probability integral
    transform, whether the 90% interval covered the outcome and the quantile
    score (lower is better; comparable across forecasts of the same quantity).
    """

    rows: list[dict[str, object]] = []
    for name, forecast in document["forecasts"].items():  # type: ignore[union-attr]
        for quantity, spec in forecast["quantities"].items():
            if quantity not in outcomes or outcomes[quantity] is None:
                continue
            levels = np.asarray(spec["quantile_levels"], dtype=float)
            quantiles = np.asarray(spec["quantiles"], dtype=float)
            value = float(outcomes[quantity])
            q05 = float(np.interp(0.05, levels, quantiles))
            q95 = float(np.interp(0.95, levels, quantiles))
            rows.append(
                {
                    "forecast": name,
                    "quantity": quantity,
                    "outcome": value,
                    "median": float(np.interp(0.5, levels, quantiles)),
                    "q05": q05,
                    "q95": q95,
                    "covered_90": bool(q05 <= value <= q95),
                    "pit": _cdf_at(levels, quantiles, value),
                    "quantile_score": quantile_score(levels, quantiles, value),
                }
            )
    return rows
