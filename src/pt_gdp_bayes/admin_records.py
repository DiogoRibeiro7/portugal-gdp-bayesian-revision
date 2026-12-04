"""Measuring statistical capture with social security records.

The original analysis could not measure statistical capture (*phi*) because
the national-accounts employment count is grossed up on the same population
base that missed the residents. Social security records are not: an employer
declares every job, whether or not the population estimate knows the worker
exists. That gives a test.

The wage-drift identity
-----------------------

Let ``s`` be the share of declared employees that the national-accounts
headcount does not count, ``rho`` their wage relative to the counted employees,
and ``phi`` the share of their wages that the national-accounts wage bill (D11)
records. Then

.. code-block:: text

    admin wage per job          = w * (1 - (1 - rho) * s)
    accounts wage per employee  = k * w * (1 + phi * rho * s / (1 - s))

    R = accounts / (12 * admin) = k * (1 + phi * rho * s / (1 - s)) / (1 - (1 - rho) * s)

With ``phi = 0`` the accounts miss both the workers and their wages, and ``R``
rises only a little, through the lower admin average. With ``phi = 1`` the
wages are in D11 while the workers are not in the headcount, so ``R`` rises by
roughly ``rho * s``. The population gap gives ``s`` year by year, so the size of
the rise identifies ``phi``.

What it cannot separate
-----------------------

``R`` also drifted upwards in 2015-2021, before the population gap opened.
Formalisation of informal work would do that (informal workers are in the
accounts' headcount and wages but enter the admin records only when declared,
at low wages), and so would a rising number of jobs per worker. A level
baseline would attribute that drift to capture. The default model therefore
carries a linear trend, which is identified by the pre-gap years and is the
assumption the result rests on. Both specifications are reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Union

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ArrayLikeFloat = Union[FloatArray, Sequence[float], pd.Series]

#: The national-accounts population is the demographic one up to 2021. The
#: revision opens the gap from 2022 (annual averages).
FIRST_GAP_YEAR = 2022


@dataclass(frozen=True)
class CaptureNuisance:
    """Inputs that turn the population gap into the uncounted employee share.

    Each is a mean with a relative spread, drawn as a Beta so every draw stays
    in [0, 1].
    """

    working_age_share: float = 0.861
    employment_rate: float = 0.765
    employee_share: float = 0.845
    relative_wage: float = 0.80
    relative_spread: float = 0.06
    relative_wage_spread: float = 0.12


@dataclass(frozen=True)
class WageDriftResult:
    """Posterior for wage capture from the wage-drift test."""

    specification: str
    phi_grid: FloatArray
    posterior: FloatArray
    mean: float
    median: float
    q05: float
    q95: float
    prob_above_half: float
    bic: float
    residual_sd: float
    table: pd.DataFrame = field(repr=False)

    def summary(self) -> str:
        return (
            f"{self.specification}: phi = {self.median:.2f} "
            f"(90% interval {self.q05:.2f}-{self.q95:.2f}), P(phi > 0.5) = {self.prob_above_half:.2f}, "
            f"residual sd {self.residual_sd:.4f}, BIC {self.bic:.1f}"
        )


def wage_drift_frame(
    *,
    na_wages: pd.DataFrame,
    admin_remuneration: pd.DataFrame,
    population_gap: pd.DataFrame,
) -> pd.DataFrame:
    """Join the three inputs into one frame and compute ``R`` and ``ln R``.

    Parameters
    ----------
    na_wages:
        ``year``, ``na_wages`` (euro), ``na_employees`` (persons).
    admin_remuneration:
        ``year``, ``admin_mean_monthly`` (euro per job per month).
    population_gap:
        ``year``, ``gap`` (residents the accounts have not counted, annual
        average). Missing years are treated as no gap.
    """

    frame = na_wages.merge(admin_remuneration[["year", "admin_mean_monthly"]], on="year", how="inner")
    frame = frame.merge(population_gap[["year", "gap"]], on="year", how="left")
    frame["gap"] = frame["gap"].fillna(0.0).clip(lower=0.0)
    frame = frame.dropna(subset=["na_wages", "na_employees", "admin_mean_monthly"])
    frame["na_wage_per_employee"] = frame["na_wages"] / frame["na_employees"]
    frame["admin_annual_per_job"] = 12.0 * frame["admin_mean_monthly"]
    frame["ratio"] = frame["na_wage_per_employee"] / frame["admin_annual_per_job"]
    frame["log_ratio"] = np.log(frame["ratio"])
    return frame.sort_values("year").reset_index(drop=True)


def uncounted_employee_share(
    gap: ArrayLikeFloat,
    na_employees: ArrayLikeFloat,
    *,
    working_age_share: float,
    employment_rate: float,
    employee_share: float,
) -> FloatArray:
    """Share of all declared employees that the accounts' headcount misses."""

    gap_arr = np.asarray(gap, dtype=float)
    employees = np.asarray(na_employees, dtype=float)
    uncounted = gap_arr * working_age_share * employment_rate * employee_share
    return uncounted / (employees + uncounted)


def expected_log_drift(phi: ArrayLikeFloat, share: ArrayLikeFloat, relative_wage: float) -> FloatArray:
    """``ln R`` relative to its no-gap level, from the identity in the module docstring."""

    phi_arr = np.asarray(phi, dtype=float)
    s = np.asarray(share, dtype=float)
    if np.any(s < 0) or np.any(s >= 1):
        raise ValueError("share must lie in [0, 1)")
    if not 0 < relative_wage <= 2:
        raise ValueError("relative_wage must be positive")
    numerator = 1.0 + phi_arr * relative_wage * s / (1.0 - s)
    denominator = 1.0 - (1.0 - relative_wage) * s
    return np.log(numerator / denominator)



def _design(years: FloatArray, trend: bool) -> FloatArray:
    centred = years - years.mean()
    return np.column_stack([np.ones_like(centred), centred]) if trend else np.ones((len(years), 1))


def _rss_after_projection(y: FloatArray, X: FloatArray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(resid @ resid)


def _draw_beta(mean: float, relative_sd: float, size: int, rng: np.random.Generator) -> FloatArray:
    if relative_sd == 0:
        return np.full(size, mean)
    var = (mean * relative_sd) ** 2
    limit = mean * (1 - mean)
    var = min(var, 0.99 * limit)
    conc = limit / var - 1.0
    return rng.beta(mean * conc, (1 - mean) * conc, size=size)


def capture_posterior_from_wage_drift(
    frame: pd.DataFrame,
    *,
    trend: bool = True,
    nuisance: CaptureNuisance = CaptureNuisance(),
    prior: FloatArray | None = None,
    phi_grid: FloatArray | None = None,
    n_draws: int = 2_000,
    random_seed: int = 7,
) -> WageDriftResult:
    """Grid posterior for wage capture *phi*.

    The model is ``ln R_t = a + b * t + drift_t(phi) + e_t`` (``b = 0`` without
    the trend), with flat priors on ``a`` and ``b`` and a Jeffreys prior on the
    residual scale. Integrating those out gives a likelihood in *phi* proportional
    to ``RSS(phi) ** (-(n - k) / 2)``, where ``RSS`` is the residual sum of
    squares after projecting ``ln R - drift(phi)`` on the intercept and trend.
    The uncounted share and the relative wage are uncertain, so the likelihood is
    averaged over draws of them.

    The grid runs past [0, 1] on purpose: a posterior piling up outside the
    admissible range is evidence against the specification, and truncating would
    hide it. The prior is zero outside [0, 1] unless one is passed.
    """

    if phi_grid is None:
        phi_grid = np.linspace(-0.5, 1.5, 401)
    phi_grid = np.asarray(phi_grid, dtype=float)
    if prior is None:
        prior = ((phi_grid >= 0) & (phi_grid <= 1)).astype(float)
    prior = np.asarray(prior, dtype=float)
    if prior.shape != phi_grid.shape:
        raise ValueError("prior must have one value per grid point")

    years = frame["year"].to_numpy(dtype=float)
    y = frame["log_ratio"].to_numpy(dtype=float)
    X = _design(years, trend)
    n, k = X.shape
    if n - k < 2:
        raise ValueError("too few years for this specification")

    rng = np.random.default_rng(random_seed)
    working_age = _draw_beta(nuisance.working_age_share, nuisance.relative_spread, n_draws, rng)
    employment = _draw_beta(nuisance.employment_rate, nuisance.relative_spread, n_draws, rng)
    employee = _draw_beta(nuisance.employee_share, nuisance.relative_spread, n_draws, rng)
    relative_wage = _draw_beta(nuisance.relative_wage, nuisance.relative_wage_spread, n_draws, rng)

    gap = frame["gap"].to_numpy(dtype=float)
    employees = frame["na_employees"].to_numpy(dtype=float)

    log_like = np.empty((n_draws, len(phi_grid)))
    for d in range(n_draws):
        share = uncounted_employee_share(
            gap, employees,
            working_age_share=working_age[d], employment_rate=employment[d], employee_share=employee[d],
        )
        for j, phi in enumerate(phi_grid):
            rss = _rss_after_projection(y - expected_log_drift(phi, share, relative_wage[d]), X)
            log_like[d, j] = -0.5 * (n - k) * np.log(rss)

    # Average the likelihood (not the log-likelihood) over the nuisance draws.
    shift = log_like.max()
    likelihood = np.exp(log_like - shift).mean(axis=0)
    unnormalised = likelihood * prior
    if unnormalised.sum() <= 0:
        raise ValueError("prior and likelihood do not overlap on the grid")
    posterior = unnormalised / unnormalised.sum()
    cdf = np.cumsum(posterior)

    def quantile(q: float) -> float:
        return float(np.interp(q, cdf, phi_grid))

    # Fit statistics at the posterior median and the central nuisance values.
    central_share = uncounted_employee_share(
        gap, employees,
        working_age_share=nuisance.working_age_share,
        employment_rate=nuisance.employment_rate,
        employee_share=nuisance.employee_share,
    )
    median = quantile(0.5)
    target = y - expected_log_drift(median, central_share, nuisance.relative_wage)
    beta, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ beta
    rss = float(resid @ resid)
    residual_sd = float(np.sqrt(rss / (n - k)))
    # One more parameter (phi) than the design matrix carries.
    bic = float(n * np.log(rss / n) + (k + 1) * np.log(n))

    columns = [c for c in ("year", "gap", "na_employees", "ratio", "log_ratio") if c in frame.columns]
    table = frame[columns].copy()
    table["uncounted_share"] = central_share
    table["drift_phi0"] = expected_log_drift(0.0, central_share, nuisance.relative_wage)
    table["drift_phi1"] = expected_log_drift(1.0, central_share, nuisance.relative_wage)
    table["fitted"] = X @ beta + expected_log_drift(median, central_share, nuisance.relative_wage)
    table["residual"] = resid

    return WageDriftResult(
        specification="trend" if trend else "level",
        phi_grid=phi_grid,
        posterior=posterior,
        mean=float(np.sum(phi_grid * posterior)),
        median=median,
        q05=quantile(0.05),
        q95=quantile(0.95),
        prob_above_half=float(posterior[phi_grid > 0.5].sum()),
        bic=bic,
        residual_sd=residual_sd,
        table=table,
    )


def sample_from_grid(result: WageDriftResult, n_samples: int, random_seed: int = 11) -> FloatArray:
    """Draw *phi* from a grid posterior, jittered within each grid cell."""

    rng = np.random.default_rng(random_seed)
    idx = rng.choice(len(result.phi_grid), size=n_samples, p=result.posterior)
    step = float(np.diff(result.phi_grid).mean())
    return result.phi_grid[idx] + rng.uniform(-step / 2, step / 2, size=n_samples)


def headcount_cross_check(
    *,
    admin_growth: float,
    na_employees: pd.DataFrame,
    start_year: int,
    end_year: int,
) -> dict[str, float]:
    """Employees in the social security records that the accounts' headcount lacks.

    ``admin_growth`` is the growth of employees registered with Social Security
    between ``start_year`` and ``end_year``. Applying it to the accounts'
    starting headcount and subtracting the accounts' end headcount gives the
    employees the accounts would need to match the records. It overstates the
    gap a little, because public servants hired since 2006 join Social Security
    instead of the closed CGA scheme, and formalisation adds declared jobs that
    were already counted as informal.
    """

    rows = na_employees.set_index("year")["na_employees"]
    start, end = float(rows.loc[start_year]), float(rows.loc[end_year])
    implied_end = start * (1.0 + admin_growth)
    return {
        "na_growth": end / start - 1.0,
        "admin_growth": admin_growth,
        "missing_employees": implied_end - end,
    }


def wage_drift_sensitivity(
    frames: dict[str, pd.DataFrame],
    *,
    n_draws: int = 600,
) -> pd.DataFrame:
    """Re-estimate *phi* under the alternatives the result could depend on.

    ``frames`` maps a label for the admin series vintage to its wage-drift
    frame. For each it runs the trend model as specified, without the two
    derived pre-gap years, with the relative wage at 0.7 and 0.9, with a gap
    shifted one year earlier as a placebo, and the level model.
    """

    rows: list[dict[str, object]] = []

    def record(label: str, vintage: str, result: WageDriftResult) -> None:
        rows.append(
            {
                "vintage": vintage,
                "variant": label,
                "median": result.median,
                "q05": result.q05,
                "q95": result.q95,
                "prob_above_half": result.prob_above_half,
                "residual_sd": result.residual_sd,
                "bic": result.bic,
            }
        )

    for vintage, frame in frames.items():
        record("trend (baseline)", vintage, capture_posterior_from_wage_drift(frame, n_draws=n_draws))
        published = frame.loc[frame["year"] >= 2019].reset_index(drop=True)
        record("trend, published years only", vintage,
               capture_posterior_from_wage_drift(published, n_draws=n_draws))
        for rho in (0.7, 0.9):
            record(f"trend, relative wage {rho}", vintage, capture_posterior_from_wage_drift(
                frame, n_draws=n_draws, nuisance=CaptureNuisance(relative_wage=rho)))
        shifted = frame.copy()
        shifted["gap"] = shifted["gap"].shift(-1).fillna(shifted["gap"].iloc[-1])
        record("placebo: gap one year earlier", vintage,
               capture_posterior_from_wage_drift(shifted, n_draws=n_draws))
        record("level (no trend)", vintage,
               capture_posterior_from_wage_drift(frame, trend=False, n_draws=n_draws))
    return pd.DataFrame(rows)
