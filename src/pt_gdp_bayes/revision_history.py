"""What earlier rebenchmarkings say about statistical capture, and how much the prior matters.

The idea was to learn *phi* from history: every time a statistics office has
moved its national accounts onto a revised population, the GDP revision that
the population caused is an observed capture. In practice offices bundle the
population effect with everything else in a benchmark revision (new sources,
new methods, dwelling counts that arrive with the same census), so the effect
is almost never published on its own. ``data/revision_episodes.csv`` records the
episodes checked and what each one does and does not state.

None of them separates the population effect, so history cannot supply an
informative prior. The module therefore does two smaller things: it keeps the
episode record in the repository, so the gap is documented rather than assumed,
and it shows how far the conclusion moves under different priors, so a reader
can see how much of the answer is data and how much is the prior.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from .admin_records import WageDriftResult

FloatArray = NDArray[np.float64]

#: Priors compared in :func:`prior_sensitivity`. The last one encodes the
#: original README's judgement that production-side compilation makes capture
#: high (mean 0.8); it is there to show what that judgement does to the answer,
#: not because history supports it.
PRIORS: dict[str, tuple[float, float]] = {
    "uniform Beta(1,1)": (1.0, 1.0),
    "centred Beta(2,2)": (2.0, 2.0),
    "production-side judgement Beta(4,1)": (4.0, 1.0),
}


def load_revision_episodes(path: str | Path) -> pd.DataFrame:
    """Load the documented rebenchmarking episodes."""

    frame = pd.read_csv(path)
    required = {"country", "episode", "reference_year", "population_effect_separable", "source", "url"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return frame


def usable_episodes(episodes: pd.DataFrame) -> pd.DataFrame:
    """Episodes that state the GDP effect of the population revision on its own."""

    return episodes.loc[episodes["population_effect_separable"].astype(str).str.lower() == "yes"]


def reweight_posterior(result: WageDriftResult, alpha: float, beta: float) -> FloatArray:
    """Swap the uniform prior on [0, 1] behind ``result`` for a Beta(alpha, beta) prior."""

    grid = result.phi_grid
    inside = (grid >= 0) & (grid <= 1)
    density = np.zeros_like(grid)
    density[inside] = stats.beta.pdf(np.clip(grid[inside], 1e-9, 1 - 1e-9), alpha, beta)
    weights = result.posterior * density
    if weights.sum() <= 0:
        raise ValueError("prior has no mass where the likelihood does")
    return weights / weights.sum()


def _summary(grid: FloatArray, posterior: FloatArray) -> dict[str, float]:
    cdf = np.cumsum(posterior)
    return {
        "median": float(np.interp(0.5, cdf, grid)),
        "q05": float(np.interp(0.05, cdf, grid)),
        "q95": float(np.interp(0.95, cdf, grid)),
        "mean": float(np.sum(grid * posterior)),
    }


def prior_sensitivity(result: WageDriftResult, priors: dict[str, tuple[float, float]] = PRIORS) -> pd.DataFrame:
    """Prior mean, posterior summary and prior-to-posterior shift for each prior."""

    rows = []
    for name, (a, b) in priors.items():
        posterior = reweight_posterior(result, a, b)
        summary = _summary(result.phi_grid, posterior)
        rows.append({"prior": name, "prior_mean": a / (a + b), **summary})
    return pd.DataFrame(rows)
