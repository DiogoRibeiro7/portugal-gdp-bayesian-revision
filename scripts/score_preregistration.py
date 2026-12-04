"""Score the pre-registered forecast once Eurostat publishes the rebenchmarked accounts.

Downloads the current Eurostat values into a temporary cache, checks whether
the national-accounts population for the target year has moved onto the
demographic basis, and if it has, scores every registered forecast and writes
``preregistration/score_first_vintage.json``. The first rebenchmarked vintage is
the one the forecast was made for, so an existing score file is never
overwritten.

Exits 0 in every non-error case, so the scheduled workflow stays green while it
waits.

Usage
-----
    python scripts/score_preregistration.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from pt_gdp_bayes.data_sources import fetch_eurostat_series  # noqa: E402
from pt_gdp_bayes.preregistration import (  # noqa: E402
    file_sha256,
    rebenchmark_detected,
    score_forecast,
)

FORECAST_PATH = PROJECT_ROOT / "preregistration" / "forecast_2027-03.json"
CHECKSUM_PATH = PROJECT_ROOT / "preregistration" / "SHA256SUMS"
SCORE_PATH = PROJECT_ROOT / "preregistration" / "score_first_vintage.json"


def latest(dataset: str, cache: Path, year: int, **filters: str) -> float | None:
    frame = fetch_eurostat_series(dataset, value_name="value", cache_dir=cache, **filters)
    rows = frame.loc[frame["year"] == year, "value"]
    return None if rows.empty else float(rows.iloc[0])


def main() -> int:
    if SCORE_PATH.exists():
        print(f"{SCORE_PATH.name} already exists; the first rebenchmarked vintage has been scored.")
        return 0

    recorded = CHECKSUM_PATH.read_text().split()[0]
    if file_sha256(FORECAST_PATH) != recorded:
        print("The forecast file does not match its recorded checksum. Refusing to score an edited forecast.")
        return 1
    document = json.loads(FORECAST_PATH.read_text())
    year = int(document["target_year"])
    previous = int(document["previous_year"])
    demographic = float(document["inputs"]["demographic_population"][str(year)])

    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        na_population_ths = latest("nama_10_pe", cache, year, geo="PT", na_item="POP_NC", unit="THS_PER")
        if na_population_ths is None:
            print(f"Eurostat has no {year} national-accounts population yet.")
            return 0
        na_population = na_population_ths * 1_000.0
        if not rebenchmark_detected(na_population, demographic):
            print(
                f"Not rebenchmarked yet: national-accounts population {na_population:,.0f} "
                f"vs demographic {demographic:,.0f}."
            )
            return 0

        gdp = {y: latest("nama_10_gdp", cache, y, geo="PT", na_item="B1GQ", unit="CP_MEUR")
               for y in (previous, year)}
        pps_pt = latest("nama_10_pc", cache, year, geo="PT", na_item="B1GQ", unit="CP_PPS_EU27_2020_HAB")
        pps_eu = latest("nama_10_pc", cache, year, geo="EU27_2020", na_item="B1GQ", unit="CP_PPS_EU27_2020_HAB")
        outcomes = {
            f"na_population_{year}": na_population,
            f"gdp_{previous}_meur": gdp[previous],
            f"gdp_{year}_meur": gdp[year],
            f"na_employment_{year}_ths": latest("nama_10_a10_e", cache, year, geo="PT", na_item="EMP_DC",
                                                unit="THS_PER", nace_r2="TOTAL"),
            f"na_wages_{year}_meur": latest("nama_10_gdp", cache, year, geo="PT", na_item="D11", unit="CP_MEUR"),
            f"pps_index_{year}": None if not (pps_pt and pps_eu) else pps_pt / pps_eu * 100.0,
            f"nominal_gdp_growth_{year}_pct": None if None in gdp.values()
            else (gdp[year] / gdp[previous] - 1.0) * 100.0,
        }

    rows = score_forecast(document, outcomes)
    SCORE_PATH.write_text(json.dumps(
        {
            "scored_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "forecast_sha256": recorded,
            "outcomes": outcomes,
            "scores": rows,
        },
        indent=1,
    ) + "\n")

    print(f"Rebenchmark detected. Scores written to {SCORE_PATH.relative_to(PROJECT_ROOT)}.")
    for row in rows:
        print(
            f"{row['forecast']:18s} {row['quantity']:30s} outcome {row['outcome']:>14,.2f} "
            f"median {row['median']:>14,.2f} covered {str(row['covered_90']):5s} "
            f"PIT {row['pit']:.2f} QS {row['quantile_score']:,.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
