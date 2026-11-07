"""Download ERA5 daily statistics on a global 1-degree grid, 1979-2020, one file per variable and month.

Files go to data/raw/era5_daily/<name>_<year>_<month>.nc. Finished files are skipped, so the script can be stopped and
started again. Usage: python scripts/download_era5_daily.py [name ...] [--reverse]  (default: all three series;
--reverse walks the months backwards, so two workers per series meet in the middle)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cdsapi

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "era5_daily"
YEARS = list(range(1990, 2021)) + list(range(1979, 1990))   # most DOSE observations first
DATASET = "derived-era5-single-levels-daily-statistics"
SERIES = {
    "tmean": ("2m_temperature", "daily_mean"),
    "tmax": ("2m_temperature", "daily_maximum"),
    "precip": ("total_precipitation", "daily_mean"),   # mean hourly accumulation; x 24 x 1000 = mm per day
}


def log(name: str, message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with (OUT / f"download_{name}.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def main(names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(quiet=True, progress=False)
    for name in names:
        variable, statistic = SERIES[name]
        # the service refuses a whole year in one request; one month per request stays within its cost limit
        months = [(y, m) for y in YEARS for m in range(1, 13)]
        for year, month in (months[::-1] if REVERSE else months):   # a second worker starts from the end
            target = OUT / f"{name}_{year}_{month:02d}.nc"
            if target.exists() and target.stat().st_size > 0:
                continue
            request = {"product_type": "reanalysis", "variable": [variable], "year": str(year),
                       "month": [f"{month:02d}"], "day": [f"{d:02d}" for d in range(1, 32)],
                       "daily_statistic": statistic, "time_zone": "utc+00:00", "frequency": "1_hourly",
                       "grid": [1.0, 1.0]}
            for attempt in range(1, 6):
                part = target.with_suffix(f".{os.getpid()}.part")
                try:
                    log(name, f"start {target.name} (attempt {attempt})")
                    client.retrieve(DATASET, request).download(str(part))
                    part.replace(target)
                    log(name, f"done {target.name} {target.stat().st_size} bytes")
                    break
                except Exception as error:  # the service fails transiently; retry, then move on
                    log(name, f"failed {target.name}: {error}")
                    time.sleep(60 * attempt)


REVERSE = "--reverse" in sys.argv

if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")] or list(SERIES))
