"""Download NOAA CPC global daily maximum and minimum temperature and precipitation (0.5 degree), 1979-2020,
and reduce each year at once to region-day series (data/cpc_regions/<var>_<year>.pkl); the grid file is then
deleted, so the disk holds at most one year of grids. Restartable: finished years are skipped.

Source: NOAA PSL, CPC Global Unified Temperature and CPC Global Unified Gauge-Based Analysis of Daily
Precipitation (https://psl.noaa.gov/data/gridded/data.cpc.globaltemp.html, .../data.cpc.globalprecip.html).
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from damage.climate import grid_weights, regional_mean  # noqa: E402

RAW = ROOT / "data" / "raw" / "cpc"
OUT = ROOT / "data" / "cpc_regions"
BASE = "https://psl.noaa.gov/thredds/fileServer/Datasets"
FILES = {"tmax": "cpc_global_temp/tmax.{y}.nc", "tmin": "cpc_global_temp/tmin.{y}.nc",
         "precip": "cpc_global_precip/precip.{y}.nc"}
YEARS = list(range(1979, 2021))


def fetch(url: str, path: Path) -> None:
    """Download with resume: the server drops long transfers, so continue from the bytes already received."""
    total = None
    for attempt in range(60):
        have = path.stat().st_size if path.exists() else 0
        if total is not None and have >= total:
            return
        try:
            with requests.get(url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=120) as r:
                if r.status_code == 416:
                    return
                r.raise_for_status()
                if r.status_code == 200:
                    have = 0
                    total = int(r.headers.get("Content-Length", 0)) or None
                else:
                    total = int(r.headers["Content-Range"].split("/")[-1])
                with path.open("ab" if have else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if total is not None and path.stat().st_size >= total:
                return
        except requests.RequestException:
            time.sleep(min(5 * (attempt + 1), 60))
    raise RuntimeError(f"download failed: {url}")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    regions = gpd.read_file(ROOT / "data" / "regions.gpkg")
    # GADM detail (metres) is far below the 0.5-degree grid; simplifying to 0.01 degree speeds up the overlaps
    regions["geometry"] = regions.geometry.simplify(0.01).buffer(0)
    wpath = ROOT / "data" / "cpc_weights.pkl"
    w = ids = None
    if wpath.exists():
        w, ids = pickle.loads(wpath.read_bytes())
    years = YEARS[::-1] if "--reverse" in sys.argv else YEARS        # a second worker runs from 2020 down
    if "--from" in sys.argv:                                          # a third can start in the middle
        start = int(sys.argv[sys.argv.index("--from") + 1])
        years = [y for y in YEARS if y >= start]
    for y in years:
        for var, pattern in FILES.items():
            target = OUT / f"{var}_{y}.pkl"
            if target.exists():
                continue
            nc = RAW / f"{var}.{y}.nc"
            fetch(f"{BASE}/{pattern.format(y=y)}", nc)
            with xr.open_dataset(nc) as ds:
                a = ds[next(iter(ds.data_vars))]
                if w is None:
                    w, ids = grid_weights(regions, ds.lat.to_numpy(), ds.lon.to_numpy(), res=0.5)
                    wpath.write_bytes(pickle.dumps((w, ids)))
                x = a.transpose("time", "lat", "lon").to_numpy().reshape(a.sizes["time"], -1).astype(np.float32)
                t = pd.to_datetime(ds.time.to_numpy())
            pd.DataFrame(regional_mean(w, x).astype(np.float32), index=t, columns=ids).to_pickle(target)
            nc.unlink()
            print(time.strftime("%H:%M:%S"), target.name, flush=True)


if __name__ == "__main__":
    main()
