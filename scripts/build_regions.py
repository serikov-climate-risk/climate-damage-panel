"""Region boundaries for DOSE: GADM 3.6 level 1 for every DOSE country, with the 73 regions that DOSE defines
itself (DOSE_shapefiles.gpkg, Zenodo 7573249) replacing or adding to them. Output: data/regions.gpkg.

GADM country packages are downloaded to data/raw/gadm/ (the zip is deleted once the level-1 layer is read).
GADM data are free for academic and non-commercial use and are not redistributed in this repository.
"""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://geodata.ucdavis.edu/gadm/gadm3.6/gpkg/gadm36_{iso}_gpkg.zip"


def level1(iso: str) -> gpd.GeoDataFrame:
    cache = RAW / "gadm" / f"gadm36_{iso}_1.gpkg"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                r = requests.get(URL.format(iso=iso), timeout=600)
                r.raise_for_status()
                break
            except requests.RequestException:
                time.sleep(30 * (attempt + 1))
        else:
            raise RuntimeError(f"GADM download failed for {iso}")
        tmp = RAW / "gadm" / f"_{iso}.gpkg"
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            name = next(n for n in z.namelist() if n.endswith(".gpkg"))
            tmp.write_bytes(z.read(name))
        g = gpd.read_file(tmp, layer=f"gadm36_{iso}_1")
        g[["GID_0", "GID_1", "NAME_1", "geometry"]].to_file(cache, driver="GPKG")
        tmp.unlink()
    return gpd.read_file(cache)


def main() -> None:
    dose = pd.read_csv(RAW / "dose" / "DOSE_V2.11.csv", usecols=["GID_0", "GID_1"]).dropna().drop_duplicates()
    own = gpd.read_file(RAW / "dose" / "DOSE_shapefiles.gpkg", layer="all_non_GADM_regions")
    own = own[["GID_0", "GID_1", "NAME_1", "geometry"]]
    parts = []
    for iso in sorted(dose.GID_0.unique()):
        try:
            g = level1(iso)
        except Exception as error:
            print(iso, "no GADM level 1:", error)
            continue
        parts.append(g[~g.GID_1.isin(own.GID_1)])
        print(iso, len(g), flush=True)
    regions = pd.concat(parts + [own], ignore_index=True)
    regions = gpd.GeoDataFrame(regions[regions.GID_1.isin(dose.GID_1)], crs="EPSG:4326")
    regions["geometry"] = regions.geometry.force_2d()
    missing = sorted(set(dose.GID_1) - set(regions.GID_1))
    print(f"{len(regions)} regions with boundaries, {len(missing)} DOSE regions without: {missing[:20]}")
    regions.to_file(ROOT / "data" / "regions.gpkg", driver="GPKG")


if __name__ == "__main__":
    main()
