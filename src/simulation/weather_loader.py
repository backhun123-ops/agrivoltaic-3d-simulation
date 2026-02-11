"""KMA ASOS hourly weather loader and solar decomposition utilities."""
from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd
import pvlib
import requests

BASE_URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"

# Coordinates for known ASOS stations (station_id: (lat, lon, altitude_m)).
STATION_COORDS: Dict[int, Tuple[float, float, float]] = {
    133: (36.371, 127.372, 68.5),  # Daejeon
}


def fetch_asos_hourly(
    api_key: str,
    start_date: str,
    end_date: str,
    station_id: int = 133,
) -> pd.DataFrame:
    """Fetch ASOS hourly data and return a cleaned DataFrame.

    Args:
        api_key: KMA API key (serviceKey).
        start_date: Start date in YYYYMMDD.
        end_date: End date in YYYYMMDD.
        station_id: ASOS station ID (default 133 for Daejeon).

    Returns:
        DataFrame with columns: timestamp, ghi, dni, dhi, zenith, azimuth, temp_air.
    """
    if station_id not in STATION_COORDS:
        raise ValueError(f"Unknown station_id: {station_id}. Add coordinates to STATION_COORDS.")

    params = {
        "serviceKey": api_key,
        "dataType": "JSON",
        "dataCd": "ASOS",
        "dateCd": "HR",
        "stnIds": str(station_id),
        "startDt": start_date,
        "startHh": "00",
        "endDt": end_date,
        "endHh": "23",
        "numOfRows": 1000,
        "pageNo": 1,
    }

    records: List[Dict[str, str]] = []
    while True:
        response = requests.get(BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        body = payload.get("response", {}).get("body", {})
        items = body.get("items", {}).get("item", [])
        if not items:
            break
        if isinstance(items, dict):
            items = [items]
        records.extend(items)

        total = body.get("totalCount")
        if total is not None and len(records) >= int(total):
            break
        params["pageNo"] = int(params["pageNo"]) + 1

    if not records:
        return pd.DataFrame(
            columns=["timestamp", "ghi", "dni", "dhi", "zenith", "azimuth", "temp_air"]
        )

    df = pd.DataFrame.from_records(records)
    if "tm" not in df.columns:
        raise KeyError("Expected 'tm' timestamp column in ASOS response.")

    df["timestamp"] = pd.to_datetime(df["tm"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()

    df["icsr"] = pd.to_numeric(df.get("icsr"), errors="coerce").fillna(0.0)
    df["ta"] = pd.to_numeric(df.get("ta"), errors="coerce").fillna(0.0)

    df["ghi"] = df["icsr"] * 277.78

    times = df["timestamp"]
    if times.dt.tz is None:
        times = times.dt.tz_localize("Asia/Seoul", ambiguous="NaT", nonexistent="NaT")
    df = df.loc[times.notna()].copy()
    times = times.loc[times.notna()]

    lat, lon, altitude = STATION_COORDS[station_id]
    location = pvlib.location.Location(lat, lon, tz="Asia/Seoul", altitude=altitude)
    solpos = location.get_solarposition(times)

    erbs = pvlib.irradiance.erbs(
        ghi=df["ghi"],
        zenith=solpos["zenith"],
        datetime_or_doy=times,
    )

    out = pd.DataFrame(
        {
            "timestamp": times,
            "ghi": df["ghi"].astype(float),
            "dni": erbs["dni"].astype(float),
            "dhi": erbs["dhi"].astype(float),
            "zenith": solpos["zenith"].astype(float),
            "azimuth": solpos["azimuth"].astype(float),
            "temp_air": df["ta"].astype(float),
        }
    )

    out = out.fillna(0.0).reset_index(drop=True)
    return out
