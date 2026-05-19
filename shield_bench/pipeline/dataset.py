"""Synthetic NYC-taxi-style ride dataset.

We use synthetic data so the harness is fully reproducible without
external downloads. Distributions are calibrated against publicly
documented properties of the NYC TLC trip-record dataset:
 - trip distance: lognormal, mean ~2.8 mi
 - fare: linear in distance + tip + tolls
 - passenger count: skewed integer distribution dominated by 1 and 2
 - pickup time: weekly seasonality
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class GeneratorConfig:
    n_records: int = 20_000
    seed: int = 42
    start_date: str = "2024-01-01"
    days: int = 14
    vendors: tuple = ("VTS", "CMT", "DDS")
    payment_types: tuple = ("CRD", "CSH", "NOC", "DIS")
    n_pickup_zones: int = 264   # matches NYC TLC zone count


def generate(cfg: GeneratorConfig) -> pd.DataFrame:
    """Return a clean baseline ride DataFrame.

    Schema (the canonical 'v1' contract used throughout the harness):
        pickup_ts      : ISO-8601 string
        dropoff_ts     : ISO-8601 string
        vendor_id      : str  (one of cfg.vendors)
        passenger_count: int  (1..6)
        trip_distance  : float (miles, >= 0)
        fare_amount    : float (USD, >= 0)
        tip_amount     : float (USD, >= 0)
        total_amount   : float (USD = fare + tip + tolls + surcharges)
        payment_type   : str
        pu_zone        : int  (1..264)
        do_zone        : int  (1..264)
    """
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_records

    pickup_ts = pd.date_range(cfg.start_date, periods=n, freq="min").to_series(index=range(n))
    # add jitter so we get a realistic weekly pattern rather than perfectly uniform
    jitter = rng.integers(-7200, 7200, size=n).astype("timedelta64[s]")
    pickup_ts = pickup_ts + pd.to_timedelta(jitter)

    # trip distance: lognormal centered around 2.8 mi
    trip_distance = np.round(rng.lognormal(mean=0.8, sigma=0.7, size=n), 2)
    # duration ~ 4 + distance * U(2, 6) minutes
    dur_min = 4 + trip_distance * rng.uniform(2.0, 6.0, size=n)
    dropoff_ts = pickup_ts + pd.to_timedelta(dur_min, unit="m")

    # fare ~ $3 base + $2.50/mi + N(0, 1)
    fare = np.round(3.0 + 2.5 * trip_distance + rng.normal(0, 1.0, size=n), 2).clip(min=2.5)
    # tip: 0 if cash, else U(0, 25%) of fare
    payment_type = rng.choice(cfg.payment_types, size=n, p=[0.65, 0.30, 0.03, 0.02])
    tip_pct = np.where(payment_type == "CRD", rng.uniform(0.05, 0.25, size=n), 0.0)
    tip = np.round(fare * tip_pct, 2)
    tolls = np.where(rng.random(n) < 0.10, np.round(rng.uniform(2, 7, size=n), 2), 0.0)
    surcharge = np.full(n, 0.50)
    total = np.round(fare + tip + tolls + surcharge, 2)

    # passenger count: skewed
    passenger_count = rng.choice([1, 2, 3, 4, 5, 6],
                                 size=n,
                                 p=[0.70, 0.15, 0.07, 0.05, 0.02, 0.01])

    vendor_id = rng.choice(cfg.vendors, size=n, p=[0.55, 0.40, 0.05])
    pu_zone = rng.integers(1, cfg.n_pickup_zones + 1, size=n)
    do_zone = rng.integers(1, cfg.n_pickup_zones + 1, size=n)

    df = pd.DataFrame({
        "pickup_ts": pickup_ts.dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "dropoff_ts": dropoff_ts.dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "vendor_id": vendor_id,
        "passenger_count": passenger_count.astype(int),
        "trip_distance": trip_distance,
        "fare_amount": fare,
        "tip_amount": tip,
        "total_amount": total,
        "payment_type": payment_type,
        "pu_zone": pu_zone.astype(int),
        "do_zone": do_zone.astype(int),
    })
    return df


# Canonical schema contract ("v1")
SCHEMA_V1 = {
    "pickup_ts": "string",
    "dropoff_ts": "string",
    "vendor_id": "string",
    "passenger_count": "int64",
    "trip_distance": "float64",
    "fare_amount": "float64",
    "tip_amount": "float64",
    "total_amount": "float64",
    "payment_type": "string",
    "pu_zone": "int64",
    "do_zone": "int64",
}

# Data quality assertions (Great-Expectations-style contracts)
DQ_CONTRACTS_V1 = {
    "trip_distance_nonneg": lambda df: (df["trip_distance"] >= 0).all(),
    "fare_nonneg":          lambda df: (df["fare_amount"] >= 0).all(),
    "total_consistent":     lambda df: (
        (df["total_amount"] - (df["fare_amount"] + df["tip_amount"]) >= -10).all()
    ),  # tolerance for tolls/surcharges
    "passenger_count_range": lambda df: df["passenger_count"].between(0, 8).all(),
    "no_null_pickup":        lambda df: df["pickup_ts"].notna().all(),
    "vendor_known":          lambda df: df["vendor_id"].isin(["VTS", "CMT", "DDS"]).all(),
}
