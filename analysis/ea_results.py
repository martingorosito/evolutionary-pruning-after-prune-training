"""Summarise the raw 5x2 cv F-test results of the pruning EA (report Tables 5-8).

Each raw file ``results/raw/<METHOD>_<DATASET>.csv`` holds one block per seed. Every row
is one "individual found" (a pruning mask with the same validation fitness as the best
individual of that run) together with the mean test accuracy of the fully connected
benchmark and of the pruned network over the combined 5x2 cv F test, and the F value.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
METHODS = {"NT": "No Training", "TAP": "Train after Prune", "TFS": "Train from Scratch"}
DATASETS = {"IRIS": "Iris", "DIABETES": "Diabetes", "BREAST": "Breast", "WINE": "Wine",
            "IONO": "Ionosphere", "SONAR": "Sonar"}
F_CRITICAL = 4.74  # F(10, 5) at alpha = 0.05 (Alpaydin, 1999)
_SEED = re.compile(r"Results from 5x2 cross validation combined F test with seed:? *(\d+)[,\s]*\n")


def read_raw(method: str, dataset: str) -> pd.DataFrame:
    """One row per individual found, de-duplicated on genome within each seed."""
    text = (RAW / f"{method}_{dataset}.csv").read_text()
    parts = _SEED.split(text)
    records = []
    for seed, block in zip(parts[1::2], parts[2::2]):
        for row in csv.DictReader(io.StringIO(block)):
            if row.get("F value") in (None, ""):
                continue  # footer lines (total births, search space covered)
            records.append({
                "method": method, "dataset": DATASETS[dataset], "seed": int(seed),
                "genome": " ".join(str(int(float(v))) for v in row["Genome"].strip("[]").split()),
                "ea_fitness": float(row["EA Fitness"]),
                "benchmark_acc": float(row["Benchmark mean accuracy"]),
                "pruned_acc": float(row["Best Individual mean accuracy"]),
                "f_value": float(row["F value"]),
            })
    df = pd.DataFrame(records).drop_duplicates(["seed", "genome"])
    df["density"] = df["genome"].map(lambda g: sum(float(v) for v in g.split()) / len(g.split()))
    df["accepted"] = df["f_value"] < F_CRITICAL
    df["difference"] = df["pruned_acc"] - df["benchmark_acc"]  # percentage points
    return df.reset_index(drop=True)


def load_all() -> pd.DataFrame:
    return pd.concat([read_raw(m, d) for m in METHODS for d in DATASETS], ignore_index=True)


def seed_summary(df: pd.DataFrame) -> pd.DataFrame:
    """NIF, PAN, PBI, AI, AD and EO per method, dataset and seed (cf. report Table 5)."""
    def one(g: pd.DataFrame) -> pd.Series:
        acc = g.loc[g["accepted"], "difference"]
        better, worse = acc[acc > 0], acc[acc <= 0]
        pan = len(acc) / len(g)
        pbi = len(better) / len(acc) if len(acc) else 0.0
        ai = better.mean() if len(better) else 0.0
        ad = worse.mean() if len(worse) else 0.0
        return pd.Series({"NIF": len(g), "PAN": 100 * pan, "PBI": 100 * pbi, "AI": ai, "AD": ad,
                          "EO": pan * (pbi * ai + (1 - pbi) * ad),
                          "mean_density": 100 * g["density"].mean()})
    return (df.groupby(["method", "dataset", "seed"], sort=False)
              .apply(one, include_groups=False).reset_index())


def method_summary(seeds: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over the ten seeds (cf. report Tables 6-8)."""
    cols = ["NIF", "PAN", "PBI", "AI", "AD", "EO", "mean_density"]
    out = seeds.groupby(["method", "dataset"], sort=False)[cols].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    return out.reset_index()


def save_figure(fig, name: str) -> Path:
    path = ROOT / "figures" / f"{name}.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path
