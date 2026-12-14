"""AMML Pricing 2026 — selected LB recipe (softQ dual + ACT + recency).

Public LB ~0.271813. Writes results/submission.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

ACT = (-0.002, -0.0105)
HL = 15.0
ITERS, OD = 3000, 120
SEEDS = (14, 24)

CAT = [
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "dow",
    "month",
    "holiday_flag",
    "activity_flag",
]
NUM = [
    "n_stores",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    "day_of_month",
    "week_of_year",
    "dayofyear",
    "is_weekend",
    "sin_doy",
    "cos_doy",
    "days_from_start",
]


def enforce(a, b, min_w=1e-4):
    lo = np.minimum(np.asarray(a, float), np.asarray(b, float))
    hi = np.maximum(np.asarray(a, float), np.asarray(b, float))
    return lo, np.maximum(hi, lo + min_w)


def add_calendar(df):
    out = df.copy()
    out["dt"] = pd.to_datetime(out["dt"])
    out["dayofyear"] = out["dt"].dt.dayofyear
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["sin_doy"] = np.sin(2 * np.pi * out["dayofyear"] / 365.25)
    out["cos_doy"] = np.cos(2 * np.pi * out["dayofyear"] / 365.25)
    out["days_from_start"] = (out["dt"] - pd.Timestamp("2024-03-28")).dt.days.astype(float)
    return out


def build_feats(df, hist):
    out = df.copy()
    h = hist.copy()
    h["mid"] = (h["price_p05"] + h["price_p95"]) / 2
    h["sp"] = h["price_p95"] - h["price_p05"]
    for keys, pref in [
        (["product_id"], "prod"),
        (["product_id", "dow"], "pdow"),
        (["product_id", "activity_flag"], "pact"),
        (["third_category_id"], "c3"),
        (["third_category_id", "dow"], "c3d"),
        (["third_category_id", "activity_flag"], "c3a"),
        (["second_category_id"], "c2"),
        (["management_group_id", "third_category_id"], "mc3"),
    ]:
        g = (
            h.groupby(keys)
            .agg(
                p05=("price_p05", "mean"),
                p95=("price_p95", "mean"),
                mid=("mid", "mean"),
                sp=("sp", "median"),
                n=("mid", "count"),
            )
            .add_prefix(f"{pref}_")
            .reset_index()
        )
        out = out.merge(g, on=keys, how="left")
    last = h.sort_values("dt").groupby("product_id").tail(14)
    g = (
        last.groupby("product_id")
        .agg(p05=("price_p05", "mean"), p95=("price_p95", "mean"), mid=("mid", "mean"), sp=("sp", "median"))
        .add_prefix("l14_")
        .reset_index()
    )
    out = out.merge(g, on="product_id", how="left")
    for suf in ("p05", "p95", "mid", "sp", "n"):
        if f"prod_{suf}" in out.columns and f"c3_{suf}" in out.columns:
            out[f"prod_{suf}"] = out[f"prod_{suf}"].fillna(out[f"c3_{suf}"])
        if f"l14_{suf}" in out.columns and f"c3_{suf}" in out.columns:
            out[f"l14_{suf}"] = out[f"l14_{suf}"].fillna(out[f"c3_{suf}"])
        if f"pdow_{suf}" in out.columns and f"c3d_{suf}" in out.columns:
            out[f"pdow_{suf}"] = out[f"pdow_{suf}"].fillna(out[f"c3d_{suf}"])
        if f"pact_{suf}" in out.columns and f"c3a_{suf}" in out.columns:
            out[f"pact_{suf}"] = out[f"pact_{suf}"].fillna(out[f"c3a_{suf}"])
    feat_cols = [c for c in out.columns if c.startswith(("prod_", "pdow_", "pact_", "c3", "c2", "mc3", "l14_"))]
    for c in feat_cols:
        vals = out[c].dropna()
        med = float(vals.median()) if len(vals) else 0.0
        out[c] = out[c].fillna(med)
    return out


def feats(df):
    extra = [c for c in df.columns if c.startswith(("prod_", "pdow_", "pact_", "c3", "c2", "mc3", "l14_"))]
    return [c for c in CAT + NUM + extra if c in df.columns]


def recency_weights(days, half_life=HL):
    d = np.asarray(days, float)
    return np.exp(-np.log(2) * (d.max() - d) / half_life).astype(float)


def act_shift(p0, p1, act, shifts=ACT):
    sh = np.where(np.asarray(act) == 0, shifts[0], shifts[1])
    return enforce(np.asarray(p0) + sh, np.asarray(p1) + sh)


def fit_q(Xtr, ytr, Xva, yva, cats, alpha, seed, wtr):
    m = CatBoostRegressor(
        loss_function=f"Quantile:alpha={alpha}",
        iterations=ITERS,
        learning_rate=0.03,
        depth=8,
        l2_leaf_reg=5,
        od_type="Iter",
        od_wait=OD,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    m.fit(Pool(Xtr, ytr, cat_features=cats, weight=wtr), eval_set=Pool(Xva, yva, cat_features=cats), use_best_model=True)
    return m


def main():
    assert (DATA / "train.csv").exists() and (DATA / "test.csv").exists(), "Put train.csv and test.csv into data/"
    train = add_calendar(pd.read_csv(DATA / "train.csv")).sort_values(["product_id", "dt"]).reset_index(drop=True)
    test = add_calendar(pd.read_csv(DATA / "test.csv")).reset_index(drop=True)

    frame = build_feats(train, train)
    F = feats(frame)
    cats = [c for c in CAT if c in F]
    cut = frame.dt.max() - pd.Timedelta(days=6)
    tr = frame.loc[frame.dt < cut].reset_index(drop=True)
    va = frame.loc[frame.dt >= cut].reset_index(drop=True)
    w = recency_weights(tr.days_from_start)

    models = []
    for seed in SEEDS:
        print(f"fit softQ seed {seed}")
        m0 = fit_q(tr[F], tr.price_p05, va[F], va.price_p05, cats, 0.28, seed, w)
        m1 = fit_q(tr[F], tr.price_p95, va[F], va.price_p95, cats, 0.72, seed + 1, w)
        models.append((m0, m1))

    pf = build_feats(test, train)
    for c in F:
        if c not in pf.columns:
            pf[c] = 0.0
    p0 = np.mean([m0.predict(pf[F]) for m0, _ in models], 0)
    p1 = np.mean([m1.predict(pf[F]) for _, m1 in models], 0)
    lo, hi = act_shift(*enforce(p0, p1), test.activity_flag.to_numpy())

    sub = pd.DataFrame({"row_id": np.arange(len(test)), "price_p05": lo, "price_p95": hi})
    path = OUT / "submission.csv"
    sub.to_csv(path, index=False)
    print(f"wrote {path} rows={len(sub)}")


if __name__ == "__main__":
    main()
