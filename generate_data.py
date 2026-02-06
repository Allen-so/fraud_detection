#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler


def generate_fraud_data(
    n_samples: int = 10_000,
    fraud_ratio: float = 0.0157,
    flip_y: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    if not (0.0 < fraud_ratio < 1.0):
        raise ValueError("fraud_ratio must be in (0, 1)")
    if n_samples <= 0:
        raise ValueError("n_samples must be > 0")

    rng = np.random.default_rng(seed)

    X, y = make_classification(
        n_samples=n_samples,
        n_features=28,
        n_informative=10,
        n_redundant=8,
        n_repeated=2,
        n_clusters_per_class=2,
        weights=[1 - fraud_ratio],
        flip_y=flip_y,
        class_sep=1.5,
        random_state=seed,
    )

    v_cols = [f"V{i}" for i in range(1, 29)]
    df = pd.DataFrame(X, columns=v_cols)

    df[v_cols] = StandardScaler().fit_transform(df[v_cols])

    df["Time"] = np.cumsum(rng.exponential(scale=300.0, size=n_samples))
    df["Hour"] = (df["Time"] % 86_400) / 3600.0

    y = y.astype(int)
    normal = np.where(y == 0)[0]
    fraud = np.where(y == 1)[0]

    amount = np.empty(n_samples, dtype=float)
    amount[normal] = rng.lognormal(mean=3.0, sigma=1.2, size=len(normal))
    amount[fraud] = rng.lognormal(mean=4.5, sigma=1.5, size=len(fraud))
    df["Amount"] = amount

    df["Class"] = y

    # Night-fraud signature
    fraud_idx = df.index[df["Class"] == 1]
    tod = df.loc[fraud_idx, "Time"] % 86_400
    night = (tod > 22 * 3600) | (tod < 6 * 3600)
    tweak_cols = [f"V{i}" for i in (1, 3, 5, 7, 9)]
    df.loc[fraud_idx[night.to_numpy()], tweak_cols] *= 1.5

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    cols = v_cols + ["Time", "Amount", "Hour", "Class"]
    return df[cols]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic fraud detection dataset")
    p.add_argument("--n-samples", type=int, default=10_000)
    p.add_argument("--fraud-ratio", type=float, default=0.0157)
    p.add_argument("--flip-y", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    df = generate_fraud_data(
        n_samples=args.n_samples,
        fraud_ratio=args.fraud_ratio,
        flip_y=args.flip_y,
        seed=args.seed,
    )

    out = Path(args.out) if args.out else (Path(__file__).resolve().parent / "data" / "raw" / "fraud_data.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    if not args.quiet:
        fraud_rate = df["Class"].mean() * 100
        size_kb = out.stat().st_size / 1024
        print(f"rows={len(df)} cols={df.shape[1]} fraud_rate={fraud_rate:.4f}%")
        print(f"saved: {out.as_posix()} ({size_kb:.1f} KB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
