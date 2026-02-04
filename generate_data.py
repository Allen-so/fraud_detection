#!/usr/bin/env python3
"""
信用卡欺詐檢測數據生成腳本
生成合成數據集用於模型開發
"""

from __future__ import annotations

from pathlib import Path
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def generate_fraud_data(
    n_samples: int = 10000,
    fraud_ratio: float = 0.01,
    flip_y: float = 0.0,          # 想嚴格比例 -> 0.0；想加入噪聲 -> 0.01
    random_state: int = 42,
    seed: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    生成信用卡欺詐檢測合成數據
    - V1~V28: 標準化後的特徵
    - Time: 交易時間戳（秒）
    - Amount: 交易金額（對數正態）
    - Class: 0=正常, 1=欺詐
    """

    if not (0 < fraud_ratio < 1):
        raise ValueError("fraud_ratio 必須在 (0, 1) 之間")
    if n_samples <= 0:
        raise ValueError("n_samples 必須 > 0")

    rng = np.random.default_rng(seed)

    # 生成基礎特徵 (28個PCA特徵 + Time + Amount 的佔位列)
    X, y = make_classification(
        n_samples=n_samples,
        n_features=30,                 # V1-V28 + Time + Amount
        n_informative=10,
        n_redundant=8,
        n_repeated=2,
        n_clusters_per_class=2,
        weights=[1 - fraud_ratio],
        flip_y=flip_y,
        class_sep=1.5,
        random_state=random_state,
    )

    columns = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    df = pd.DataFrame(X, columns=columns)

    # Time：交易時間戳（秒）
    df["Time"] = np.cumsum(rng.exponential(300, n_samples))

    # Amount：按 y 的實際數量生成（避免 len mismatch）
    mask_normal = (y == 0)
    mask_fraud = (y == 1)

    df.loc[mask_normal, "Amount"] = rng.lognormal(mean=3.0, sigma=1.2, size=int(mask_normal.sum()))
    df.loc[mask_fraud, "Amount"] = rng.lognormal(mean=4.5, sigma=1.5, size=int(mask_fraud.sum()))

    # V1-V28：一次性標準化（比 for-loop 28 次更乾淨、更快）
    v_cols = [f"V{i}" for i in range(1, 29)]
    df[v_cols] = StandardScaler().fit_transform(df[v_cols])

    # Class
    df["Class"] = y

    # 夜間欺詐模式：讓部分特徵更極端
    fraud_idx = df.index[df["Class"] == 1]
    time_of_day = df.loc[fraud_idx, "Time"] % (24 * 3600)
    night_idx = fraud_idx[((time_of_day > 22 * 3600) | (time_of_day < 6 * 3600)).to_numpy()]

    tweak_cols = [f"V{i}" for i in [1, 3, 5, 7, 9]]
    df.loc[night_idx, tweak_cols] = df.loc[night_idx, tweak_cols] * 1.5

    # 打亂順序（保持可重現）
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    if verbose:
        counts = df["Class"].value_counts().sort_index()
        ratio = counts.get(1, 0) / len(df)
        print("生成數據完成：")
        print(f"- shape: {df.shape}")
        print(f"- Class=0: {counts.get(0, 0)}")
        print(f"- Class=1: {counts.get(1, 0)} ({ratio*100:.2f}%)")
        print(f"- target fraud_ratio: {fraud_ratio*100:.2f}% | flip_y: {flip_y}")

    return df


def main() -> None:
    print("=" * 60)
    print("信用卡欺詐檢測數據生成器")
    print("=" * 60)

    fraud_data = generate_fraud_data(
        n_samples=10000,
        fraud_ratio=0.01,
        flip_y=0.0,          # 你想要嚴格 1% 就用 0.0；想加噪聲改 0.01
        random_state=42,
        seed=42,
        verbose=True,
    )

    # 路徑：相對於本文件所在目錄（避免在別的 cwd 跑時存到奇怪地方）
    project_root = Path(__file__).resolve().parent
    output_path = project_root / "data" / "raw" / "fraud_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fraud_data.to_csv(output_path, index=False)

    print(f"\n數據已保存到: {output_path}")
    print(f"文件大小: {os.path.getsize(output_path) / 1024:.2f} KB")
    print("\n前5行數據預覽:")
    print(fraud_data.head())
    print("\n生成完成！")


if __name__ == "__main__":
    main()
