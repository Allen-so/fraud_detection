from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _to_importance_df(importance: Any) -> pd.DataFrame:
    """
    Normalize feature importance input to DataFrame with columns:
      - feature
      - importance
    Supports: DataFrame, Series, dict, list[tuple[str, float]].
    """
    if importance is None:
        return pd.DataFrame(columns=["feature", "importance"])

    if isinstance(importance, pd.DataFrame):
        if "feature" in importance.columns and "importance" in importance.columns:
            df = importance[["feature", "importance"]].copy()
            df["importance"] = pd.to_numeric(df["importance"], errors="coerce").fillna(0.0)
            df["feature"] = df["feature"].astype(str)
            return df
        raise ValueError("importance DataFrame must contain columns: 'feature' and 'importance'")

    if isinstance(importance, pd.Series):
        s = pd.to_numeric(importance, errors="coerce").fillna(0.0)
        return pd.DataFrame({"feature": s.index.astype(str), "importance": s.values})

    if isinstance(importance, dict):
        s = pd.Series(importance, dtype="float64")
        s = pd.to_numeric(s, errors="coerce").fillna(0.0)
        return pd.DataFrame({"feature": s.index.astype(str), "importance": s.values})

    if isinstance(importance, (list, tuple)):
        df = pd.DataFrame(list(importance), columns=["feature", "importance"])
        df["importance"] = pd.to_numeric(df["importance"], errors="coerce").fillna(0.0)
        df["feature"] = df["feature"].astype(str)
        return df

    raise ValueError("Unsupported importance type. Use DataFrame/Series/dict/list[tuple].")


def plot_feature_importance(
    importance: Any,
    title: str = "Feature Importance",
    top_n: int = 20,
    figsize: tuple[int, int] = (10, 6),
    save_path: Optional[str] = None,
    show: bool = True,
) -> pd.DataFrame:
    """Plot top-N feature importance. Returns the DataFrame used for plotting."""
    df = _to_importance_df(importance)
    if df.empty:
        raise ValueError("No importance data to plot.")

    df = df.sort_values("importance", ascending=False).head(int(top_n)).reset_index(drop=True)

    plt.figure(figsize=figsize)
    plt.barh(df["feature"][::-1], df["importance"][::-1])
    plt.title(title)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close()

    return df


def plot_correlation_matrix(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    top_k: int = 30,
    figsize: tuple[int, int] = (10, 8),
    save_path: Optional[str] = None,
    show: bool = True,
) -> pd.DataFrame:
    """
    Plot a correlation heatmap using matplotlib only (no seaborn).
    Returns the correlation matrix used for plotting.
    """
    num = df.select_dtypes(include=[np.number]).copy()
    if num.empty:
        raise ValueError("No numeric columns to compute correlation.")

    if target_col is not None and target_col in num.columns:
        corr_to_target = num.corr(numeric_only=True)[target_col].dropna().sort_values(ascending=False)
        keep_cols = list(corr_to_target.index[: max(2, int(top_k))])
        if target_col not in keep_cols:
            keep_cols = [target_col] + keep_cols
        num = num[keep_cols]

    corr = num.corr(numeric_only=True).fillna(0.0)

    plt.figure(figsize=figsize)
    plt.imshow(corr.values, aspect="auto")
    plt.title("Correlation Matrix" if target_col is None else f"Correlation (focus: {target_col})")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
    plt.yticks(range(len(corr.index)), corr.index, fontsize=8)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close()

    return corr


def plot_class_distribution(
    distributions: Dict[str, Union[pd.Series, np.ndarray, list]],
    figsize: tuple[int, int] = (10, 4),
    save_path: Optional[str] = None,
    show: bool = True,
) -> pd.DataFrame:
    """
    Plot class counts and ratios for multiple datasets.
    Returns a summary DataFrame.
    """
    rows = []
    for name, y in distributions.items():
        s = pd.Series(y).dropna().astype(int)
        counts = s.value_counts()
        n0 = int(counts.get(0, 0))
        n1 = int(counts.get(1, 0))
        total = int(len(s))
        rows.append(
            {
                "dataset": str(name),
                "n_total": total,
                "n_0": n0,
                "n_1": n1,
                "p_1": (n1 / total) if total else 0.0,
            }
        )

    summary = pd.DataFrame(rows).sort_values("dataset").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    x = np.arange(len(summary))
    axes[0].bar(x - 0.2, summary["n_0"].values, width=0.4, label="Class 0")
    axes[0].bar(x + 0.2, summary["n_1"].values, width=0.4, label="Class 1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary["dataset"].values, rotation=30, ha="right", fontsize=9)
    axes[0].set_title("Class Counts")
    axes[0].legend()

    axes[1].bar(x - 0.2, (1.0 - summary["p_1"].values) * 100.0, width=0.4, label="Class 0")
    axes[1].bar(x + 0.2, summary["p_1"].values * 100.0, width=0.4, label="Class 1")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(summary["dataset"].values, rotation=30, ha="right", fontsize=9)
    axes[1].set_title("Class Ratios (%)")
    axes[1].legend()

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return summary
