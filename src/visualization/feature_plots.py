"""
特徵可視化模塊

本模塊提供特徵工程相關的可視化功能，包括：
1. 特徵重要性圖表
2. 相關性矩陣
3. 類別分佈圖
4. 特徵分佈圖
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Union
import warnings
warnings.filterwarnings('ignore')


def plot_feature_importance(
    importance_df: pd.DataFrame,
    title: str = "特徵重要性排名",
    top_n: int = 20,
    figsize: tuple = (12, 8)
) -> None:
    """
    繪製特徵重要性條形圖
    
    Args:
        importance_df: 包含特徵重要性分數的 DataFrame
                       必須包含 'feature' 和 'importance' 列
        title: 圖表標題
        top_n: 顯示前 N 個最重要的特徵
        figsize: 圖表大小
    """
    # 確保 DataFrame 包含必要的列
    if 'feature' not in importance_df.columns or 'importance' not in importance_df.columns:
        raise ValueError("DataFrame 必須包含 'feature' 和 'importance' 列")
    
    # 排序並選擇前 N 個特徵
    top_features = importance_df.sort_values('importance', ascending=False).head(top_n)
    
    # 設置繪圖風格
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("viridis")
    
    # 創建圖表
    fig, ax = plt.subplots(figsize=figsize)
    
    # 繪製水平條形圖
    bars = ax.barh(range(len(top_features)), top_features['importance'].values)
    
    # 設置 y 軸標籤
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature'].values)
    
    # 添加數值標籤
    for i, (bar, importance) in enumerate(zip(bars, top_features['importance'].values)):
        width = bar.get_width()
        ax.text(width + 0.001, bar.get_y() + bar.get_height()/2,
                f'{importance:.4f}', ha='left', va='center', fontsize=10)
    
    # 設置圖表屬性
    ax.set_xlabel('重要性分數', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    figsize: tuple = (14, 12),
    cmap: str = 'coolwarm',
    threshold: float = 0.7
) -> None:
    """
    繪製相關性矩陣熱圖
    
    Args:
        df: 包含特徵的 DataFrame
        target_col: 目標變量列名（如果提供，將顯示與目標的相關性）
        figsize: 圖表大小
        cmap: 顏色映射
        threshold: 高相關性閾值（用於標記）
    """
    # 計算相關性矩陣
    if target_col is not None and target_col in df.columns:
        # 計算與目標變量的相關性
        correlations = df.corr()[target_col].sort_values(ascending=False)
        
        # 創建圖表
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(figsize[0], figsize[1] * 1.5))
        
        # 繪製與目標變量的相關性條形圖
        bars = ax1.bar(range(len(correlations)), correlations.values)
        ax1.set_xticks(range(len(correlations)))
        ax1.set_xticklabels(correlations.index, rotation=90, fontsize=10)
        ax1.set_ylabel('相關性係數', fontsize=12)
        ax1.set_title(f'特徵與目標變量 "{target_col}" 的相關性', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 添加數值標籤
        for bar, corr in zip(bars, correlations.values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + (0.01 if height >= 0 else -0.02),
                    f'{corr:.3f}', ha='center', va='bottom' if height >= 0 else 'top', 
                    fontsize=9, color='black')
        
        # 繪製完整相關性矩陣熱圖（排除目標變量）
        corr_matrix = df.drop(columns=[target_col]).corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, mask=mask, cmap=cmap, center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                   ax=ax2)
        ax2.set_title('特徵間相關性矩陣', fontsize=14, fontweight='bold')
        
        # 標記高相關性特徵對
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > threshold:
                    high_corr_pairs.append((
                        corr_matrix.columns[i],
                        corr_matrix.columns[j],
                        corr_matrix.iloc[i, j]
                    ))
        
        if high_corr_pairs:
            print(f"\n高相關性特徵對 (|相關性| > {threshold}):")
            for feat1, feat2, corr in high_corr_pairs[:10]:  # 顯示前10對
                print(f"  {feat1} - {feat2}: {corr:.3f}")
            if len(high_corr_pairs) > 10:
                print(f"  ... 還有 {len(high_corr_pairs) - 10} 對")
        
    else:
        # 繪製完整相關性矩陣
        corr_matrix = df.corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(corr_matrix, mask=mask, cmap=cmap, center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                   ax=ax)
        ax.set_title('相關性矩陣', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def plot_class_distribution(
    distributions: Dict[str, pd.Series],
    figsize: tuple = (14, 6)
) -> None:
    """
    繪製類別分佈圖
    
    Args:
        distributions: 字典，鍵為數據集名稱，值為目標變量 Series
        figsize: 圖表大小
    """
    # 設置繪圖風格
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("Set2")
    
    # 創建子圖
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # 1. 條形圖：類別數量
    ax1 = axes[0]
    
    dataset_names = []
    normal_counts = []
    fraud_counts = []
    
    for name, y in distributions.items():
        counts = y.value_counts()
        normal_counts.append(counts.get(0, 0))
        fraud_counts.append(counts.get(1, 0))
        dataset_names.append(name)
    
    x = np.arange(len(dataset_names))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, normal_counts, width, label='正常交易', alpha=0.8)
    bars2 = ax1.bar(x + width/2, fraud_counts, width, label='欺詐交易', alpha=0.8)
    
    # 添加數值標籤
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax1.text(bar.get_x() + bar.get_width()/2., height + max(normal_counts + fraud_counts) * 0.01,
                        f'{height:,}', ha='center', va='bottom', fontsize=9)
    
    ax1.set_xlabel('數據集', fontsize=12)
    ax1.set_ylabel('樣本數量', fontsize=12)
    ax1.set_title('類別分佈（數量）', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(dataset_names, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. 條形圖：類別比例
    ax2 = axes[1]
    
    normal_ratios = []
    fraud_ratios = []
    
    for name, y in distributions.items():
        ratios = y.value_counts(normalize=True)
        normal_ratios.append(ratios.get(0, 0) * 100)
        fraud_ratios.append(ratios.get(1, 0) * 100)
    
    bars3 = ax2.bar(x - width/2, normal_ratios, width, label='正常交易', alpha=0.8)
    bars4 = ax2.bar(x + width/2, fraud_ratios, width, label='欺詐交易', alpha=0.8)
    
    # 添加數值標籤
    for bars in [bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    ax2.set_xlabel('數據集', fontsize=12)
    ax2.set_ylabel('比例 (%)', fontsize=12)
    ax2.set_title('類別分佈（比例）', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(dataset_names, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 添加總體統計信息
    print("類別分佈統計:")
    for name, y in distributions.items():
        counts = y.value_counts()
        ratios = y.value_counts(normalize=True) * 100
        print(f"\n{name}:")
        print(f"  正常交易: {counts.get(0, 0):,} ({ratios.get(0, 0):.2f}%)")
        print(f"  欺詐交易: {counts.get(1, 0):,} ({ratios.get(1, 0):.2f}%)")
        print(f"  總樣本數: {len(y):,}")
        print(f"  不平衡比例: 1:{int(counts.get(0, 1)/counts.get(1, 1)) if counts.get(1, 0) > 0 else 'N/A'}")
    
    plt.tight_layout()
    plt.show()


def plot_feature_distributions(
    df: pd.DataFrame,
    target_col: str,
    features: Optional[List[str]] = None,
    n_cols: int = 4,
    figsize_per_plot: tuple = (5, 4)
) -> None:
    """
    繪製特徵分佈圖（按類別分組）
    
    Args:
        df: 包含特徵和目標變量的 DataFrame
        target_col: 目標變量列名
        features: 要繪製的特徵列表（如果為 None，則選擇前12個數值特徵）
        n_cols: 每行顯示的子圖數量
        figsize_per_plot: 每個子圖的大小
    """
    # 選擇要繪製的特徵
    if features is None:
        # 選擇數值特徵（排除目標變量）
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_features:
            numeric_features.remove(target_col)
        features = numeric_features[:12]  # 限制為前12個特徵
    
    # 計算子圖佈局
    n_features = len(features)
    n_rows = (n_features + n_cols - 1) // n_cols
    
    # 創建圖表
    fig, axes = plt.subplots(n_rows, n_cols, 
                            figsize=(figsize_per_plot[0] * n_cols, 
                                    figsize_per_plot[1] * n_rows))
    
    # 扁平化 axes 數組以便迭代
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    # 設置繪圖風格
    plt.style.use('seaborn-v0_8-darkgrid')
    
    for idx, feature in enumerate(features):
        if idx >= len(axes):
            break
            
        ax = axes[idx]
        
        # 按類別分組繪製分佈
        for class_label in [0, 1]:
            class_data = df[df[target_col] == class_label][feature]
            label = '正常' if class_label == 0 else '欺詐'
            
            # 繪製密度圖
            sns.kdeplot(class_data, ax=ax, label=label, fill=True, alpha=0.5)
        
        # 設置子圖屬性
        ax.set_xlabel(feature, fontsize=10)
        ax.set_ylabel('密度', fontsize=10)
        ax.set_title(f'{feature} 分佈', fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    # 隱藏多餘的子圖
    for idx in range(len(features), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('特徵分佈（按類別）', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()


def plot_outliers_detection(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
    n_cols: int = 4,
    figsize_per_plot: tuple = (5, 4)
) -> None:
    """
    繪製異常值檢測圖（箱形圖）
    
    Args:
        df: 包含特徵的 DataFrame
        features: 要繪製的特徵列表（如果為 None，則選擇前12個數值特徵）
        n_cols: 每行顯示的子圖數量
        figsize_per_plot: 每個子圖的大小
    """
    # 選擇要繪製的特徵
    if features is None:
        # 選擇數值特徵
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        features = numeric_features[:12]  # 限制為前12個特徵
    
    # 計算子圖佈局
    n_features = len(features)
    n_rows = (n_features + n_cols - 1) // n_cols
    
    # 創建圖表
    fig, axes = plt.subplots(n_rows, n_cols, 
                            figsize=(figsize_per_plot[0] * n_cols, 
                                    figsize_per_plot[1] * n_rows))
    
    # 扁平化 axes 數組以便迭代
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    # 設置繪圖風格
    plt.style.use('seaborn-v0_8-darkgrid')
    
    for idx, feature in enumerate(features):
        if idx >= len(axes):
            break
            
        ax = axes[idx]
        
        # 繪製箱形圖
        boxplot = ax.boxplot(df[feature].dropna(), patch_artist=True)
        
        # 設置箱形圖顏色
        boxplot['boxes'][0].set_facecolor('lightblue')
        boxplot['medians'][0].set_color('red')
        boxplot['fliers'][0].set_marker('o')
        boxplot['fliers'][0].set_markersize(5)
        boxplot['fliers'][0].set_markerfacecolor('red')
        boxplot['fliers'][0].set_markeredgecolor('red')
        
        # 計算異常值數量
        Q1 = df[feature].quantile(0.25)
        Q3 = df[feature].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df[feature] < lower_bound) | (df[feature] > upper_bound)][feature]
        
        # 設置子圖屬性
        ax.set_xlabel(feature, fontsize=10)
        ax.set_ylabel('數值', fontsize=10)
        ax.set_title(f'{feature}\n異常值: {len(outliers)}', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    # 隱藏多餘的子圖
    for idx in range(len(features), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('異常值檢測（箱形圖）', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()


def main():
    """主函數：演示可視化功能的使用"""
    print("特徵可視化模塊演示")
    print("=" * 50)
    
    # 創建示例數據
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_clusters_per_class=2,
        weights=[0.95, 0.05],  # 不平衡數據
        random_state=42
    )
    
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    df['Class'] = y
    
    print(f"數據形狀: {df.shape}")
    print(f"欺詐比例: {y.mean():.2%}")
    
    # 演示特徵重要性圖
    print("\n1. 特徵重要性圖:")
    importance_data = pd.DataFrame({
        'feature': [f'feature_{i}' for i in range(20)],
        'importance': np.random.rand(20) * 100
    })
    importance_data = importance_data.sort_values('importance', ascending=False)
    
    plot_feature_importance(importance_data, title='示例特徵重要性')
    
    # 演示相關性矩陣
    print("\n2. 相關性矩陣:")
    plot_correlation_matrix(df, target_col='Class', threshold=0.6)
    
    # 演示類別分佈圖
    print("\n3. 類別分佈圖:")
    plot_class_distribution({
        '原始數據': df['Class'],
        '平衡後數據': pd.Series([0] * 500 + [1] * 500)  # 示例平衡數據
    })
    
    # 演示特徵分佈圖
    print("\n4. 特徵分佈圖:")
    plot_feature_distributions(df, target_col='Class', 
                              features=['feature_0', 'feature_1', 'feature_2', 'feature_3'])
    
    # 演示異常值檢測圖
    print("\n5. 異常值檢測圖:")
    plot_outliers_detection(df, features=['feature_0', 'feature_1', 'feature_2', 'feature_3'])
    
    print("\n✅ 可視化演示完成！")


if __name__ == "__main__":
    main()
