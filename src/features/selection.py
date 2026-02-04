"""
特徵選擇模塊

此模塊包含特徵選擇功能，包括相關性分析、互信息評分、遞歸特徵消除和基於模型的特徵重要性。
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import (
    mutual_info_classif,
    SelectKBest,
    RFE,
    SelectFromModel
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class FeatureSelector:
    """特徵選擇器類別"""
    
    def __init__(self, random_state=42):
        """
        初始化特徵選擇器
        
        參數:
        random_state: 隨機種子
        """
        self.random_state = random_state
        self.selected_features = []
        self.feature_scores = {}
        
    def correlation_analysis(self, df, target_col, threshold=0.1):
        """
        相關性分析
        
        參數:
        df: pandas DataFrame
        target_col: 目標變量列名
        threshold: 相關性閾值
        
        返回:
        相關性分數 Series (按絕對值排序)
        """
        # 計算與目標變量的相關性
        correlations = df.corr()[target_col].drop(target_col)
        
        # 按絕對值排序
        abs_correlations = correlations.abs().sort_values(ascending=False)
        
        # 篩選超過閾值的特徵
        significant_features = abs_correlations[abs_correlations > threshold]
        
        print(f"相關性分析完成:")
        print(f"  總特徵數: {len(correlations)}")
        print(f"  相關性 > {threshold} 的特徵數: {len(significant_features)}")
        
        # 保存分數
        self.feature_scores['correlation'] = correlations
        
        return abs_correlations
    
    def mutual_information(self, df, target_col, n_features='all'):
        """
        互信息評分
        
        參數:
        df: pandas DataFrame
        target_col: 目標變量列名
        n_features: 選擇的特徵數量 ('all' 或整數)
        
        返回:
        互信息分數 Series
        """
        # 分離特徵和目標變量
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        
        # 確保目標變量是整數類型（分類問題）
        if y.dtype != 'int':
            # 嘗試轉換為整數
            try:
                y = y.astype(int)
            except:
                # 如果無法轉換，使用分箱
                print("警告: 目標變量不是整數，使用分箱轉換為類別")
                y = pd.qcut(y, q=5, labels=False)
        
        # 計算互信息
        mi_scores = mutual_info_classif(X, y, random_state=self.random_state)
        
        # 創建分數 Series
        mi_series = pd.Series(mi_scores, index=X.columns)
        mi_series = mi_series.sort_values(ascending=False)
        
        # 選擇特徵
        if n_features != 'all':
            mi_series = mi_series.head(n_features)
        
        print(f"互信息評分完成:")
        print(f"  計算了 {len(mi_scores)} 個特徵的互信息")
        print(f"  最高互信息: {mi_series.max():.4f}")
        print(f"  最低互信息: {mi_series.min():.4f}")
        
        # 保存分數
        self.feature_scores['mutual_information'] = mi_series
        
        return mi_series
    
    def recursive_feature_elimination(self, X, y, n_features=10, estimator=None):
        """
        遞歸特徵消除 (RFE)
        
        參數:
        X: 特徵 DataFrame
        y: 目標變量 Series
        n_features: 要選擇的特徵數量
        estimator: 基礎估計器 (None 則使用 LogisticRegression)
        
        返回:
        選擇的特徵列表和 RFE 對象
        """
        if estimator is None:
            estimator = LogisticRegression(
                random_state=self.random_state,
                max_iter=1000
            )
        
        # 初始化 RFE
        rfe = RFE(
            estimator=estimator,
            n_features_to_select=n_features,
            step=1
        )
        
        # 擬合 RFE
        rfe.fit(X, y)
        
        # 獲取選擇的特徵
        selected_features = X.columns[rfe.support_].tolist()
        ranking = rfe.ranking_
        
        print(f"遞歸特徵消除完成:")
        print(f"  選擇了 {len(selected_features)} 個特徵")
        print(f"  特徵排名: {ranking}")
        
        # 保存結果
        self.feature_scores['rfe_ranking'] = pd.Series(ranking, index=X.columns)
        self.selected_features = selected_features
        
        return selected_features, rfe
    
    def feature_importance(self, X, y, estimator=None, n_features=10):
        """
        基於模型的特徵重要性
        
        參數:
        X: 特徵 DataFrame
        y: 目標變量 Series
        estimator: 基礎估計器 (None 則使用 RandomForestClassifier)
        n_features: 要選擇的特徵數量
        
        返回:
        特徵重要性分數 Series
        """
        if estimator is None:
            estimator = RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            )
        
        # 確保目標變量是整數類型（分類問題）
        if y.dtype != 'int':
            # 嘗試轉換為整數
            try:
                y = y.astype(int)
            except:
                # 如果無法轉換，使用分箱
                print("警告: 目標變量不是整數，使用分箱轉換為類別")
                y = pd.qcut(y, q=5, labels=False)
        
        # 擬合模型
        estimator.fit(X, y)
        
        # 獲取特徵重要性
        if hasattr(estimator, 'feature_importances_'):
            importances = estimator.feature_importances_
        elif hasattr(estimator, 'coef_'):
            importances = np.abs(estimator.coef_[0])
        else:
            raise ValueError("估計器沒有 feature_importances_ 或 coef_ 屬性")
        
        # 創建分數 Series
        importance_series = pd.Series(importances, index=X.columns)
        importance_series = importance_series.sort_values(ascending=False)
        
        # 選擇 top n 特徵
        top_features = importance_series.head(n_features)
        
        print(f"特徵重要性分析完成:")
        print(f"  計算了 {len(importances)} 個特徵的重要性")
        print(f"  最高重要性: {importance_series.max():.4f}")
        print(f"  最低重要性: {importance_series.min():.4f}")
        
        # 保存分數
        self.feature_scores['feature_importance'] = importance_series
        
        return importance_series
    
    def select_from_model(self, X, y, estimator=None, threshold='mean'):
        """
        使用 SelectFromModel 選擇特徵
        
        參數:
        X: 特徵 DataFrame
        y: 目標變量 Series
        estimator: 基礎估計器 (None 則使用 RandomForestClassifier)
        threshold: 選擇閾值 ('mean', 'median', 或具體數值)
        
        返回:
        選擇的特徵列表和 SelectFromModel 對象
        """
        if estimator is None:
            estimator = RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1
            )
        
        # 初始化 SelectFromModel
        selector = SelectFromModel(
            estimator=estimator,
            threshold=threshold,
            prefit=False
        )
        
        # 擬合選擇器
        selector.fit(X, y)
        
        # 獲取選擇的特徵
        selected_features = X.columns[selector.get_support()].tolist()
        
        print(f"SelectFromModel 選擇完成:")
        print(f"  選擇了 {len(selected_features)} 個特徵")
        print(f"  閾值: {threshold}")
        
        # 保存結果
        self.selected_features = selected_features
        
        return selected_features, selector
    
    def select_top_features(self, df, target_col, n_features=20, method='ensemble'):
        """
        綜合特徵選擇方法
        
        參數:
        df: pandas DataFrame
        target_col: 目標變量列名
        n_features: 要選擇的特徵數量
        method: 選擇方法 ('ensemble', 'correlation', 'mi', 'importance')
        
        返回:
        選擇的特徵列表
        """
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        
        if method == 'ensemble':
            # 使用集成方法：結合多種評分
            correlation_scores = self.correlation_analysis(df, target_col)
            mi_scores = self.mutual_information(df, target_col)
            importance_scores = self.feature_importance(X, y)
            
            # 標準化分數
            correlation_norm = self._normalize_scores(correlation_scores)
            mi_norm = self._normalize_scores(mi_scores)
            importance_norm = self._normalize_scores(importance_scores)
            
            # 計算綜合分數
            ensemble_scores = (correlation_norm + mi_norm + importance_norm) / 3
            ensemble_scores = ensemble_scores.sort_values(ascending=False)
            
            # 選擇 top n 特徵
            selected_features = ensemble_scores.head(n_features).index.tolist()
            
            print(f"集成特徵選擇完成:")
            print(f"  綜合了 3 種評分方法")
            print(f"  選擇了 {len(selected_features)} 個特徵")
            
            self.feature_scores['ensemble'] = ensemble_scores
            
        elif method == 'correlation':
            correlation_scores = self.correlation_analysis(df, target_col)
            selected_features = correlation_scores.head(n_features).index.tolist()
            
        elif method == 'mi':
            mi_scores = self.mutual_information(df, target_col)
            selected_features = mi_scores.head(n_features).index.tolist()
            
        elif method == 'importance':
            importance_scores = self.feature_importance(X, y)
            selected_features = importance_scores.head(n_features).index.tolist()
            
        else:
            raise ValueError(f"不支持的選擇方法: {method}")
        
        self.selected_features = selected_features
        return selected_features
    
    def _normalize_scores(self, scores):
        """標準化分數到 0-1 範圍"""
        if len(scores) == 0:
            return scores
        
        min_score = scores.min()
        max_score = scores.max()
        
        if max_score == min_score:
            return pd.Series(0.5, index=scores.index)
        
        normalized = (scores - min_score) / (max_score - min_score)
        return normalized
    
    def get_feature_ranking(self, method='ensemble'):
        """
        獲取特徵排名
        
        參數:
        method: 排名方法
        
        返回:
        特徵排名 DataFrame
        """
        if method not in self.feature_scores:
            raise ValueError(f"沒有 {method} 的評分數據")
        
        scores = self.feature_scores[method]
        ranking = pd.DataFrame({
            'feature': scores.index,
            'score': scores.values,
            'rank': range(1, len(scores) + 1)
        })
        
        return ranking
    
    def plot_feature_scores(self, method='ensemble', top_n=20):
        """
        繪製特徵分數圖 (需要在 Notebook 中調用)
        
        參數:
        method: 評分方法
        top_n: 顯示前 N 個特徵
        """
        import matplotlib.pyplot as plt
        
        if method not in self.feature_scores:
            raise ValueError(f"沒有 {method} 的評分數據")
        
        scores = self.feature_scores[method]
        top_scores = scores.head(top_n)
        
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(top_scores)), top_scores.values)
        plt.yticks(range(len(top_scores)), top_scores.index)
        plt.xlabel('特徵分數')
        plt.title(f'Top {top_n} 特徵 - {method}')
        plt.gca().invert_yaxis()  # 最高分在頂部
        
        # 添加數值標籤
        for i, (bar, score) in enumerate(zip(bars, top_scores.values)):
            plt.text(score, i, f'{score:.4f}', va='center')
        
        plt.tight_layout()
        plt.show()
    
    def get_selection_summary(self):
        """
        獲取特徵選擇摘要
        
        返回:
        選擇摘要字典
        """
        summary = {
            'selected_features': self.selected_features,
            'num_selected': len(self.selected_features),
            'available_scores': list(self.feature_scores.keys())
        }
        
        return summary


def main():
    """主函數 - 用於測試"""
    print("特徵選擇模塊測試")
    print("=" * 50)
    
    # 創建示例數據
    np.random.seed(42)
    n_samples = 100
    n_features = 20
    
    # 創建有相關性的特徵
    X = np.random.randn(n_samples, n_features)
    
    # 創建目標變量（與前5個特徵相關）
    y = (X[:, 0] + X[:, 1] * 0.5 + X[:, 2] * 0.3 + 
         X[:, 3] * 0.2 + X[:, 4] * 0.1 + np.random.randn(n_samples) * 0.1)
    y = (y > y.mean()).astype(int)
    
    # 創建 DataFrame
    feature_names = [f'feature_{i}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # 初始化特徵選擇器
    selector = FeatureSelector()
    
    # 相關性分析
    print("\n1. 相關性分析:")
    correlation_scores = selector.correlation_analysis(df, 'target', threshold=0.1)
    print(f"Top 5 相關特徵:")
    print(correlation_scores.head(5))
    
    # 互信息評分
    print("\n2. 互信息評分:")
    mi_scores = selector.mutual_information(df, 'target', n_features=10)
    print(f"Top 5 互信息特徵:")
    print(mi_scores.head(5))
    
    # 特徵重要性
    print("\n3. 特徵重要性:")
    X_data = df.drop('target', axis=1)
    y_data = df['target']
    importance_scores = selector.feature_importance(X_data, y_data, n_features=10)
    print(f"Top 5 重要性特徵:")
    print(importance_scores.head(5))
    
    # 集成選擇
    print("\n4. 集成特徵選擇:")
    selected_features = selector.select_top_features(
        df, 'target', n_features=10, method='ensemble'
    )
    print(f"選擇的特徵: {selected_features}")
    
    # 顯示摘要
    summary = selector.get_selection_summary()
    print(f"\n特徵選擇摘要:")
    print(f"  選擇的特徵數量: {summary['num_selected']}")
    print(f"  可用的評分方法: {summary['available_scores']}")


if __name__ == "__main__":
    main()