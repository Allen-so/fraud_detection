"""
採樣方法評估模塊

本模塊提供各種採樣方法的評估功能，包括：
1. 採樣方法比較
2. 採樣效果評估
3. 最佳採樣方法選擇
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix
)
from typing import Dict, List, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# 可選導入 matplotlib 和 seaborn
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    plt = None
    sns = None


class SamplingEvaluator:
    """
    採樣方法評估器
    
    用於評估不同採樣方法在欺詐檢測任務中的效果
    """
    
    def __init__(self, random_state: int = 42):
        """
        初始化採樣評估器
        
        Args:
            random_state: 隨機種子
        """
        self.random_state = random_state
        self.results = {}
        
    def evaluate_sampling_methods(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sampling_methods: Dict[str, Any],
        cv_folds: int = 5
    ) -> pd.DataFrame:
        """
        評估多種採樣方法
        
        Args:
            X: 特徵數據
            y: 目標變量
            sampling_methods: 採樣方法字典 {方法名稱: 採樣器實例}
            cv_folds: 交叉驗證折數
            
        Returns:
            評估結果 DataFrame
        """
        results = []
        
        # 創建交叉驗證分割器
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        for method_name, sampler in sampling_methods.items():
            print(f"評估採樣方法: {method_name}")
            
            fold_scores = []
            
            for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
                # 分割數據
                X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
                y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
                
                # 應用採樣方法
                try:
                    if sampler is None:
                        # 不採樣（基準）
                        X_resampled, y_resampled = X_train_fold, y_train_fold
                    else:
                        X_resampled, y_resampled = sampler.fit_resample(X_train_fold, y_train_fold)
                    
                    # 訓練模型
                    model = RandomForestClassifier(
                        n_estimators=100,
                        random_state=self.random_state,
                        n_jobs=-1
                    )
                    model.fit(X_resampled, y_resampled)
                    
                    # 預測
                    y_pred = model.predict(X_val_fold)
                    y_pred_proba = model.predict_proba(X_val_fold)[:, 1]
                    
                    # 計算指標
                    metrics = {
                        'accuracy': accuracy_score(y_val_fold, y_pred),
                        'precision': precision_score(y_val_fold, y_pred, zero_division=0),
                        'recall': recall_score(y_val_fold, y_pred, zero_division=0),
                        'f1': f1_score(y_val_fold, y_pred, zero_division=0),
                        'roc_auc': roc_auc_score(y_val_fold, y_pred_proba),
                        'confusion_matrix': confusion_matrix(y_val_fold, y_pred)
                    }
                    
                    fold_scores.append(metrics)
                    
                except Exception as e:
                    print(f"  折 {fold_idx + 1} 錯誤: {str(e)}")
                    continue
            
            if fold_scores:
                # 計算平均指標
                avg_metrics = {}
                for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
                    avg_metrics[metric] = np.mean([score[metric] for score in fold_scores])
                    avg_metrics[f'{metric}_std'] = np.std([score[metric] for score in fold_scores])
                
                # 保存結果
                result = {
                    'method': method_name,
                    **avg_metrics,
                    'num_samples_before': len(y_train_fold),
                    'num_samples_after': len(y_resampled) if sampler is not None else len(y_train_fold),
                    'fraud_ratio_before': y_train_fold.mean(),
                    'fraud_ratio_after': y_resampled.mean() if sampler is not None else y_train_fold.mean()
                }
                
                results.append(result)
                print(f"  {method_name}: F1={avg_metrics['f1']:.4f}, ROC-AUC={avg_metrics['roc_auc']:.4f}")
        
        # 創建結果 DataFrame
        results_df = pd.DataFrame(results)
        self.results = results_df
        
        return results_df
    
    def plot_comparison(self, results_df: Optional[pd.DataFrame] = None, 
                       metrics: List[str] = None) -> None:
        """
        繪製採樣方法比較圖
        
        Args:
            results_df: 評估結果 DataFrame
            metrics: 要比較的指標列表
        """
        if results_df is None:
            results_df = self.results
        
        if results_df is None or results_df.empty:
            print("沒有可視化的結果數據")
            return
        
        if metrics is None:
            metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        # 設置繪圖風格
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # 創建子圖
        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))
        
        if n_metrics == 1:
            axes = [axes]
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            
            # 提取數據
            methods = results_df['method'].values
            scores = results_df[metric].values
            errors = results_df.get(f'{metric}_std', np.zeros(len(methods)))
            
            # 創建條形圖
            bars = ax.bar(range(len(methods)), scores, yerr=errors, 
                         capsize=5, alpha=0.8)
            
            # 添加數值標籤
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{score:.3f}', ha='center', va='bottom', fontsize=9)
            
            # 設置圖表屬性
            ax.set_xlabel('採樣方法', fontsize=12)
            ax.set_ylabel(metric.upper(), fontsize=12)
            ax.set_title(f'{metric.upper()} 比較', fontsize=14, fontweight='bold')
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels(methods, rotation=45, ha='right')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def get_best_method(self, results_df: Optional[pd.DataFrame] = None, 
                       metric: str = 'f1') -> Dict[str, Any]:
        """
        獲取最佳採樣方法
        
        Args:
            results_df: 評估結果 DataFrame
            metric: 用於選擇最佳方法的指標
            
        Returns:
            最佳方法信息字典
        """
        if results_df is None:
            results_df = self.results
        
        if results_df is None or results_df.empty:
            return {}
        
        # 找到最佳方法
        best_idx = results_df[metric].idxmax()
        best_method = results_df.loc[best_idx].to_dict()
        
        print(f"最佳採樣方法 (基於 {metric.upper()}):")
        print(f"  方法: {best_method['method']}")
        print(f"  {metric.upper()}: {best_method[metric]:.4f}")
        print(f"  ROC-AUC: {best_method.get('roc_auc', 'N/A'):.4f}")
        print(f"  採樣後數據量: {best_method['num_samples_after']:,}")
        print(f"  欺詐比例: {best_method['fraud_ratio_after']:.2%}")
        
        return best_method
    
    def compare_class_distributions(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sampling_methods: Dict[str, Any],
        method_names: List[str] = None
    ) -> None:
        """
        比較不同採樣方法的類別分佈
        
        Args:
            X: 特徵數據
            y: 目標變量
            sampling_methods: 採樣方法字典
            method_names: 方法名稱列表
        """
        if method_names is None:
            method_names = list(sampling_methods.keys())
        
        # 收集類別分佈數據
        distributions = []
        labels = []
        
        # 原始分佈
        distributions.append(y.value_counts(normalize=True).values)
        labels.append('原始數據')
        
        # 各採樣方法的分佈
        for method_name, sampler in zip(method_names, sampling_methods.values()):
            if sampler is None:
                continue
            
            try:
                X_resampled, y_resampled = sampler.fit_resample(X, y)
                dist = y_resampled.value_counts(normalize=True).values
                distributions.append(dist)
                labels.append(method_name)
            except Exception as e:
                print(f"採樣方法 {method_name} 失敗: {str(e)}")
                continue
        
        # 繪製分佈圖
        plt.figure(figsize=(12, 6))
        
        x = np.arange(len(distributions))
        width = 0.35
        
        # 正常交易比例
        normal_ratios = [dist[0] if len(dist) > 0 else 0 for dist in distributions]
        # 欺詐交易比例
        fraud_ratios = [dist[1] if len(dist) > 1 else 0 for dist in distributions]
        
        bars1 = plt.bar(x - width/2, normal_ratios, width, label='正常交易', alpha=0.8)
        bars2 = plt.bar(x + width/2, fraud_ratios, width, label='欺詐交易', alpha=0.8)
        
        # 添加數值標籤
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.1%}', ha='center', va='bottom', fontsize=9)
        
        plt.xlabel('採樣方法', fontsize=12)
        plt.ylabel('類別比例', fontsize=12)
        plt.title('不同採樣方法的類別分佈比較', fontsize=14, fontweight='bold')
        plt.xticks(x, labels, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def main():
    """主函數：演示採樣評估器的使用"""
    print("採樣方法評估器演示")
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
    
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(20)])
    y_series = pd.Series(y)
    
    print(f"原始數據形狀: {X_df.shape}")
    print(f"欺詐比例: {y_series.mean():.2%}")
    
    # 創建採樣方法
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.under_sampling import RandomUnderSampler, NearMiss
    from imblearn.combine import SMOTETomek, SMOTEENN
    
    sampling_methods = {
        '無採樣': None,
        'SMOTE': SMOTE(random_state=42),
        'ADASYN': ADASYN(random_state=42),
        '隨機欠採樣': RandomUnderSampler(random_state=42),
        'NearMiss': NearMiss(version=1),
        'SMOTETomek': SMOTETomek(random_state=42),
        'SMOTEENN': SMOTEENN(random_state=42)
    }
    
    # 評估採樣方法
    evaluator = SamplingEvaluator(random_state=42)
    results = evaluator.evaluate_sampling_methods(X_df, y_series, sampling_methods, cv_folds=3)
    
    # 顯示結果
    print("\n評估結果:")
    print(results[['method', 'f1', 'roc_auc', 'precision', 'recall']].to_string())
    
    # 繪製比較圖
    evaluator.plot_comparison(results)
    
    # 獲取最佳方法
    best_method = evaluator.get_best_method(results, metric='f1')
    
    # 比較類別分佈
    evaluator.compare_class_distributions(X_df, y_series, sampling_methods)
    
    print("\n✅ 採樣評估完成！")


if __name__ == "__main__":
    main()