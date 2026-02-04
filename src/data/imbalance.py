"""
不平衡數據處理模塊

此模塊包含不平衡數據處理功能，包括 SMOTE、ADASYN、欠採樣和類別權重調整。
"""

import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler, NearMiss
from imblearn.combine import SMOTETomek, SMOTEENN
from sklearn.utils import class_weight
import warnings
warnings.filterwarnings('ignore')


class ImbalanceHandler:
    """不平衡數據處理器類別"""
    
    def __init__(self, random_state=42):
        """
        初始化不平衡處理器
        
        參數:
        random_state: 隨機種子
        """
        self.random_state = random_state
        self.sampling_methods_applied = []
        self.class_distribution = {}
        
    def analyze_class_distribution(self, y):
        """
        分析類別分佈
        
        參數:
        y: 目標變量 Series
        
        返回:
        類別分佈字典
        """
        # 確保目標變量是整數類型（分類問題）
        y_processed = y.copy()
        if y_processed.dtype != 'int':
            # 嘗試轉換為整數
            try:
                y_processed = y_processed.astype(int)
            except:
                # 如果無法轉換，使用分箱轉換為類別
                print("警告: 目標變量不是整數，使用分箱轉換為類別")
                y_processed = pd.qcut(y_processed, q=5, labels=False)
        
        class_counts = y_processed.value_counts()
        class_percentages = y_processed.value_counts(normalize=True) * 100
        
        distribution = {
            'class_counts': class_counts.to_dict(),
            'class_percentages': class_percentages.to_dict(),
            'total_samples': len(y_processed),
            'num_classes': len(class_counts),
            'imbalance_ratio': class_counts.max() / class_counts.min() if class_counts.min() > 0 else float('inf')
        }
        
        print(f"類別分佈分析:")
        print(f"  總樣本數: {distribution['total_samples']}")
        print(f"  類別數量: {distribution['num_classes']}")
        print(f"  不平衡比例: {distribution['imbalance_ratio']:.2f}")
        
        for class_val, count in class_counts.items():
            percentage = class_percentages[class_val]
            print(f"  類別 {class_val}: {count} 個樣本 ({percentage:.2f}%)")
        
        self.class_distribution = distribution
        return distribution
    
    def apply_smote(self, X, y, sampling_strategy='auto', k_neighbors=5):
        """
        應用 SMOTE (Synthetic Minority Over-sampling Technique)
        
        參數:
        X: 特徵 DataFrame
        y: 目標變量 Series
        sampling_strategy: 採樣策略
        k_neighbors: 最近鄰數量
        
        返回:
        平衡後的 X, y
        """
        print(f"應用 SMOTE...")
        
        # 確保目標變量是整數類型
        y_processed = y.copy()
        if y_processed.dtype != 'int':
            try:
                y_processed = y_processed.astype(int)
            except:
                # 如果無法轉換為整數，使用分箱
                print("警告: 目標變量不是整數，使用分箱轉換為類別")
                y_processed = pd.qcut(y_processed, q=5, labels=False)
        
        # 分析原始分佈
        original_dist = self.analyze_class_distribution(y_processed)
        
        # 初始化 SMOTE
        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            random_state=self.random_state,
            k_neighbors=k_neighbors
        )
        
        # 應用 SMOTE
        X_resampled, y_resampled = smote.fit_resample(X, y_processed)
        
        # 分析平衡後分佈
        resampled_dist = self.analyze_class_distribution(y_resampled)
        
        print(f"SMOTE 處理結果:")
        print(f"  原始樣本數: {X.shape[0]} -> 平衡後樣本數: {X_resampled.shape[0]}")
        print(f"  原始特徵數: {X.shape[1]} -> 平衡後特徵數: {X_resampled.shape[1]}")
        
        # 記錄應用的方法
        self.sampling_methods_applied.append({
            'method': 'SMOTE',
            'sampling_strategy': sampling_strategy,
            'k_neighbors': k_neighbors,
            'original_shape': X.shape,
            'resampled_shape': X_resampled.shape,
            'original_distribution': original_dist,
            'resampled_distribution': resampled_dist
        })
        
        return X_resampled, y_resampled
    
    def apply_adasyn(self, X, y, sampling_strategy='auto', n_neighbors=5):
        """
        應用 ADASYN (Adaptive Synthetic Sampling)
        
        參數:
        X: 特徵 DataFrame
        y: 目標變量 Series
        sampling_strategy: 採樣策略
        n_neighbors: 最近鄰數量
        
        返回:
        平衡後的 X, y
        """
        print(f"應用 ADASYN...")
        
        # 確保目標變量是整數類型
        y_processed = y.copy()
        if y_processed.dtype != 'int':
            try:
                y_processed = y_processed.astype(int)
            except:
                # 如果無法轉換為整數，使用分箱
                print("警告: 目標變量不是整數，使用分箱轉換為類別")
                y_processed = pd.qcut(y_processed, q=5, labels=False)
        
        # 分析原始分佈
        original_dist = self.analyze_class_distribution(y_processed)
        
        # 初始化 ADASYN
        adasyn = ADASYN(
            sampling_strategy=sampling_strategy,
            random_state=self.random_state,
            n_neighbors=n_neighbors
        )
        
        # 應用 ADASYN
        X_resampled, y_resampled = adasyn.fit_resample(X, y_processed)
        
        # 分析平衡後分佈
        resampled_dist = self.analyze_class_distribution(y_resampled)
        
        print(f"ADASYN 處理結果:")
        print(f"  原始樣本數: {X.shape[0]} -> 平衡後樣本數: {X_resampled.shape[0]}")
        print(f"  原始特徵數: {X.shape[1]} -> 平衡後特徵數: {X_resampled.shape[1]}")
        
        # 記錄應用的方法
        self.sampling_methods_applied.append({
            'method': 'ADASYN',
            'sampling_strategy': sampling_strategy,
            'n_neighbors': n_neighbors,
            'original_shape': X.shape,
            'resampled_shape': X_resampled.shape,
            'original_distribution': original_dist,
            'resampled_distribution': resampled_dist
        })
        
        return X_resampled, y_resampled
    
    def apply_undersampling(self, X, y, sampling_strategy='auto', method='random'):
        """
        應用欠採樣
        
        參數:
        X: 特徵 DataFrame
        y: 目標變量 Series
        sampling_strategy: 採樣策略
        method: 欠採樣方法 ('random', 'nearmiss')
        
        返回:
        平衡後的 X, y
        """
        print(f"應用欠採樣 ({method})...")
        
        # 分析原始分佈
        original_dist = self.analyze_class_distribution(y)
        
        # 選擇欠採樣方法
        if method == 'random':
            sampler = RandomUnderSampler(
                sampling_strategy=sampling_strategy,
                random_state=self.random_state
            )
        elif method == 'nearmiss':
            sampler = NearMiss(
                sampling_strategy=sampling_strategy,
                version=1
            )
        else:
            raise ValueError(f"不支持的欠採樣方法: {method}")
        
        # 應用欠採樣
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        # 分析平衡後分佈
        resampled_dist = self.analyze_class_distribution(y_resampled)
        
        print(f"欠採樣處理結果 ({method}):")
        print(f"  原始樣本數: {X.shape[0]} -> 平衡後樣本數: {X_resampled.shape[0]}")
        print(f"  樣本減少: {X.shape[0] - X_resampled.shape[0]} 個樣本")
        
        # 記錄應用的方法
        self.sampling_methods_applied.append({
            'method': f'Undersampling_{method}',
            'sampling_strategy': sampling_strategy,
            'original_shape': X.shape,
            'resampled_shape': X_resampled.shape,
            'original_distribution': original_dist,
            'resampled_distribution': resampled_dist
        })
        
        return X_resampled, y_resampled
    
    def apply_combined_sampling(self, X, y, method='smotetomek'):
        """
        應用組合採樣方法
        
        參數:
        X: 特徵 DataFrame
        y: 目標變量 Series
        method: 組合方法 ('smotetomek', 'smoteenn')
        
        返回:
        平衡後的 X, y
        """
        print(f"應用組合採樣 ({method})...")
        
        # 分析原始分佈
        original_dist = self.analyze_class_distribution(y)
        
        # 選擇組合採樣方法
        if method == 'smotetomek':
            sampler = SMOTETomek(random_state=self.random_state)
        elif method == 'smoteenn':
            sampler = SMOTEENN(random_state=self.random_state)
        else:
            raise ValueError(f"不支持的組合採樣方法: {method}")
        
        # 應用組合採樣
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        # 分析平衡後分佈
        resampled_dist = self.analyze_class_distribution(y_resampled)
        
        print(f"組合採樣處理結果 ({method}):")
        print(f"  原始樣本數: {X.shape[0]} -> 平衡後樣本數: {X_resampled.shape[0]}")
        print(f"  原始特徵數: {X.shape[1]} -> 平衡後特徵數: {X_resampled.shape[1]}")
        
        # 記錄應用的方法
        self.sampling_methods_applied.append({
            'method': f'Combined_{method}',
            'original_shape': X.shape,
            'resampled_shape': X_resampled.shape,
            'original_distribution': original_dist,
            'resampled_distribution': resampled_dist
        })
        
        return X_resampled, y_resampled
    
    def calculate_class_weights(self, y, method='balanced'):
        """
        計算類別權重
        
        參數:
        y: 目標變量 Series
        method: 權重計算方法 ('balanced', 'inverse', 'custom')
        
        返回:
        類別權重字典
        """
        print(f"計算類別權重 ({method})...")
        
        # 獲取類別標籤
        classes = np.unique(y)
        
        if method == 'balanced':
            # 使用 sklearn 的平衡權重
            weights = class_weight.compute_class_weight(
                class_weight='balanced',
                classes=classes,
                y=y
            )
            class_weights = dict(zip(classes, weights))
            
        elif method == 'inverse':
            # 使用類別頻率的倒數
            class_counts = y.value_counts().to_dict()
            total_samples = len(y)
            
            class_weights = {}
            for class_val in classes:
                class_weights[class_val] = total_samples / (len(classes) * class_counts[class_val])
        
        elif method == 'custom':
            # 自定義權重（例如，給少數類別更高權重）
            class_counts = y.value_counts().to_dict()
            max_count = max(class_counts.values())
            
            class_weights = {}
            for class_val in classes:
                class_weights[class_val] = max_count / class_counts[class_val]
        
        else:
            raise ValueError(f"不支持的權重計算方法: {method}")
        
        print(f"類別權重:")
        for class_val, weight in class_weights.items():
            print(f"  類別 {class_val}: {weight:.4f}")
        
        return class_weights
    
    def apply_class_weights(self, X, y, estimator, method='balanced'):
        """
        應用類別權重到估計器
        
        參數:
        X: 特徵 DataFrame
        y: 目標變量 Series
        estimator: 估計器對象
        method: 權重計算方法
        
        返回:
        配置了類別權重的估計器
        """
        print(f"應用類別權重到估計器...")
        
        # 計算類別權重
        class_weights = self.calculate_class_weights(y, method)
        
        # 設置估計器的類別權重
        if hasattr(estimator, 'class_weight'):
            estimator.set_params(class_weight=class_weights)
            print(f"已設置估計器的類別權重")
        else:
            print(f"警告: 估計器不支持 class_weight 參數")
        
        # 記錄應用的方法
        self.sampling_methods_applied.append({
            'method': f'ClassWeights_{method}',
            'class_weights': class_weights,
            'estimator_type': type(estimator).__name__
        })
        
        return estimator
    
    def compare_sampling_methods(self, X, y, methods=None):
        """
        比較不同的採樣方法
        
        參數:
        X: 特徵 DataFrame
        y: 目標變量 Series
        methods: 要比較的方法列表
        
        返回:
        比較結果字典
        """
        if methods is None:
            methods = ['smote', 'adasyn', 'undersampling_random', 'smotetomek']
        
        comparison_results = {}
        
        print(f"比較 {len(methods)} 種採樣方法...")
        
        for method in methods:
            print(f"\n方法: {method}")
            print("-" * 30)
            
            try:
                if method == 'smote':
                    X_resampled, y_resampled = self.apply_smote(X, y)
                elif method == 'adasyn':
                    X_resampled, y_resampled = self.apply_adasyn(X, y)
                elif method == 'undersampling_random':
                    X_resampled, y_resampled = self.apply_undersampling(X, y, method='random')
                elif method == 'undersampling_nearmiss':
                    X_resampled, y_resampled = self.apply_undersampling(X, y, method='nearmiss')
                elif method == 'smotetomek':
                    X_resampled, y_resampled = self.apply_combined_sampling(X, y, method='smotetomek')
                elif method == 'smoteenn':
                    X_resampled, y_resampled = self.apply_combined_sampling(X, y, method='smoteenn')
                else:
                    print(f"跳過不支持的方​​法: {method}")
                    continue
                
                # 計算類別分佈
                class_counts = pd.Series(y_resampled).value_counts().to_dict()
                class_percentages = {k: v/len(y_resampled)*100 for k, v in class_counts.items()}
                
                comparison_results[method] = {
                    'X_shape': X_resampled.shape,
                    'y_shape': y_resampled.shape,
                    'class_counts': class_counts,
                    'class_percentages': class_percentages,
                    'imbalance_ratio': max(class_counts.values()) / min(class_counts.values()) if min(class_counts.values()) > 0 else float('inf')
                }
                
            except Exception as e:
                print(f"方法 {method} 執行失敗: {e}")
                comparison_results[method] = {'error': str(e)}
        
        # 顯示比較結果
        print(f"\n{'='*60}")
        print("採樣方法比較結果")
        print(f"{'='*60}")
        
        print(f"\n{'方法':<25} {'樣本數':<12} {'多數類%':<12} {'少數類%':<12} {'不平衡比例':<12}")
        print(f"{'-'*80}")
        
        for method, results in comparison_results.items():
            if 'error' in results:
                print(f"{method:<25} {'ERROR':<12} {'-':<12} {'-':<12} {'-':<12}")
            else:
                majority_class = max(results['class_percentages'], key=results['class_percentages'].get)
                minority_class = min(results['class_percentages'], key=results['class_percentages'].get)
                
                print(f"{method:<25} "
                      f"{results['X_shape'][0]:<12} "
                      f"{results['class_percentages'][majority_class]:<12.2f} "
                      f"{results['class_percentages'][minority_class]:<12.2f} "
                      f"{results['imbalance_ratio']:<12.2f}")
        
        return comparison_results
    
    def get_handling_summary(self):
        """
        獲取不平衡處理摘要
        
        返回:
        處理摘要字典
        """
        summary = {
            'methods_applied': self.sampling_methods_applied,
            'original_distribution': self.class_distribution,
            'num_methods_applied': len(self.sampling_methods_applied)
        }
        
        return summary


def main():
    """主函數 - 用於測試"""
    print("不平衡數據處理模塊測試")
    print("=" * 50)
    
    # 創建不平衡示例數據
    np.random.seed(42)
    n_samples = 1000
    n_features = 10
    
    # 創建特徵
    X = np.random.randn(n_samples, n_features)
    
    # 創建高度不平衡的目標變量 (95% 類別 0, 5% 類別 1)
    y = np.zeros(n_samples)
    fraud_indices = np.random.choice(n_samples, size=50, replace=False)
    y[fraud_indices] = 1
    
    # 創建 DataFrame
    feature_names = [f'feature_{i}' for i in range(n_features)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name='target')
    
    # 初始化不平衡處理器
    handler = ImbalanceHandler()
    
    # 分析類別分佈
    print("\n1. 分析類別分佈:")
    distribution = handler.analyze_class_distribution(y_series)
    
    # 應用 SMOTE
    print("\n2. 應用 SMOTE:")
    X_smote, y_smote = handler.apply_smote(X_df, y_series)
    
    # 應用 ADASYN
    print("\n3. 應用 ADASYN:")
    X_adasyn, y_adasyn = handler.apply_adasyn(X_df, y_series)
    
    # 應用欠採樣
    print("\n4. 應用欠採樣:")
    X_under, y_under = handler.apply_undersampling(X_df, y_series, method='random')
    
    # 比較不同方法
    print("\n5. 比較不同採樣方法:")
    comparison = handler.compare_sampling_methods(X_df, y_series)
    
    # 計算類別權重
    print("\n6. 計算類別權重:")
    from sklearn.ensemble import RandomForestClassifier
    estimator = RandomForestClassifier(random_state=42)
    weighted_estimator = handler.apply_class_weights(X_df, y_series, estimator)
    
    # 顯示處理摘要
    summary = handler.get_handling_summary()
    print(f"\n不平衡處理摘要:")
    print(f"  應用了 {summary['num_methods_applied']} 種方法")
    
    for i, method_info in enumerate(summary['methods_applied'], 1):
        print(f"  方法 {i}: {method_info['method']}")
    
    print(f"\n原始數據形狀: {X_df.shape}")
    print(f"SMOTE後數據形狀: {X_smote.shape}")
    print(f"ADASYN後數據形狀: {X_adasyn.shape}")
    print(f"欠採樣後數據形狀: {X_under.shape}")


if __name__ == "__main__":
    main()
