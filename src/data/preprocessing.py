"""
數據預處理模塊

此模塊包含數據預處理功能，包括缺失值處理、異常值檢測、特徵標準化和數據分割。
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """數據預處理器類別"""
    
    def __init__(self, random_state=42):
        """
        初始化數據預處理器
        
        參數:
        random_state: 隨機種子
        """
        self.random_state = random_state
        self.scaler = None
        self.outlier_threshold = 3  # Z-score 異常值閾值
        
    def handle_missing_values(self, df, strategy='mean'):
        """
        處理缺失值
        
        參數:
        df: pandas DataFrame
        strategy: 處理策略 ('mean', 'median', 'mode', 'drop')
        
        返回:
        處理後的 DataFrame
        """
        df_clean = df.copy()
        
        # 檢查缺失值
        missing_values = df_clean.isnull().sum().sum()
        if missing_values == 0:
            print("無缺失值需要處理")
            return df_clean
        
        print(f"發現 {missing_values} 個缺失值")
        
        # 根據策略處理缺失值
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        
        if strategy == 'mean':
            for col in numeric_cols:
                if df_clean[col].isnull().any():
                    df_clean[col].fillna(df_clean[col].mean(), inplace=True)
        elif strategy == 'median':
            for col in numeric_cols:
                if df_clean[col].isnull().any():
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
        elif strategy == 'mode':
            for col in numeric_cols:
                if df_clean[col].isnull().any():
                    df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        elif strategy == 'drop':
            df_clean.dropna(inplace=True)
            print(f"刪除了 {missing_values} 個缺失值所在的行")
        
        # 檢查分類變量的缺失值
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_clean[col].isnull().any():
                df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        
        print(f"缺失值處理完成，剩餘缺失值: {df_clean.isnull().sum().sum()}")
        return df_clean
    
    def detect_outliers(self, df, method='zscore'):
        """
        檢測異常值
        
        參數:
        df: pandas DataFrame
        method: 檢測方法 ('zscore', 'iqr')
        
        返回:
        異常值索引列表
        """
        df_numeric = df.select_dtypes(include=[np.number])
        outliers = []
        
        if method == 'zscore':
            # 使用 Z-score 方法檢測異常值
            z_scores = np.abs(stats.zscore(df_numeric))
            outlier_mask = (z_scores > self.outlier_threshold).any(axis=1)
            outliers = df_numeric[outlier_mask].index.tolist()
            
        elif method == 'iqr':
            # 使用 IQR 方法檢測異常值
            for col in df_numeric.columns:
                Q1 = df_numeric[col].quantile(0.25)
                Q3 = df_numeric[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                col_outliers = df_numeric[(df_numeric[col] < lower_bound) | 
                                         (df_numeric[col] > upper_bound)].index.tolist()
                outliers.extend(col_outliers)
            
            # 移除重複的索引
            outliers = list(set(outliers))
        
        return outliers
    
    def handle_outliers(self, df, method='cap'):
        """
        處理異常值
        
        參數:
        df: pandas DataFrame
        method: 處理方法 ('cap', 'remove', 'ignore')
        
        返回:
        處理後的 DataFrame
        """
        df_processed = df.copy()
        outliers = self.detect_outliers(df_processed)
        
        if not outliers:
            print("未檢測到異常值")
            return df_processed
        
        print(f"檢測到 {len(outliers)} 個異常值")
        
        if method == 'cap':
            # 使用 Winsorization 方法限制異常值
            df_numeric = df_processed.select_dtypes(include=[np.number])
            for col in df_numeric.columns:
                Q1 = df_numeric[col].quantile(0.01)  # 使用 1% 和 99% 分位數
                Q3 = df_numeric[col].quantile(0.99)
                df_processed[col] = df_processed[col].clip(lower=Q1, upper=Q3)
            print("異常值已限制在 1%-99% 分位數範圍內")
            
        elif method == 'remove':
            # 移除包含異常值的行
            df_processed = df_processed.drop(outliers)
            print(f"移除了 {len(outliers)} 個包含異常值的行")
            
        elif method == 'ignore':
            print("保留異常值不處理")
            
        return df_processed
    
    def scale_features(self, df, method='standard', exclude_cols=None):
        """
        標準化特徵
        
        參數:
        df: pandas DataFrame
        method: 標準化方法 ('standard', 'robust', 'minmax')
        exclude_cols: 不需要標準化的列名列表
        
        返回:
        標準化後的 DataFrame
        """
        if exclude_cols is None:
            exclude_cols = []
        
        df_scaled = df.copy()
        
        # 識別需要標準化的數值列
        numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns
        scale_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        if not scale_cols:
            print("無需標準化的數值特徵")
            return df_scaled
        
        # 根據方法選擇標準化器
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"不支持的標準化方法: {method}")
        
        # 標準化特徵
        df_scaled[scale_cols] = self.scaler.fit_transform(df_scaled[scale_cols])
        print(f"已標準化 {len(scale_cols)} 個特徵 (方法: {method})")
        
        return df_scaled
    
    def split_data(self, df, target_col, test_size=0.2, stratify=True):
        """
        分割數據為訓練集和測試集
        
        參數:
        df: pandas DataFrame
        target_col: 目標變量列名
        test_size: 測試集比例
        stratify: 是否進行分層抽樣
        
        返回:
        X_train, X_test, y_train, y_test
        """
        # 分離特徵和目標變量
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        
        # 設置分層參數
        stratify_param = y if stratify else None
        
        # 分割數據
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=self.random_state,
            stratify=stratify_param
        )
        
        print(f"數據分割完成:")
        print(f"  訓練集: {X_train.shape[0]} 筆樣本")
        print(f"  測試集: {X_test.shape[0]} 筆樣本")
        print(f"  特徵數量: {X_train.shape[1]}")
        
        # 檢查類別分佈
        if stratify:
            train_fraud_ratio = y_train.mean() * 100
            test_fraud_ratio = y_test.mean() * 100
            print(f"  訓練集欺詐比例: {train_fraud_ratio:.2f}%")
            print(f"  測試集欺詐比例: {test_fraud_ratio:.2f}%")
        
        return X_train, X_test, y_train, y_test
    
    def get_preprocessing_summary(self, df_before, df_after):
        """
        獲取預處理摘要
        
        參數:
        df_before: 預處理前的 DataFrame
        df_after: 預處理後的 DataFrame
        
        返回:
        預處理摘要字典
        """
        summary = {
            'original_shape': df_before.shape,
            'processed_shape': df_after.shape,
            'missing_values_before': df_before.isnull().sum().sum(),
            'missing_values_after': df_after.isnull().sum().sum(),
            'outliers_detected': len(self.detect_outliers(df_before)),
            'numeric_features': df_before.select_dtypes(include=[np.number]).shape[1],
            'categorical_features': df_before.select_dtypes(include=['object']).shape[1]
        }
        
        return summary


def main():
    """主函數 - 用於測試"""
    # 示例用法
    print("數據預處理模塊測試")
    print("=" * 50)
    
    # 創建示例數據
    np.random.seed(42)
    data = {
        'feature1': np.random.randn(100),
        'feature2': np.random.randn(100),
        'target': np.random.randint(0, 2, 100)
    }
    df = pd.DataFrame(data)
    
    # 添加一些缺失值和異常值
    df.loc[10:15, 'feature1'] = np.nan
    df.loc[0, 'feature2'] = 10  # 異常值
    
    # 初始化預處理器
    preprocessor = DataPreprocessor()
    
    # 處理缺失值
    df_clean = preprocessor.handle_missing_values(df, strategy='mean')
    
    # 檢測異常值
    outliers = preprocessor.detect_outliers(df_clean)
    print(f"檢測到異常值索引: {outliers[:5]}...")
    
    # 處理異常值
    df_processed = preprocessor.handle_outliers(df_clean, method='cap')
    
    # 標準化特徵
    df_scaled = preprocessor.scale_features(df_processed, method='standard')
    
    # 分割數據
    X_train, X_test, y_train, y_test = preprocessor.split_data(
        df_scaled, target_col='target', test_size=0.2
    )
    
    print("\n預處理完成!")
    print(f"原始數據形狀: {df.shape}")
    print(f"處理後數據形狀: {df_scaled.shape}")


if __name__ == "__main__":
    main()