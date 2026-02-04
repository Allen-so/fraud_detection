"""
特徵提取模塊

此模塊包含特徵提取功能，包括時間特徵、金額特徵、交互特徵和多項式特徵的創建。
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')


class FeatureExtractor:
    """特徵提取器類別"""
    
    def __init__(self):
        """初始化特徵提取器"""
        self.extracted_features = []
        self.extraction_summary = {}
        
    def create_time_features(self, df, time_col='Time'):
        """
        從時間創建特徵
        
        參數:
        df: pandas DataFrame
        time_col: 時間列名
        
        返回:
        包含時間特徵的 DataFrame
        """
        df_extracted = df.copy()
        
        if time_col not in df_extracted.columns:
            print(f"警告: 未找到時間列 '{time_col}'")
            return df_extracted
        
        # 確保時間是數值類型
        if not pd.api.types.is_numeric_dtype(df_extracted[time_col]):
            try:
                df_extracted[time_col] = pd.to_numeric(df_extracted[time_col])
            except:
                print(f"警告: 無法將列 '{time_col}' 轉換為數值類型")
                return df_extracted
        
        print(f"從時間列 '{time_col}' 創建特徵...")
        
        # 基本時間特徵
        time_values = df_extracted[time_col]
        
        # 1. 時間段特徵 (小時)
        if 'Hour' not in df_extracted.columns:
            df_extracted['Hour'] = (time_values % (24 * 3600)) / 3600
        
        # 2. 一天中的時段 (數值編碼)
        df_extracted['TimeOfDay_encoded'] = pd.cut(
            df_extracted['Hour'],
            bins=[0, 6, 12, 18, 24],
            labels=False,  # 使用數值編碼 (0, 1, 2, 3) 而不是字符串標籤
            include_lowest=True
        )
        
        # 3. 是否夜間交易
        df_extracted['IsNight'] = ((df_extracted['Hour'] >= 22) | (df_extracted['Hour'] < 6)).astype(int)
        
        # 4. 是否高峰時段 (假設 9-17 為工作時間)
        df_extracted['IsPeakHour'] = ((df_extracted['Hour'] >= 9) & (df_extracted['Hour'] <= 17)).astype(int)
        
        # 5. 時間正弦餘弦變換 (捕捉周期性)
        df_extracted['Hour_sin'] = np.sin(2 * np.pi * df_extracted['Hour'] / 24)
        df_extracted['Hour_cos'] = np.cos(2 * np.pi * df_extracted['Hour'] / 24)
        
        # 6. 時間差異特徵 (與前一筆交易的時間差)
        df_extracted['TimeDiff'] = df_extracted[time_col].diff().fillna(0)
        
        # 7. 滾動統計特徵
        df_extracted['TimeRollingMean_10'] = df_extracted[time_col].rolling(window=10, min_periods=1).mean()
        df_extracted['TimeRollingStd_10'] = df_extracted[time_col].rolling(window=10, min_periods=1).std().fillna(0)
        
        # 8. 小時平方和立方特徵
        df_extracted['Hour_squared'] = df_extracted['Hour'] ** 2
        df_extracted['Hour_cubed'] = df_extracted['Hour'] ** 3
        
        # 記錄新增的特徵
        new_features = ['Hour', 'TimeOfDay_encoded', 'IsNight', 'IsPeakHour', 
                       'Hour_sin', 'Hour_cos', 'TimeDiff',
                       'TimeRollingMean_10', 'TimeRollingStd_10',
                       'Hour_squared', 'Hour_cubed']
        
        self.extracted_features.extend(new_features)
        self.extraction_summary['time_features'] = new_features
        
        print(f"創建了 {len(new_features)} 個時間相關特徵")
        return df_extracted
    
    def create_amount_features(self, df, amount_col='Amount'):
        """
        創建金額相關特徵
        
        參數:
        df: pandas DataFrame
        amount_col: 金額列名
        
        返回:
        包含金額特徵的 DataFrame
        """
        df_extracted = df.copy()
        
        if amount_col not in df_extracted.columns:
            print(f"警告: 未找到金額列 '{amount_col}'")
            return df_extracted
        
        # 確保金額是數值類型
        if not pd.api.types.is_numeric_dtype(df_extracted[amount_col]):
            try:
                df_extracted[amount_col] = pd.to_numeric(df_extracted[amount_col])
            except:
                print(f"警告: 無法將列 '{amount_col}' 轉換為數值類型")
                return df_extracted
        
        print(f"從金額列 '{amount_col}' 創建特徵...")
        
        amount_values = df_extracted[amount_col]
        
        # 1. 金額對數變換 (處理偏態分佈)
        df_extracted['Amount_log'] = np.log1p(np.abs(amount_values)) * np.sign(amount_values)
        
        # 2. 金額分箱 (數值編碼，而不是字符串標籤)
        # 使用 qcut 創建分箱，但使用數值編碼而不是字符串標籤
        df_extracted['Amount_bin_encoded'] = pd.qcut(
            amount_values,
            q=5,
            labels=False  # 使用數值編碼 (0, 1, 2, 3, 4) 而不是字符串標籤
        )
        
        # 3. 是否大額交易 (超過 95% 分位數)
        amount_95 = amount_values.quantile(0.95)
        df_extracted['IsLargeAmount'] = (amount_values > amount_95).astype(int)
        
        # 4. 是否小額交易 (低於 5% 分位數)
        amount_05 = amount_values.quantile(0.05)
        df_extracted['IsSmallAmount'] = (amount_values < amount_05).astype(int)
        
        # 5. 金額標準化分數
        amount_mean = amount_values.mean()
        amount_std = amount_values.std()
        if amount_std > 0:
            df_extracted['Amount_zscore'] = (amount_values - amount_mean) / amount_std
        else:
            df_extracted['Amount_zscore'] = 0
        
        # 6. 金額與平均值的比率
        if amount_mean > 0:
            df_extracted['Amount_ratio_to_mean'] = amount_values / amount_mean
        else:
            df_extracted['Amount_ratio_to_mean'] = 0
        
        # 7. 滾動統計特徵
        df_extracted['AmountRollingMean_10'] = amount_values.rolling(window=10, min_periods=1).mean()
        df_extracted['AmountRollingStd_10'] = amount_values.rolling(window=10, min_periods=1).std().fillna(0)
        
        # 8. 金額變化率
        df_extracted['Amount_pct_change'] = amount_values.pct_change().fillna(0)
        
        # 9. 金額平方和立方特徵
        df_extracted['Amount_squared'] = amount_values ** 2
        df_extracted['Amount_cubed'] = amount_values ** 3
        
        # 記錄新增的特徵
        new_features = ['Amount_log', 'Amount_bin_encoded', 'IsLargeAmount', 'IsSmallAmount',
                       'Amount_zscore', 'Amount_ratio_to_mean',
                       'AmountRollingMean_10', 'AmountRollingStd_10', 'Amount_pct_change',
                       'Amount_squared', 'Amount_cubed']
        
        self.extracted_features.extend(new_features)
        self.extraction_summary['amount_features'] = new_features
        
        print(f"創建了 {len(new_features)} 個金額相關特徵")
        return df_extracted
    
    def create_interaction_features(self, df, feature_pairs=None):
        """
        創建交互特徵
        
        參數:
        df: pandas DataFrame
        feature_pairs: 要創建交互的特徵對列表 [(feature1, feature2), ...]
        
        返回:
        包含交互特徵的 DataFrame
        """
        df_extracted = df.copy()
        
        # 選擇數值列進行交互
        numeric_cols = df_extracted.select_dtypes(include=[np.number]).columns.tolist()
        
        # 移除目標變量（如果存在）
        if 'Class' in numeric_cols:
            numeric_cols.remove('Class')
        
        if not feature_pairs:
            # 自動選擇 top 特徵進行交互
            if len(numeric_cols) >= 5:
                # 選擇方差最大的5個特徵
                variances = df_extracted[numeric_cols].var().sort_values(ascending=False)
                top_features = variances.head(5).index.tolist()
                
                # 創建特徵對
                feature_pairs = []
                for i in range(len(top_features)):
                    for j in range(i+1, len(top_features)):
                        feature_pairs.append((top_features[i], top_features[j]))
            else:
                # 如果特徵太少，使用所有可能的組合
                feature_pairs = []
                for i in range(len(numeric_cols)):
                    for j in range(i+1, len(numeric_cols)):
                        feature_pairs.append((numeric_cols[i], numeric_cols[j]))
        
        print(f"創建交互特徵...")
        new_features = []
        
        for feature1, feature2 in feature_pairs:
            if feature1 in df_extracted.columns and feature2 in df_extracted.columns:
                # 確保都是數值類型
                if (pd.api.types.is_numeric_dtype(df_extracted[feature1]) and 
                    pd.api.types.is_numeric_dtype(df_extracted[feature2])):
                    
                    # 1. 乘積交互
                    interaction_name = f'{feature1}_x_{feature2}'
                    df_extracted[interaction_name] = df_extracted[feature1] * df_extracted[feature2]
                    new_features.append(interaction_name)
                    
                    # 2. 比率交互
                    ratio_name = f'{feature1}_div_{feature2}'
                    # 避免除以零，將零替換為一個很小的值
                    denominator = df_extracted[feature2].copy()
                    # 將分母轉換為浮點數以避免整數除法問題
                    denominator = denominator.astype(float)
                    denominator[denominator == 0] = 1e-10  # 避免除以零
                    df_extracted[ratio_name] = df_extracted[feature1].astype(float) / denominator
                    new_features.append(ratio_name)
                    
                    # 3. 差異交互
                    diff_name = f'{feature1}_minus_{feature2}'
                    df_extracted[diff_name] = df_extracted[feature1] - df_extracted[feature2]
                    new_features.append(diff_name)
        
        self.extracted_features.extend(new_features)
        self.extraction_summary['interaction_features'] = new_features
        
        print(f"創建了 {len(new_features)} 個交互特徵")
        return df_extracted
    
    def create_polynomial_features(self, df, degree=2, include_bias=False):
        """
        創建多項式特徵
        
        參數:
        df: pandas DataFrame
        degree: 多項式次數
        include_bias: 是否包含偏差項
        
        返回:
        包含多項式特徵的 DataFrame
        """
        df_extracted = df.copy()
        
        # 選擇數值列
        numeric_cols = df_extracted.select_dtypes(include=[np.number]).columns.tolist()
        
        # 移除目標變量（如果存在）
        if 'Class' in numeric_cols:
            numeric_cols.remove('Class')
        
        if len(numeric_cols) == 0:
            print("警告: 沒有數值特徵可用於創建多項式特徵")
            return df_extracted
        
        print(f"創建 {degree} 次多項式特徵...")
        
        # 處理 NaN 值 - 用列平均值填充
        X_numeric = df_extracted[numeric_cols].values
        X_numeric_filled = np.where(
            np.isnan(X_numeric),
            np.nanmean(X_numeric, axis=0),
            X_numeric
        )
        
        # 檢查是否還有 NaN
        if np.isnan(X_numeric_filled).any():
            print("警告: 數據中仍有 NaN 值，使用 0 填充")
            X_numeric_filled = np.nan_to_num(X_numeric_filled)
        
        # 初始化多項式特徵轉換器
        poly = PolynomialFeatures(
            degree=degree,
            include_bias=include_bias,
            interaction_only=False
        )
        
        # 創建多項式特徵
        X_poly = poly.fit_transform(X_numeric_filled)
        
        # 獲取特徵名稱
        feature_names = poly.get_feature_names_out(numeric_cols)
        
        # 移除原始特徵名稱（我們只保留新的多項式特徵）
        poly_feature_names = []
        poly_feature_indices = []
        for i, name in enumerate(feature_names):
            # 跳過原始特徵和偏差項
            if name not in numeric_cols and name != '1':
                poly_feature_names.append(name)
                poly_feature_indices.append(i)
        
        # 創建多項式特徵 DataFrame
        poly_df = pd.DataFrame(
            X_poly[:, poly_feature_indices],  # 只選擇多項式特徵
            columns=poly_feature_names,
            index=df_extracted.index
        )
        
        # 合併到原始 DataFrame
        df_extracted = pd.concat([df_extracted, poly_df], axis=1)
        
        # 記錄新增的特徵
        self.extracted_features.extend(poly_feature_names)
        self.extraction_summary['polynomial_features'] = poly_feature_names
        
        print(f"創建了 {len(poly_feature_names)} 個多項式特徵")
        return df_extracted
    
    def create_aggregate_features(self, df, group_col=None, agg_cols=None):
        """
        創建聚合特徵
        
        參數:
        df: pandas DataFrame
        group_col: 分組列名
        agg_cols: 要聚合的列名列表
        
        返回:
        包含聚合特徵的 DataFrame
        """
        df_extracted = df.copy()
        
        if group_col is None or group_col not in df_extracted.columns:
            print(f"警告: 未找到分組列 '{group_col}'")
            return df_extracted
        
        if agg_cols is None:
            # 選擇數值列進行聚合
            agg_cols = df_extracted.select_dtypes(include=[np.number]).columns.tolist()
            # 移除分組列和目標變量
            if group_col in agg_cols:
                agg_cols.remove(group_col)
            if 'Class' in agg_cols:
                agg_cols.remove('Class')
        
        print(f"創建聚合特徵 (按 '{group_col}' 分組)...")
        
        # 計算聚合統計量
        agg_stats = df_extracted.groupby(group_col)[agg_cols].agg([
            'mean', 'std', 'min', 'max', 'count'
        ])
        
        # 扁平化列名
        agg_stats.columns = [f'{col[0]}_{col[1]}_{group_col}' for col in agg_stats.columns]
        
        # 重置索引以便合併
        agg_stats = agg_stats.reset_index()
        
        # 合併回原始 DataFrame
        df_extracted = df_extracted.merge(agg_stats, on=group_col, how='left')
        
        # 記錄新增的特徵
        new_features = agg_stats.columns.tolist()
        if group_col in new_features:
            new_features.remove(group_col)
        
        self.extracted_features.extend(new_features)
        self.extraction_summary['aggregate_features'] = new_features
        
        print(f"創建了 {len(new_features)} 個聚合特徵")
        return df_extracted
    
    def remove_highly_correlated_features(self, df, threshold=0.95):
        """
        移除高度相關的特徵
        
        參數:
        df: pandas DataFrame
        threshold: 相關性閾值
        
        返回:
        移除高度相關特徵後的 DataFrame
        """
        df_clean = df.copy()
        
        # 選擇數值列
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) < 2:
            return df_clean
        
        # 計算相關性矩陣
        corr_matrix = df_clean[numeric_cols].corr().abs()
        
        # 創建上三角矩陣
        upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # 找出相關性超過閾值的特徵對
        to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > threshold)]
        
        if to_drop:
            print(f"移除 {len(to_drop)} 個高度相關的特徵: {to_drop}")
            df_clean = df_clean.drop(columns=to_drop)
            
            # 更新提取的特徵列表
            self.extracted_features = [f for f in self.extracted_features if f not in to_drop]
            
            # 更新摘要
            for key in self.extraction_summary:
                self.extraction_summary[key] = [f for f in self.extraction_summary[key] if f not in to_drop]
        
        return df_clean
    
    def get_extraction_summary(self):
        """
        獲取特徵提取摘要
        
        返回:
        提取摘要字典
        """
        summary = {
            'total_extracted': len(self.extracted_features),
            'extracted_features': self.extracted_features,
            'extraction_details': self.extraction_summary
        }
        
        # 添加每個類型的數量
        for feature_type, features in self.extraction_summary.items():
            summary[f'{feature_type}_count'] = len(features)
        
        return summary


def main():
    """主函數 - 用於測試"""
    print("特徵提取模塊測試")
    print("=" * 50)
    
    # 創建示例數據
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'Time': np.cumsum(np.random.exponential(300, n_samples)),  # 交易時間
        'Amount': np.random.lognormal(3, 1, n_samples),  # 交易金額
        'V1': np.random.randn(n_samples),
        'V2': np.random.randn(n_samples),
        'Class': np.random.randint(0, 2, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # 初始化特徵提取器
    extractor = FeatureExtractor()
    
    # 創建時間特徵
    print("\n1. 創建時間特徵:")
    df_time = extractor.create_time_features(df, time_col='Time')
    print(f"   新增特徵: {extractor.extraction_summary.get('time_features', [])}")
    
    # 創建金額特徵
    print("\n2. 創建金額特徵:")
    df_amount = extractor.create_amount_features(df_time, amount_col='Amount')
    print(f"   新增特徵: {extractor.extraction_summary.get('amount_features', [])}")
    
    # 創建交互特徵
    print("\n3. 創建交互特徵:")
    df_interaction = extractor.create_interaction_features(df_amount)
    print(f"   新增特徵: {extractor.extraction_summary.get('interaction_features', [])}")
    
    # 創建多項式特徵
    print("\n4. 創建多項式特徵:")
    df_poly = extractor.create_polynomial_features(df_interaction, degree=2)
    print(f"   新增特徵: {len(extractor.extraction_summary.get('polynomial_features', []))} 個多項式特徵")
    
    # 移除高度相關的特徵
    print("\n5. 移除高度相關的特徵:")
    df_final = extractor.remove_highly_correlated_features(df_poly, threshold=0.95)
    
    # 顯示摘要
    summary = extractor.get_extraction_summary()
    print(f"\n特徵提取摘要:")
    print(f"  總共提取了 {summary['total_extracted']} 個特徵")
    
    for feature_type, features in summary['extraction_details'].items():
        if features:
            print(f"  {feature_type}: {len(features)} 個特徵")
    
    print(f"\n原始數據形狀: {df.shape}")
    print(f"提取後數據形狀: {df_final.shape}")
    
    # 顯示部分新增特徵
    new_cols = [col for col in df_final.columns if col not in df.columns]
    print(f"\n新增特徵示例 (前10個): {new_cols[:10]}")


if __name__ == "__main__":
    main()
