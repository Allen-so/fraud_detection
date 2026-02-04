"""
數據清洗模塊

此模塊包含數據清洗功能，包括重複值處理、數據類型驗證和不一致值修正。
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class DataCleaner:
    """數據清洗器類別"""
    
    def __init__(self):
        """初始化數據清洗器"""
        self.cleaning_report = {}
        
    def remove_duplicates(self, df, subset=None, keep='first'):
        """
        移除重複數據
        
        參數:
        df: pandas DataFrame
        subset: 用於識別重複的列子集，None 表示所有列
        keep: 保留哪個重複項 ('first', 'last', False)
        
        返回:
        處理後的 DataFrame
        """
        df_clean = df.copy()
        
        # 檢查重複值
        duplicates = df_clean.duplicated(subset=subset, keep=False)
        duplicate_count = duplicates.sum()
        
        if duplicate_count == 0:
            print("無重複數據")
            self.cleaning_report['duplicates_removed'] = 0
            return df_clean
        
        print(f"發現 {duplicate_count} 個重複行")
        
        # 移除重複值
        df_clean = df_clean.drop_duplicates(subset=subset, keep=keep)
        
        removed_count = duplicate_count - df_clean.duplicated(subset=subset, keep=False).sum()
        print(f"移除了 {removed_count} 個重複行")
        
        self.cleaning_report['duplicates_removed'] = removed_count
        self.cleaning_report['remaining_duplicates'] = df_clean.duplicated(subset=subset, keep=False).sum()
        
        return df_clean
    
    def validate_data_types(self, df, expected_types=None):
        """
        驗證數據類型
        
        參數:
        df: pandas DataFrame
        expected_types: 預期的數據類型字典 {列名: 類型}
        
        返回:
        數據類型驗證報告
        """
        validation_report = {
            'columns_checked': [],
            'type_mismatches': [],
            'conversion_suggestions': []
        }
        
        current_dtypes = df.dtypes.to_dict()
        
        if expected_types is None:
            # 自動檢測預期類型
            expected_types = {}
            for col in df.columns:
                if df[col].dtype == 'object':
                    # 嘗試檢測日期列
                    try:
                        pd.to_datetime(df[col], errors='raise')
                        expected_types[col] = 'datetime'
                    except:
                        # 嘗試檢測數值列
                        try:
                            pd.to_numeric(df[col], errors='raise')
                            expected_types[col] = 'numeric'
                        except:
                            expected_types[col] = 'categorical'
                else:
                    expected_types[col] = str(df[col].dtype)
        
        for col, expected_type in expected_types.items():
            if col not in df.columns:
                validation_report['type_mismatches'].append({
                    'column': col,
                    'issue': '列不存在',
                    'suggestion': '檢查列名拼寫'
                })
                continue
            
            current_type = str(current_dtypes[col])
            validation_report['columns_checked'].append({
                'column': col,
                'current_type': current_type,
                'expected_type': expected_type
            })
            
            # 檢查類型是否匹配
            if expected_type == 'datetime':
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    validation_report['type_mismatches'].append({
                        'column': col,
                        'issue': f'當前類型: {current_type}, 預期類型: datetime',
                        'suggestion': '使用 pd.to_datetime() 轉換'
                    })
                    
            elif expected_type == 'numeric':
                if not pd.api.types.is_numeric_dtype(df[col]):
                    validation_report['type_mismatches'].append({
                        'column': col,
                        'issue': f'當前類型: {current_type}, 預期類型: numeric',
                        'suggestion': '使用 pd.to_numeric() 轉換'
                    })
                    
            elif expected_type == 'categorical':
                if not pd.api.types.is_categorical_dtype(df[col]) and not pd.api.types.is_object_dtype(df[col]):
                    validation_report['type_mismatches'].append({
                        'column': col,
                        'issue': f'當前類型: {current_type}, 預期類型: categorical',
                        'suggestion': '使用 astype("category") 轉換'
                    })
            
            elif expected_type not in ['datetime', 'numeric', 'categorical']:
                # 具體的 pandas 類型
                if current_type != expected_type:
                    validation_report['type_mismatches'].append({
                        'column': col,
                        'issue': f'當前類型: {current_type}, 預期類型: {expected_type}',
                        'suggestion': f'使用 astype({expected_type}) 轉換'
                    })
        
        # 生成摘要
        print(f"數據類型驗證完成:")
        print(f"  檢查了 {len(validation_report['columns_checked'])} 個列")
        print(f"  發現 {len(validation_report['type_mismatches'])} 個類型不匹配")
        
        if validation_report['type_mismatches']:
            print("  類型不匹配的列:")
            for mismatch in validation_report['type_mismatches'][:5]:  # 只顯示前5個
                print(f"    - {mismatch['column']}: {mismatch['issue']}")
        
        return validation_report
    
    def fix_data_types(self, df, validation_report):
        """
        修正數據類型
        
        參數:
        df: pandas DataFrame
        validation_report: validate_data_types 返回的報告
        
        返回:
        修正後的 DataFrame
        """
        df_fixed = df.copy()
        fixes_applied = 0
        
        for mismatch in validation_report['type_mismatches']:
            col = mismatch['column']
            suggestion = mismatch['suggestion']
            
            try:
                if 'pd.to_datetime()' in suggestion:
                    df_fixed[col] = pd.to_datetime(df_fixed[col], errors='coerce')
                    fixes_applied += 1
                    
                elif 'pd.to_numeric()' in suggestion:
                    df_fixed[col] = pd.to_numeric(df_fixed[col], errors='coerce')
                    fixes_applied += 1
                    
                elif 'astype("category")' in suggestion:
                    df_fixed[col] = df_fixed[col].astype('category')
                    fixes_applied += 1
                    
                elif 'astype(' in suggestion:
                    # 提取目標類型
                    start = suggestion.find('astype(') + 7
                    end = suggestion.find(')', start)
                    target_type = suggestion[start:end].strip("'\"")
                    
                    if target_type in ['int', 'float', 'str', 'bool']:
                        df_fixed[col] = df_fixed[col].astype(target_type)
                        fixes_applied += 1
                        
            except Exception as e:
                print(f"修正列 {col} 時出錯: {e}")
        
        print(f"應用了 {fixes_applied} 個數據類型修正")
        self.cleaning_report['type_fixes_applied'] = fixes_applied
        
        return df_fixed
    
    def fix_inconsistent_values(self, df, column_rules=None):
        """
        修正不一致的值
        
        參數:
        df: pandas DataFrame
        column_rules: 列規則字典 {列名: {'allowed_values': [], 'default': value}}
        
        返回:
        修正後的 DataFrame
        """
        if column_rules is None:
            column_rules = {}
        
        df_fixed = df.copy()
        fixes_applied = 0
        
        for col in df_fixed.columns:
            if col in column_rules:
                rules = column_rules[col]
                
                if 'allowed_values' in rules:
                    allowed_values = rules['allowed_values']
                    default_value = rules.get('default', None)
                    
                    # 找出不在允許值範圍內的值
                    mask = ~df_fixed[col].isin(allowed_values)
                    invalid_count = mask.sum()
                    
                    if invalid_count > 0:
                        if default_value is not None:
                            df_fixed.loc[mask, col] = default_value
                            print(f"列 {col}: 將 {invalid_count} 個無效值替換為 {default_value}")
                            fixes_applied += invalid_count
                        else:
                            # 設置為 NaN
                            df_fixed.loc[mask, col] = np.nan
                            print(f"列 {col}: 將 {invalid_count} 個無效值設置為 NaN")
                            fixes_applied += invalid_count
            
            # 自動檢測和修正常見問題
            if pd.api.types.is_string_dtype(df_fixed[col]):
                # 去除字符串兩端的空格
                original_values = df_fixed[col].astype(str)
                trimmed_values = original_values.str.strip()
                
                if not original_values.equals(trimmed_values):
                    changes = (original_values != trimmed_values).sum()
                    if changes > 0:
                        df_fixed[col] = trimmed_values
                        print(f"列 {col}: 去除了 {changes} 個值的首尾空格")
                        fixes_applied += changes
                
                # 統一大小寫（對於分類變量）
                unique_values = df_fixed[col].dropna().unique()
                if len(unique_values) < 20:  # 可能是分類變量
                    lower_values = df_fixed[col].astype(str).str.lower()
                    if not df_fixed[col].astype(str).equals(lower_values):
                        changes = (df_fixed[col].astype(str) != lower_values).sum()
                        if changes > 0:
                            df_fixed[col] = lower_values
                            print(f"列 {col}: 統一了 {changes} 個值的大小寫")
                            fixes_applied += changes
        
        self.cleaning_report['value_fixes_applied'] = fixes_applied
        print(f"總共應用了 {fixes_applied} 個值修正")
        
        return df_fixed
    
    def detect_anomalies(self, df, numeric_threshold=5):
        """
        檢測數據異常
        
        參數:
        df: pandas DataFrame
        numeric_threshold: 數值異常的 Z-score 閾值
        
        返回:
        異常檢測報告
        """
        anomaly_report = {
            'numeric_anomalies': {},
            'categorical_anomalies': {},
            'date_anomalies': {}
        }
        
        for col in df.columns:
            # 數值列異常檢測
            if pd.api.types.is_numeric_dtype(df[col]):
                # 檢查極端值
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                extreme_low = (df[col] < lower_bound).sum()
                extreme_high = (df[col] > upper_bound).sum()
                
                if extreme_low > 0 or extreme_high > 0:
                    anomaly_report['numeric_anomalies'][col] = {
                        'extreme_low': int(extreme_low),
                        'extreme_high': int(extreme_high),
                        'lower_bound': float(lower_bound),
                        'upper_bound': float(upper_bound)
                    }
            
            # 分類列異常檢測
            elif pd.api.types.is_categorical_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
                value_counts = df[col].value_counts()
                total_count = len(df[col].dropna())
                
                # 檢查稀有類別（出現次數少於總數的1%）
                rare_categories = value_counts[value_counts < total_count * 0.01]
                
                if len(rare_categories) > 0:
                    anomaly_report['categorical_anomalies'][col] = {
                        'rare_categories': rare_categories.index.tolist(),
                        'rare_counts': rare_categories.values.tolist(),
                        'total_categories': len(value_counts)
                    }
            
            # 日期列異常檢測
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                # 檢查未來日期
                if df[col].max() > pd.Timestamp.now():
                    future_dates = (df[col] > pd.Timestamp.now()).sum()
                    anomaly_report['date_anomalies'][col] = {
                        'future_dates': int(future_dates),
                        'max_date': str(df[col].max())
                    }
        
        # 生成摘要
        print(f"異常檢測完成:")
        print(f"  數值異常: {len(anomaly_report['numeric_anomalies'])} 個列")
        print(f"  分類異常: {len(anomaly_report['categorical_anomalies'])} 個列")
        print(f"  日期異常: {len(anomaly_report['date_anomalies'])} 個列")
        
        return anomaly_report
    
    def get_cleaning_summary(self):
        """
        獲取清洗摘要
        
        返回:
        清洗摘要字典
        """
        return self.cleaning_report.copy()


def main():
    """主函數 - 用於測試"""
    print("數據清洗模塊測試")
    print("=" * 50)
    
    # 創建示例數據
    data = {
        'id': [1, 2, 3, 4, 5, 5, 6, 7],
        'name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve', 'eve', 'Frank', 'Grace'],
        'age': ['25', '30', '35', '40', '45', '45', 'fifty', '55'],
        'score': [85.5, 92.0, 78.5, 95.0, 88.5, 88.5, 1000.0, 91.0],  # 1000.0 是異常值
        'category': ['A', 'B', 'C', 'A', 'B', 'B', 'Z', 'A'],  # 'Z' 是稀有類別
        'date': ['2023-01-01', '2023-01-02', '2023-01-03', '2023-01-04', 
                '2023-01-05', '2023-01-05', '2025-01-01', '2023-01-06']  # 未來日期
    }
    
    df = pd.DataFrame(data)
    
    # 初始化清洗器
    cleaner = DataCleaner()
    
    # 移除重複值
    df_clean = cleaner.remove_duplicates(df, subset=['id'], keep='first')
    
    # 驗證數據類型
    expected_types = {
        'id': 'int',
        'name': 'categorical',
        'age': 'numeric',
        'score': 'float',
        'category': 'categorical',
        'date': 'datetime'
    }
    
    validation_report = cleaner.validate_data_types(df_clean, expected_types)
    
    # 修正數據類型
    df_fixed = cleaner.fix_data_types(df_clean, validation_report)
    
    # 修正不一致的值
    column_rules = {
        'category': {
            'allowed_values': ['A', 'B', 'C'],
            'default': 'Other'
        }
    }
    
    df_final = cleaner.fix_inconsistent_values(df_fixed, column_rules)
    
    # 檢測異常
    anomaly_report = cleaner.detect_anomalies(df_final)
    
    # 顯示清洗摘要
    cleaning_summary = cleaner.get_cleaning_summary()
    print(f"\n清洗摘要:")
    for key, value in cleaning_summary.items():
        print(f"  {key}: {value}")
    
    print(f"\n原始數據形狀: {df.shape}")
    print(f"清洗後數據形狀: {df_final.shape}")


if __name__ == "__main__":
    main()