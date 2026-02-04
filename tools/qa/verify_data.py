#!/usr/bin/env python3
"""
數據驗證腳本
驗證生成的信用卡欺詐數據質量
"""

import pandas as pd
import numpy as np
import os

def verify_data(file_path):
    """驗證數據質量"""
    print("=" * 60)
    print("信用卡欺詐數據驗證")
    print("=" * 60)
    
    # 檢查文件是否存在
    if not os.path.exists(file_path):
        print(f"錯誤: 文件不存在: {file_path}")
        return False
    
    print(f"驗證文件: {file_path}")
    print(f"文件大小: {os.path.getsize(file_path) / 1024:.2f} KB")
    
    # 讀取數據
    try:
        df = pd.read_csv(file_path)
        print(f"成功讀取數據，形狀: {df.shape}")
    except Exception as e:
        print(f"讀取文件時出錯: {e}")
        return False
    
    # 基本檢查
    print("\n1. 基本數據檢查:")
    print(f"   - 行數: {len(df)}")
    print(f"   - 列數: {len(df.columns)}")
    print(f"   - 列名: {list(df.columns)}")
    
    # 檢查缺失值
    missing_values = df.isnull().sum().sum()
    print(f"\n2. 缺失值檢查:")
    print(f"   - 總缺失值數量: {missing_values}")
    if missing_values > 0:
        print("   - 警告: 數據中存在缺失值")
        missing_by_col = df.isnull().sum()
        missing_cols = missing_by_col[missing_by_col > 0]
        for col, count in missing_cols.items():
            print(f"     * {col}: {count} 個缺失值")
    else:
        print("   - 通過: 無缺失值")
    
    # 檢查類別分佈
    print(f"\n3. 類別分佈檢查:")
    if 'Class' in df.columns:
        class_dist = df['Class'].value_counts()
        class_perc = df['Class'].value_counts(normalize=True) * 100
        
        for class_val, count in class_dist.items():
            percentage = class_perc[class_val]
            label = "正常交易" if class_val == 0 else "欺詐交易"
            print(f"   - {label} (Class={class_val}): {count} 筆 ({percentage:.2f}%)")
        
        # 檢查不平衡比例
        fraud_ratio = class_perc[1] if 1 in class_perc else 0
        print(f"   - 欺詐交易比例: {fraud_ratio:.2f}%")
        
        if fraud_ratio < 0.5 or fraud_ratio > 2.0:
            print(f"   - 警告: 欺詐交易比例異常 ({fraud_ratio:.2f}%)")
        else:
            print(f"   - 通過: 不平衡比例在合理範圍內")
    else:
        print("   - 錯誤: 未找到 Class 列")
    
    # 檢查數值範圍
    print(f"\n4. 數值特徵檢查:")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    # 檢查 Amount 列
    if 'Amount' in df.columns:
        amount_stats = df['Amount'].describe()
        print(f"   - Amount 統計:")
        print(f"     * 最小值: {amount_stats['min']:.2f}")
        print(f"     * 最大值: {amount_stats['max']:.2f}")
        print(f"     * 平均值: {amount_stats['mean']:.2f}")
        print(f"     * 中位數: {amount_stats['50%']:.2f}")
        
        # 檢查負值
        negative_amounts = (df['Amount'] < 0).sum()
        if negative_amounts > 0:
            print(f"     * 警告: 發現 {negative_amounts} 筆負金額交易")
        else:
            print(f"     * 通過: 無負金額交易")
    
    # 檢查 Time 列
    if 'Time' in df.columns:
        time_stats = df['Time'].describe()
        print(f"   - Time 統計:")
        print(f"     * 最小值: {time_stats['min']:.2f}")
        print(f"     * 最大值: {time_stats['max']:.2f}")
        print(f"     * 時間跨度: {(time_stats['max'] - time_stats['min']) / 3600:.1f} 小時")
    
    # 檢查 V1-V28 特徵
    v_columns = [col for col in df.columns if col.startswith('V')]
    if v_columns:
        print(f"   - V1-V28 特徵檢查:")
        print(f"     * 找到 {len(v_columns)} 個 V 特徵")
        
        # 檢查標準化
        for v_col in v_columns[:3]:  # 只檢查前3個
            col_mean = df[v_col].mean()
            col_std = df[v_col].std()
            print(f"     * {v_col}: 均值={col_mean:.4f}, 標準差={col_std:.4f}")
    
    # 數據質量總結
    print(f"\n5. 數據質量總結:")
    
    issues = []
    
    if missing_values > 0:
        issues.append(f"存在 {missing_values} 個缺失值")
    
    if 'Class' not in df.columns:
        issues.append("缺少 Class 列")
    
    if 'Amount' not in df.columns:
        issues.append("缺少 Amount 列")
    
    if 'Time' not in df.columns:
        issues.append("缺少 Time 列")
    
    if len(v_columns) < 28:
        issues.append(f"V 特徵不足 (只有 {len(v_columns)} 個)")
    
    if issues:
        print(f"   - 發現問題:")
        for issue in issues:
            print(f"     * {issue}")
        print(f"   - 狀態: 需要修復")
        return False
    else:
        print(f"   - 所有檢查通過")
        print(f"   - 狀態: 數據質量良好")
        return True

def main():
    """主函數"""
    data_file = "data/raw/fraud_data.csv"
    
    print("開始數據驗證...")
    success = verify_data(data_file)
    
    print("\n" + "=" * 60)
    if success:
        print("✅ 數據驗證成功！數據質量良好，可用於模型訓練。")
    else:
        print("⚠️  數據驗證發現問題，請檢查並修復。")
    print("=" * 60)
    
    # 顯示數據樣本
    if success:
        print("\n數據樣本 (前3行):")
        df = pd.read_csv(data_file)
        print(df.head(3))
        
        print("\n數據統計摘要:")
        print(df.describe())

if __name__ == "__main__":
    main()