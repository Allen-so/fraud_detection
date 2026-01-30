#!/usr/bin/env python3
"""
信用卡欺詐檢測數據生成腳本
生成合成數據集用於模型開發
"""

import numpy as np
import pandas as pd
import os
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def generate_fraud_data(n_samples=10000, fraud_ratio=0.01):
    """
    生成信用卡欺詐檢測合成數據
    
    參數:
    n_samples: 總樣本數
    fraud_ratio: 欺詐交易比例
    
    返回:
    pandas DataFrame 包含合成數據
    """
    
    # 計算欺詐和非欺詐樣本數量
    n_fraud = int(n_samples * fraud_ratio)
    n_normal = n_samples - n_fraud
    
    print("生成數據配置:")
    print(f"- 總樣本數: {n_samples}")
    print(f"- 正常交易: {n_normal} ({100*(1-fraud_ratio):.1f}%)")
    print(f"- 欺詐交易: {n_fraud} ({100*fraud_ratio:.1f}%)")
    
    # 生成特徵 (28個PCA特徵 + Time + Amount)
    n_features = 30  # V1-V28 (28個) + Time + Amount
    
    # 使用 make_classification 生成基礎數據
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=10,
        n_redundant=8,
        n_repeated=2,
        n_clusters_per_class=2,
        weights=[1-fraud_ratio],
        flip_y=0.01,
        class_sep=1.5,
        random_state=42
    )
    
    # 創建 DataFrame
    columns = [f'V{i}' for i in range(1, 29)] + ['Time', 'Amount']
    df = pd.DataFrame(X, columns=columns)
    
    # 調整特徵以模擬真實信用卡數據
    # 1. Time 特徵: 模擬交易時間戳 (秒)
    df['Time'] = np.cumsum(np.random.exponential(300, n_samples))  # 平均每5分鐘一筆交易
    
    # 2. Amount 特徵: 模擬交易金額 (對數正態分佈)
    # 正常交易金額較小，欺詐交易金額較大
    
    # 根據實際的y值計算類別數量
    actual_n_normal = np.sum(y == 0)
    actual_n_fraud = np.sum(y == 1)
    
    normal_amounts = np.random.lognormal(mean=3.0, sigma=1.2, size=actual_n_normal)
    fraud_amounts = np.random.lognormal(mean=4.5, sigma=1.5, size=actual_n_fraud)
    
    # 將金額分配給對應的類別
    # 首先創建一個全零的Amount數組
    df['Amount'] = 0.0
    
    # 然後根據y的值分配金額
    normal_indices = np.where(y == 0)[0]
    fraud_indices = np.where(y == 1)[0]
    
    df.loc[normal_indices, 'Amount'] = normal_amounts
    df.loc[fraud_indices, 'Amount'] = fraud_amounts
    
    # 3. 對 V1-V28 進行標準化 (模擬PCA處理後的特徵)
    for i in range(1, 29):
        col = f'V{i}'
        df[col] = StandardScaler().fit_transform(df[[col]])
    
    # 4. 添加 Class 列 (0=正常, 1=欺詐)
    df['Class'] = y
    
    # 5. 添加一些額外的模式
    # 欺詐交易更可能發生在夜間
    fraud_indices = df[df['Class'] == 1].index
    time_of_day = df.loc[fraud_indices, 'Time'] % (24 * 3600)
    night_mask = (time_of_day > 22*3600) | (time_of_day < 6*3600)
    
    # 增加夜間欺詐交易的特徵值
    for i in [1, 3, 5, 7, 9]:  # 選擇幾個特徵進行調整
        col = f'V{i}'
        df.loc[fraud_indices[night_mask], col] *= 1.5
    
    # 6. 打亂數據順序
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

def main():
    """主函數：生成並保存數據"""
    print("=" * 60)
    print("信用卡欺詐檢測數據生成器")
    print("=" * 60)
    
    # 設置隨機種子以確保可重現性
    np.random.seed(42)
    
    # 生成數據
    print("\n正在生成數據...")
    fraud_data = generate_fraud_data(n_samples=10000, fraud_ratio=0.01)
    
    # 創建數據目錄
    data_dir = "data"
    raw_dir = os.path.join(data_dir, "raw")
    
    os.makedirs(raw_dir, exist_ok=True)
    
    # 保存數據
    output_path = os.path.join(raw_dir, "fraud_data.csv")
    fraud_data.to_csv(output_path, index=False)
    
    # 顯示統計信息
    print("\n數據統計信息:")
    print(f"數據形狀: {fraud_data.shape}")
    print(f"特徵數量: {fraud_data.shape[1] - 1} (不包括目標變量)")
    
    class_distribution = fraud_data['Class'].value_counts()
    class_percentage = fraud_data['Class'].value_counts(normalize=True) * 100
    
    print("\n類別分佈:")
    for class_val, count in class_distribution.items():
        percentage = class_percentage[class_val]
        label = "正常交易" if class_val == 0 else "欺詐交易"
        print(f"  {label} (Class={class_val}): {count} 筆 ({percentage:.2f}%)")
    
    print(f"\n數據已保存到: {output_path}")
    print(f"文件大小: {os.path.getsize(output_path) / 1024:.2f} KB")
    
    # 顯示前幾行數據
    print("\n前5行數據預覽:")
    print(fraud_data.head())
    
    print("\n生成完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()