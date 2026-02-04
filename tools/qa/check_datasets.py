#!/usr/bin/env python3
"""
檢查 Phase 2 生成的數據集

此腳本檢查 Phase 2 的 5 個正式輸出文件，使用 chunksize 讀取避免爆內存。
"""

import os
import pandas as pd
import numpy as np

def check_dataset_chunks(filepath, description, max_rows=10000):
    """檢查數據集並顯示基本信息，使用真 chunksize 避免爆內存
    
    嚴格遵循 Phase 2 工程收斂要求：
    1. 列數用 pd.read_csv(path, nrows=0).columns
    2. 行數用 chunk 累加
    3. 欺詐比例只讀 usecols=['Class']
    
    Args:
        filepath: 文件路徑
        description: 描述
        max_rows: 最大讀取行數（用於大文件）
    
    Returns:
        dict: 包含檢查結果的字典
    """
    result = {
        'filepath': filepath,
        'description': description,
        'exists': False,
        'shape': None,
        'has_class': False,
        'class_ratio': None,
        'columns': [],
        'error': None
    }
    
    try:
        print(f"\n檢查: {description}")
        print(f"文件: {filepath}")
        
        if not os.path.exists(filepath):
            print("  ❌ 文件不存在")
            result['error'] = '文件不存在'
            return result
        
        result['exists'] = True
        file_size = os.path.getsize(filepath)
        print(f"  文件大小: {file_size:,} 字節")
        
        # 無論文件大小，一律使用 chunksize 讀取（工程收斂要求）
        print("  使用真 chunksize 讀取...")
        
        try:
            # 1. 獲取列數和列名（使用 nrows=0）
            try:
                df_cols = pd.read_csv(filepath, nrows=0).columns
                result['columns'] = list(df_cols)
                col_count = len(df_cols)
                print(f"  列數: {col_count} (使用 nrows=0)")
                print(f"  列名 (前10個): {list(df_cols[:10])}")
                if col_count > 10:
                    print(f"  總列數: {col_count}")
            except Exception as e:
                print(f"  ⚠️ 讀取列名時出錯: {str(e)}")
                result['error'] = f"讀取列名時出錯: {str(e)}"
                return result
            
            # 2. 使用 chunksize 累加行數
            total_rows = 0
            row_chunks = []
            
            for chunk in pd.read_csv(filepath, chunksize=10000):
                chunk_rows = len(chunk)
                total_rows += chunk_rows
                row_chunks.append(chunk_rows)
                
                if total_rows >= max_rows:
                    print(f"  已讀取 {total_rows:,} 行 (達到 max_rows 限制)")
                    break
            
            result['shape'] = (total_rows, col_count)
            print(f"  行數: {total_rows:,} (使用 chunksize 累加)")
            
            # 3. 檢查是否有 Class 列並計算欺詐比例
            if 'Class' in df_cols:
                result['has_class'] = True
                
                # 重新讀取文件，只讀取 Class 列以節省內存
                fraud_sum = 0
                fraud_rows = 0
                
                for chunk in pd.read_csv(filepath, usecols=['Class'], chunksize=10000):
                    chunk_rows = len(chunk)
                    fraud_rows += chunk_rows
                    fraud_sum += chunk['Class'].sum()
                    
                    if fraud_rows >= max_rows:
                        break
                
                if fraud_rows > 0:
                    result['class_ratio'] = fraud_sum / fraud_rows
                    print(f"  欺詐交易數: {int(fraud_sum)}")
                    print(f"  欺詐比例: {100 * result['class_ratio']:.4f}% (使用 usecols=['Class'])")
                else:
                    print(f"  ⚠️ 無法計算欺詐比例: 沒有讀取到數據")
                    result['class_ratio'] = None
            else:
                print(f"  ⚠️ 沒有找到 'Class' 列")
                result['has_class'] = False
            
            # 4. 檢查缺失值（使用 chunksize）
            print("  檢查缺失值...")
            missing_total = 0
            checked_rows = 0
            
            for chunk in pd.read_csv(filepath, chunksize=5000):
                missing_total += chunk.isnull().sum().sum()
                checked_rows += len(chunk)
                
                if checked_rows >= 20000:  # 只檢查前20000行
                    break
            
            if missing_total > 0:
                print(f"  ⚠️ 有 {missing_total} 個缺失值 (取樣檢查)")
            else:
                print("  ✓ 沒有缺失值 (取樣檢查)")
            
            return result
            
        except Exception as e:
            print(f"  ❌ 讀取文件時出錯: {str(e)}")
            result['error'] = f"讀取文件時出錯: {str(e)}"
            return result
        
    except Exception as e:
        error_msg = f"檢查過程中發生錯誤: {str(e)}"
        print(f"  ❌ {error_msg}")
        result['error'] = error_msg
        return result

def main():
    """主函數 - 檢查 Phase 2 的 5 個正式輸出文件"""
    print("=" * 60)
    print("Phase 2 正式輸出文件檢查")
    print("=" * 60)
    print("檢查 data/processed/ 目錄中的 5 個官方輸出文件")
    print("使用 chunksize 讀取避免爆內存")
    print("=" * 60)
    
    # Phase 2 官方輸出文件
    official_files = [
        ('data/processed/cleaned.csv', '清洗後數據'),
        ('data/processed/selected.csv', '選擇特徵'),
        ('data/processed/features.csv', '提取特徵'),
        ('data/processed/train_smote.csv', 'SMOTE平衡數據'),
        ('data/processed/train_adasyn.csv', 'ADASYN平衡數據'),
    ]
    
    results = {}
    missing_files = []
    error_files = []
    
    for filepath, description in official_files:
        result = check_dataset_chunks(filepath, description, max_rows=10000)
        results[description] = result
        
        if not result['exists']:
            missing_files.append(description)
        elif result['error']:
            error_files.append(f"{description}: {result['error']}")
    
    print("\n" + "=" * 60)
    print("總結")
    print("=" * 60)
    
    print(f"\n檢查完成: {len(official_files)} 個文件")
    
    # 顯示檢查結果
    print(f"\n文件狀態:")
    for desc, result in results.items():
        if not result['exists']:
            status = "❌ 不存在"
        elif result['error']:
            status = f"⚠️ 錯誤: {result['error'][:50]}..."
        elif result['shape']:
            rows, cols = result['shape']
            status = f"✓ {rows:,}×{cols}"
        else:
            status = "⚠️ 未知狀態"
        
        print(f"  {status} - {desc}")
    
    # 顯示詳細統計
    print(f"\n詳細統計:")
    for desc, result in results.items():
        if result['exists'] and not result['error'] and result['shape']:
            rows, cols = result['shape']
            if result['has_class'] and result['class_ratio'] is not None:
                class_info = f", 欺詐比例: {100 * result['class_ratio']:.4f}%"
            else:
                class_info = ", 無 Class 列"
            
            print(f"  {desc}: {rows:,} 行 × {cols} 列{class_info}")
    
    # 檢查缺失文件
    if missing_files:
        print(f"\n⚠️ 缺失的文件 ({len(missing_files)} 個):")
        for desc in missing_files:
            print(f"  - {desc}")
        print(f"\n提示: 運行 'python run_phase2.py' 來生成這些文件")
    
    # 檢查錯誤文件
    if error_files:
        print(f"\n❌ 讀取錯誤的文件 ({len(error_files)} 個):")
        for error in error_files:
            print(f"  - {error}")
    
    print("\n" + "=" * 60)
    print("Phase 2 數據集檢查完成")
    print("=" * 60)
    
    # 返回退出碼
    if missing_files or error_files:
        return 1
    else:
        return 0

if __name__ == '__main__':
    exit_code = main()
    exit(exit_code)