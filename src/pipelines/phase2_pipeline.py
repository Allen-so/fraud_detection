#!/usr/bin/env python3
"""
Phase 2 特徵工程核心 pipeline 模塊

此模塊提供可複用的 Phase 2 pipeline 函數，支持正式模式和 smoke 測試模式。
"""

import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

# 導入自定義模塊
from src.data.preprocessing import DataPreprocessor
from src.features.selection import FeatureSelector
from src.features.extraction import FeatureExtractor
from src.data.imbalance import ImbalanceHandler


def run_phase2(raw_path='data/raw/fraud_data.csv', 
               output_dir='data/processed',
               smoke=False,
               seed=42,
               sample_size=2000,
               max_synthetic_samples=1000):
    """
    執行 Phase 2 特徵工程 pipeline
    
    參數:
    ----------
    raw_path : str
        原始數據文件路徑
    output_dir : str
        輸出目錄路徑
    smoke : bool
        是否為 smoke 測試模式（True: 使用小樣本，優化性能）
    seed : int
        隨機種子
    sample_size : int
        smoke 模式下的樣本大小（僅當 smoke=True 時有效）
    max_synthetic_samples : int
        smoke 模式下最大合成樣本數（僅當 smoke=True 時有效）
    
    返回:
    ----------
    dict
        包含處理結果的字典：
        - 'success': 是否成功
        - 'output_files': 生成的輸出文件路徑字典
        - 'shapes': 各階段數據形狀
        - 'class_ratios': 各階段欺詐比例
        - 'summary': 處理摘要
    """
    
    # 設置隨機種子
    np.random.seed(seed)
    
    # 確保輸出目錄存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化結果字典
    result = {
        'success': False,
        'output_files': {},
        'shapes': {},
        'class_ratios': {},
        'summary': {},
        'smoke_mode': smoke
    }
    
    try:
        print("=" * 60)
        print(f"Phase 2 特徵工程流程{' (Smoke 測試模式)' if smoke else ''}")
        print("=" * 60)
        
        # 1. 加載數據
        print("\n1. 加載數據...")
        df = pd.read_csv(raw_path)
        
        # smoke 模式：抽樣小數據集
        if smoke and len(df) > sample_size:
            print(f"   Smoke 模式：抽樣前 {sample_size} 行數據")
            df = df.head(sample_size).copy()
        
        print(f"   數據形狀: {df.shape}")
        print(f"   特徵數量: {df.shape[1] - 1}")
        print(f"   目標變量 Class 的分佈: {df['Class'].value_counts().to_dict()}")
        print(f"   欺詐比例: {100 * df['Class'].mean():.4f}%")
        
        result['shapes']['raw'] = df.shape
        result['class_ratios']['raw'] = df['Class'].mean()
        
        # 2. 數據預處理與清洗
        print("\n2. 數據預處理與清洗...")
        preprocessor = DataPreprocessor(random_state=seed)
        
        # 處理缺失值
        df_clean = preprocessor.handle_missing_values(df)
        
        # 檢測異常值
        outliers = preprocessor.detect_outliers(df_clean)
        print(f"   檢測到 {len(outliers)} 個異常值")
        
        # 標準化特徵 (排除目標變量 Class)
        df_scaled = preprocessor.scale_features(df_clean, exclude_cols=['Class'])
        print(f"   已標準化 {df_scaled.shape[1] - 1} 個特徵 (排除 Class)")
        
        # 分割數據（smoke 模式使用較小的測試集比例）
        test_size = 0.1 if smoke else 0.2
        X_train, X_test, y_train, y_test = preprocessor.split_data(
            df_scaled, target_col='Class', test_size=test_size
        )
        print(f"   數據分割完成:")
        print(f"     訓練集: {X_train.shape[0]} 筆樣本, {X_train.shape[1]} 個特徵")
        print(f"     測試集: {X_test.shape[0]} 筆樣本, {X_test.shape[1]} 個特徵")
        
        # 保存清洗後的數據
        cleaned_path = os.path.join(output_dir, 'cleaned.csv')
        df_scaled.to_csv(cleaned_path, index=False)
        print(f"   清洗後的數據已保存至: {cleaned_path}")
        
        result['output_files']['cleaned'] = cleaned_path
        result['shapes']['cleaned'] = df_scaled.shape
        result['class_ratios']['cleaned'] = df_scaled['Class'].mean()
        
        # 3. 特徵選擇
        print("\n3. 特徵選擇...")
        selector = FeatureSelector()
        
        # 相關性分析
        correlation_scores = selector.correlation_analysis(df_scaled, target_col='Class')
        print(f"   相關性分析完成")
        print(f"     最相關特徵 (前5):")
        for i, (feat, score) in enumerate(correlation_scores.head(5).items()):
            print(f"       {i+1}. {feat}: {score:.4f}")
        
        # 選擇最重要的特徵（smoke 模式選擇較少特徵）
        n_features = 10 if smoke else 20
        selected_features = selector.select_top_features(df_scaled, target_col='Class', n_features=n_features)
        print(f"   選擇了 {len(selected_features)} 個最重要的特徵")
        
        # 保存選擇後的特徵
        selected_df = df_scaled[selected_features + ['Class']]
        selected_path = os.path.join(output_dir, 'selected.csv')
        selected_df.to_csv(selected_path, index=False)
        print(f"   選擇後的特徵數據已保存至: {selected_path}")
        
        result['output_files']['selected'] = selected_path
        result['shapes']['selected'] = selected_df.shape
        result['class_ratios']['selected'] = selected_df['Class'].mean()
        result['summary']['selected_features'] = selected_features
        
        # 4. 特徵提取
        print("\n4. 特徵提取...")
        extractor = FeatureExtractor()
        
        # 從時間創建特徵
        df_with_time_features = extractor.create_time_features(selected_df)
        
        # 創建金額相關特徵
        df_with_amount_features = extractor.create_amount_features(df_with_time_features)
        
        # 創建交互特徵
        df_with_interaction = extractor.create_interaction_features(df_with_amount_features)
        
        # smoke 模式：跳過多項式特徵或降低 degree
        if smoke:
            print("   Smoke 模式：跳過多項式特徵以優化性能")
            df_final = df_with_interaction
        else:
            # 創建多項式特徵
            df_final = extractor.create_polynomial_features(df_with_interaction, degree=2)
        
        print(f"   特徵提取結果:")
        print(f"     原始特徵數量: {selected_df.shape[1] - 1}")
        print(f"     提取後特徵數量: {df_final.shape[1] - 1}")
        print(f"     新增特徵數量: {df_final.shape[1] - selected_df.shape[1]}")
        
        # 保存提取後的特徵
        extracted_path = os.path.join(output_dir, 'features.csv')
        df_final.to_csv(extracted_path, index=False)
        print(f"   提取後的特徵數據已保存至: {extracted_path}")
        
        result['output_files']['features'] = extracted_path
        result['shapes']['features'] = df_final.shape
        result['class_ratios']['features'] = df_final['Class'].mean()
        
        # 5. 不平衡數據處理
        print("\n5. 不平衡數據處理...")
        imbalance_handler = ImbalanceHandler(random_state=seed)
        
        # 準備數據
        X = df_final.drop('Class', axis=1)
        y = df_final['Class']
        
        print(f"   原始數據:")
        print(f"     形狀: {X.shape}, {y.shape}")
        print(f"     欺詐比例: {100 * y.mean():.4f}%")
        
        # smoke 模式：跳過不平衡處理或限制樣本數
        if smoke:
            print("   Smoke 模式：跳過 SMOTE/ADASYN 平衡處理")
            # 只保存原始不平衡數據
            smote_path = os.path.join(output_dir, 'train_smote.csv')
            adasyn_path = os.path.join(output_dir, 'train_adasyn.csv')
            
            # 創建空的平衡數據文件（僅包含標頭）
            pd.DataFrame(columns=X.columns.tolist() + ['Class']).to_csv(smote_path, index=False)
            pd.DataFrame(columns=X.columns.tolist() + ['Class']).to_csv(adasyn_path, index=False)
            
            result['output_files']['smote'] = smote_path
            result['output_files']['adasyn'] = adasyn_path
            result['shapes']['smote'] = (0, X.shape[1] + 1)
            result['shapes']['adasyn'] = (0, X.shape[1] + 1)
            result['class_ratios']['smote'] = 0.0
            result['class_ratios']['adasyn'] = 0.0
            result['summary']['smote_skipped'] = True
            result['summary']['adasyn_skipped'] = True
            
        else:
            # 應用 SMOTE
            X_smote, y_smote = imbalance_handler.apply_smote(X, y)
            print(f"   SMOTE 處理結果:")
            print(f"     形狀: {X_smote.shape}, {y_smote.shape}")
            print(f"     欺詐比例: {100 * y_smote.mean():.4f}%")
            
            # 應用 ADASYN
            X_adasyn, y_adasyn = imbalance_handler.apply_adasyn(X, y)
            print(f"   ADASYN 處理結果:")
            print(f"     形狀: {X_adasyn.shape}, {y_adasyn.shape}")
            print(f"     欺詐比例: {100 * y_adasyn.mean():.4f}%")
            
            # 保存平衡後的數據
            smote_df = pd.DataFrame(X_smote, columns=X.columns)
            smote_df['Class'] = y_smote
            smote_path = os.path.join(output_dir, 'train_smote.csv')
            smote_df.to_csv(smote_path, index=False)
            
            adasyn_df = pd.DataFrame(X_adasyn, columns=X.columns)
            adasyn_df['Class'] = y_adasyn
            adasyn_path = os.path.join(output_dir, 'train_adasyn.csv')
            adasyn_df.to_csv(adasyn_path, index=False)
            
            print(f"   平衡後的數據已保存:")
            print(f"     - SMOTE: {smote_path}")
            print(f"     - ADASYN: {adasyn_path}")
            
            result['output_files']['smote'] = smote_path
            result['output_files']['adasyn'] = adasyn_path
            result['shapes']['smote'] = smote_df.shape
            result['shapes']['adasyn'] = adasyn_df.shape
            result['class_ratios']['smote'] = y_smote.mean()
            result['class_ratios']['adasyn'] = y_adasyn.mean()
        
        # 6. 結果總結
        print("\n" + "=" * 60)
        print(f"Phase 2 特徵工程{' (Smoke 測試) ' if smoke else ' '}完成總結")
        print("=" * 60)
        
        print(f"\n生成的文件:")
        for file_type, file_path in result['output_files'].items():
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path)
                print(f"  - {file_type}: {file_path} ({file_size:,} 字節)")
        
        print(f"\n數據統計:")
        print(f"  - 原始特徵數量: {df.shape[1] - 1}")
        print(f"  - 選擇後特徵數量: {len(selected_features)}")
        print(f"  - 提取後特徵數量: {df_final.shape[1] - 1}")
        
        if not smoke:
            print(f"\n不平衡處理:")
            print(f"  - 原始欺詐比例: {100 * result['class_ratios']['features']:.4f}%")
            print(f"  - SMOTE後欺詐比例: {100 * result['class_ratios']['smote']:.4f}%")
            print(f"  - ADASYN後欺詐比例: {100 * result['class_ratios']['adasyn']:.4f}%")
        
        print("\n" + "=" * 60)
        print(f"✅ Phase 2 特徵工程{' (Smoke 測試) ' if smoke else ' '}已完成！")
        print("=" * 60)
        
        result['success'] = True
        result['summary']['total_stages'] = 5
        result['summary']['smoke_optimizations'] = smoke
        
        return result
        
    except Exception as e:
        print(f"\n❌ Phase 2 執行時發生錯誤: {str(e)}")
        import traceback
        traceback.print_exc()
        
        result['error'] = str(e)
        result['traceback'] = traceback.format_exc()
        return result


def validate_phase2_output(result, check_files=True, min_rows=10):
    """
    驗證 Phase 2 輸出結果
    
    參數:
    ----------
    result : dict
        run_phase2() 返回的結果字典
    check_files : bool
        是否檢查文件存在性
    min_rows : int
        最小行數要求（smoke 模式可能較少）
    
    返回:
    ----------
    dict
        驗證結果字典
    """
    validation = {
        'passed': False,
        'checks': {},
        'issues': []
    }
    
    try:
        # 檢查基本結果結構
        if not isinstance(result, dict):
            validation['issues'].append("結果不是字典類型")
            return validation
        
        if not result.get('success', False):
            validation['issues'].append("Phase 2 執行未成功")
            return validation
        
        # 檢查輸出文件
        if check_files:
            required_files = ['cleaned', 'selected', 'features', 'smote', 'adasyn']
            
            for file_key in required_files:
                file_path = result['output_files'].get(file_key)
                
                if not file_path:
                    validation['issues'].append(f"缺少 {file_key} 文件路徑")
                    continue
                
                if not os.path.exists(file_path):
                    validation['issues'].append(f"文件不存在: {file_path}")
                    continue
                
                # 檢查文件大小（smote/adasyn 在 smoke 模式可能為空）
                file_size = os.path.getsize(file_path)
                
                if file_key in ['smote', 'adasyn'] and result.get('smoke_mode', False):
                    # smoke 模式下允許空文件
                    if file_size == 0:
                        validation['checks'][f'{file_key}_exists'] = True
                        validation['checks'][f'{file_key}_size_ok'] = True
                    else:
                        # 如果有內容，檢查是否可讀
                        try:
                            df = pd.read_csv(file_path)
                            validation['checks'][f'{file_key}_readable'] = True
                        except:
                            validation['issues'].append(f"文件無法讀取: {file_path}")
                else:
                    # 正常模式檢查文件內容
                    if file_size > 0:
                        try:
                            df = pd.read_csv(file_path)
                            row_count = len(df)
                            
                            validation['checks'][f'{file_key}_exists'] = True
                            validation['checks'][f'{file_key}_readable'] = True
                            validation['checks'][f'{file_key}_has_rows'] = row_count >= min_rows
                            
                            if row_count < min_rows:
                                validation['issues'].append(f"文件行數不足 {min_rows}: {file_path} ({row_count} 行)")
                            
                            # 檢查是否有 Class 列（除了 cleaned.csv）
                            if file_key != 'cleaned' and 'Class' in df.columns:
                                validation['checks'][f'{file_key}_has_class'] = True
                                class_ratio = df['Class'].mean()
                                validation['checks'][f'{file_key}_class_ratio'] = 0 <= class_ratio <= 1
                            elif file_key == 'cleaned':
                                validation['checks'][f'{file_key}_has_class'] = 'Class' in df.columns
                            
                        except Exception as e:
                            validation['issues'].append(f"讀取文件失敗 {file_path}: {str(e)}")
                    else:
                        validation['issues'].append(f"文件為空: {file_path}")
        
        # 檢查形狀數據
        if 'shapes' in result:
            for stage, shape in result['shapes'].items():
                if isinstance(shape, tuple) and len(shape) == 2:
                    validation['checks'][f'{stage}_shape_valid'] = shape[0] >= 0 and shape[1] >= 0
                else:
                    validation['issues'].append(f"無效的形狀數據: {stage} = {shape}")
        
        # 總結驗證結果
        if len(validation['issues']) == 0:
            validation['passed'] = True
            validation['summary'] = f"所有檢查通過 ({len(validation['checks'])} 項檢查)"
        else:
            validation['summary'] = f"發現 {len(validation['issues'])} 個問題"
        
        return validation
        
    except Exception as e:
        validation['issues'].append(f"驗證過程中發生錯誤: {str(e)}")
        return validation


if __name__ == '__main__':
    """模塊測試"""
    print("測試 Phase 2 pipeline 模塊...")
    
    # 測試 smoke 模式
    print("\n1. 測試 smoke 模式:")
    smoke_result = run_phase2(
        raw_path='data/raw/fraud_data.csv',
        output_dir='artifacts/test_smoke',
        smoke=True,
        sample_size=500
    )
    
    if smoke_result['success']:
        print("✅ Smoke 模式測試成功")
        
        # 驗證輸出
        validation = validate_phase2_output(smoke_result, min_rows=5)
        if validation['passed']:
            print("✅ Smoke 輸出驗證通過")
        else:
            print(f"⚠️ Smoke 輸出驗證問題: {validation['issues']}")
    else:
        print(f"❌ Smoke 模式測試失敗: {smoke_result.get('error', '未知錯誤')}")
    
    # 測試正常模式（可選，耗時較長）
    print("\n2. 測試正常模式（跳過，耗時較長）")
    print("   運行 'python run_phase2.py' 進行完整測試")
    
    print("\n" + "=" * 60)
    print("Phase 2 pipeline 模塊測試完成")
    print("=" * 60)
