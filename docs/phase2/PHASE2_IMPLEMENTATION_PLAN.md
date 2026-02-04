# Phase 2 實施計劃 - 特徵工程

## 概述
Phase 2 專注於特徵工程，包括數據預處理、特徵選擇和不平衡數據處理。本計劃將指導完成 Phase 2 的所有任務。

## Phase 2 檢查清單（來自 README.md）
1. 數據預處理與清洗
2. 特徵選擇與提取
3. 不平衡數據處理 (SMOTE, ADASYN)

## 實施計劃

### 1. 數據預處理與清洗
**目標**: 準備數據以供模型訓練，處理缺失值、異常值和標準化特徵。

**文件/腳本**:
- `02_feature_engineering.ipynb` - 主要特徵工程筆記本
- `src/data/preprocessing.py` - 可重用的預處理函數
- `src/data/cleaning.py` - 數據清洗函數

**函數/類別**:
- `DataPreprocessor` 類別:
  - `handle_missing_values()` - 處理缺失值
  - `detect_outliers()` - 檢測異常值
  - `scale_features()` - 特徵標準化
  - `split_data()` - 分割訓練/測試集
- `DataCleaner` 類別:
  - `remove_duplicates()` - 移除重複數據
  - `validate_data_types()` - 驗證數據類型
  - `fix_inconsistent_values()` - 修正不一致的值

**CLI 命令**:
```bash
# 運行預處理腳本
python src/data/preprocessing.py --input data/raw/fraud_data.csv --output data/processed/cleaned_data.csv

# 驗證預處理結果
python -c "import pandas as pd; df = pd.read_csv('data/processed/cleaned_data.csv'); print(f'Shape: {df.shape}'); print(f'Missing values: {df.isnull().sum().sum()}')"
```

**驗收標準**:
- 無缺失值
- 異常值已處理或標記
- 所有數值特徵已標準化
- 數據已正確分割為訓練集和測試集

### 2. 特徵選擇與提取
**目標**: 識別最重要的特徵並創建新特徵以提高模型性能。

**文件/腳本**:
- `02_feature_engineering.ipynb` - 特徵選擇與提取分析
- `src/features/selection.py` - 特徵選擇算法
- `src/features/extraction.py` - 特徵提取函數

**函數/類別**:
- `FeatureSelector` 類別:
  - `correlation_analysis()` - 相關性分析
  - `mutual_information()` - 互信息評分
  - `recursive_feature_elimination()` - 遞歸特徵消除
  - `feature_importance()` - 基於模型的特徵重要性
- `FeatureExtractor` 類別:
  - `create_time_features()` - 從時間創建特徵（小時、星期幾等）
  - `create_amount_features()` - 金額相關特徵
  - `create_interaction_features()` - 交互特徵
  - `create_polynomial_features()` - 多項式特徵

**CLI 命令**:
```bash
# 運行特徵選擇
python src/features/selection.py --input data/processed/cleaned_data.csv --output data/processed/selected_features.csv

# 運行特徵提取
python src/features/extraction.py --input data/processed/cleaned_data.csv --output data/processed/extracted_features.csv
```

**驗收標準**:
- 識別出與欺詐檢測最相關的 top-10 特徵
- 創建至少 5 個新的有意義的特徵
- 特徵維度減少至少 20%（從原始 32 個特徵）
- 特徵重要性評分已計算並可視化

### 3. 不平衡數據處理
**目標**: 處理數據不平衡問題，提高少數類別（欺詐交易）的檢測能力。

**文件/腳本**:
- `02_feature_engineering.ipynb` - 不平衡處理分析
- `src/data/imbalance.py` - 不平衡處理技術
- `src/data/sampling.py` - 採樣方法實現

**函數/類別**:
- `ImbalanceHandler` 類別:
  - `apply_smote()` - SMOTE 過採樣
  - `apply_adasyn()` - ADASYN 過採樣
  - `apply_undersampling()` - 欠採樣技術
  - `apply_class_weights()` - 類別權重調整
- `SamplingEvaluator` 類別:
  - `compare_sampling_methods()` - 比較不同採樣方法
  - `evaluate_balance()` - 評估平衡效果
  - `plot_class_distribution()` - 可視化類別分佈

**CLI 命令**:
```bash
# 應用 SMOTE 處理不平衡數據
python src/data/imbalance.py --method smote --input data/processed/selected_features.csv --output data/processed/balanced_smote.csv

# 應用 ADASYN 處理不平衡數據
python src/data/imbalance.py --method adasyn --input data/processed/selected_features.csv --output data/processed/balanced_adasyn.csv

# 比較不同方法
python src/data/sampling.py --compare --input data/processed/selected_features.csv
```

**驗收標準**:
- 欺詐交易比例從 ~1% 提升到至少 20-30%（用於訓練）
- 至少實現 2 種不同的不平衡處理方法
- 平衡後的數據集保持數據質量（無數據洩漏）
- 提供方法比較報告

## 文件結構更新
需要創建以下目錄和文件：

```
fraud_detection/
├── 02_feature_engineering.ipynb          # 主要特徵工程筆記本
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocessing.py
│   │   ├── cleaning.py
│   │   ├── imbalance.py
│   │   └── sampling.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── selection.py
│   │   └── extraction.py
│   └── visualization/
│       ├── __init__.py
│       └── feature_plots.py
├── data/
│   ├── processed/                        # 新增目錄
│   │   ├── cleaned_data.csv
│   │   ├── selected_features.csv
│   │   ├── extracted_features.csv
│   │   ├── balanced_smote.csv
│   │   └── balanced_adasyn.csv
│   └── raw/
│       └── fraud_data.csv
└── requirements.txt                      # 更新依賴
```

## 依賴更新
需要添加以下 Python 套件到 `requirements.txt`:
- imbalanced-learn (用於 SMOTE, ADASYN)
- scikit-learn (已存在，但確保最新版本)
- pandas, numpy, matplotlib, seaborn (已存在)

## 實施時間表
1. **第 1 天**: 設置項目結構，創建目錄和基礎文件
2. **第 2 天**: 實現數據預處理與清洗
3. **第 3 天**: 實現特徵選擇與提取
4. **第 4 天**: 實現不平衡數據處理
5. **第 5 天**: 整合所有組件，創建完整的工作流程

## 驗證與測試
每個階段都應包含：
1. 單元測試（使用 pytest）
2. 數據質量檢查
3. 可視化報告
4. 與 Phase 1 數據的兼容性檢查

## 成功指標
- 所有 Phase 2 檢查清單項目標記為完成
- 特徵工程流程可重現且文檔完整
- 處理後的數據可用於 Phase 3 模型訓練
- 代碼符合 PEP 8 標準且有適當的文檔

---

*計劃制定者: Cline (AI 助手)*  
*日期: 2026-01-31*  
*版本: 1.0*