# Credit Card Fraud Detection (Kaggle Portfolio)

## 項目概述

這是一個專業的信用卡欺詐檢測項目，旨在展示數據科學和機器學習技能。項目使用 Python 生態系統中的現代工具，遵循 Kaggle 競賽的最佳實踐。

## 技術棧

- **Python 3.9+**
- **數據處理**: Pandas, NumPy
- **機器學習**: Scikit-learn, XGBoost, LightGBM
- **可視化**: Matplotlib, Seaborn, Plotly
- **深度學習**: TensorFlow/Keras (可選)
- **版本控制**: Git, GitHub
- **開發環境**: Jupyter Notebook, VS Code

## 項目結構

```
fraud_detection/
├── README.md                    # 項目文檔
├── 01_data_generation.ipynb     # 數據生成與探索
├── 02_feature_engineering.ipynb # 特徵工程筆記本
├── generate_data.py             # 數據生成腳本
├── run_phase2.py                # Phase 2 特徵工程主入口 (thin wrapper)
├── run_phase3.py                # Phase 3 模型訓練主入口 (thin wrapper)
├── run_phase4.py                # Phase 4 API 部署主入口 (thin wrapper)
├── run_regression.ps1           # 一鍵回歸測試腳本
├── requirements.txt             # Phase 2-4 最小依賴包列表
├── requirements-optional.txt    # 可選依賴包列表
├── .gitignore                   # Git 忽略規則
├── tools/                       # 開發工具
│   ├── cleanup.py               # 安全清理工具
│   ├── prune_artifacts.py       # artifacts 清理工具
│   ├── run_notebook.py          # Notebook 運行工具
│   └── qa/                      # QA 測試腳本
│       ├── check_datasets.py            # 數據集檢查
│       ├── check_phase3_artifacts.py    # Phase 3 artifacts 檢查
│       ├── check_phase4_api.py          # Phase 4 API 測試
│       ├── check_phase4_artifacts.py    # Phase 4 artifacts 檢查
│       ├── check_syntax.py              # 語法檢查
│       ├── smoke_phase2.py              # Phase 2 冒煙測試
│       ├── smoke_phase3.py              # Phase 3 冒煙測試
│       ├── smoke_phase4.py              # Phase 4 冒煙測試
│       └── verify_data.py               # 數據驗證
├── data/                        # 數據文件
│   ├── raw/                     # 原始數據 (僅 fraud_data.csv 被 Git 跟踪)
│   └── processed/               # 處理後數據 (Git 忽略 *.csv)
├── artifacts/                   # 測試產物 (Git 忽略)
│   ├── phase2/                  # Phase 2 測試產物
│   ├── phase3/                  # Phase 3 測試產物 (模型 artifacts)
│   └── phase4/                  # Phase 4 測試產物 (可解釋性 artifacts)
├── notebook_outputs/            # Notebook 輸出 (Git 忽略)
└── src/                         # 源代碼 (核心邏輯)
    ├── __init__.py              # 根模塊初始化
    ├── data/                    # 數據處理模塊
    │   ├── __init__.py
    │   ├── preprocessing.py     # 數據預處理
    │   ├── imbalance.py         # 不平衡處理 (SMOTE/ADASYN)
    │   ├── cleaning.py          # 數據清洗
    │   └── sampling.py          # 採樣方法
    ├── features/                # 特徵工程模塊
    │   ├── __init__.py
    │   ├── selection.py         # 特徵選擇
    │   └── extraction.py        # 特徵提取
    ├── pipelines/               # Pipeline 模塊
    │   ├── __init__.py
    │   ├── phase2_pipeline.py   # Phase 2 核心 pipeline (權威實現)
    │   └── phase3_train_pipeline.py  # Phase 3 核心 pipeline (權威實現)
    ├── models/                  # 模型模塊 (Phase 3)
    │   ├── __init__.py
    │   ├── config.py            # 模型配置
    │   └── trainer.py           # 模型訓練器
    ├── evaluation/              # 評估模塊 (Phase 3)
    │   ├── __init__.py
    │   ├── metrics.py           # 評估指標計算
    │   └── threshold.py         # 閾值優化
    └── visualization/           # 可視化模塊
        ├── __init__.py
        └── feature_plots.py     # 特徵可視化
```

## Phase 2 架構設計

### 工程收斂原則
Phase 2 已完成嚴格的工程收斂，遵循以下原則：
1. **單一權威源**: 所有 Phase 2 邏輯統一在 `src/pipelines/phase2_pipeline.py` 中
2. **Thin Wrapper 模式**: 入口腳本 (`run_phase2.py`, `smoke_phase2.py`) 只做參數解析和調用核心 pipeline
3. **無重複代碼**: 消除所有重複實現，確保邏輯一致性
4. **標準導入**: 使用 Python 標準導入，無需 `sys.path` hack
5. **內存優化**: 大文件處理使用 `chunksize` 避免爆內存

### 核心組件
- **`src/pipelines/phase2_pipeline.py`**: Phase 2 核心 pipeline，包含 `run_phase2()` 和 `validate_phase2_output()` 函數
- **`run_phase2.py`**: 主入口點，提供命令行界面，支持正式模式和 smoke 測試模式
- **`smoke_phase2.py`**: 冒煙測試入口點，快速驗證 pipeline 基本功能
- **`check_datasets.py`**: 數據集檢查工具，支持大文件 chunksize 讀取

### Phase 2 工作流程
```
原始數據 (fraud_data.csv)
    ↓
[數據預處理] → cleaned.csv
    ↓
[特徵選擇] → selected.csv
    ↓
[特徵提取] → features.csv
    ↓
[不平衡處理] → train_smote.csv, train_adasyn.csv
```

## Phase 2 使用指南

### 快速開始
```bash
# 1. 安裝依賴
pip install -r requirements.txt

# 2. 運行冒煙測試（快速驗證）
python -m tools.qa.smoke_phase2

# 3. 運行完整 Phase 2
python run_phase2.py

# 4. 檢查生成的數據集
python -m tools.qa.check_datasets
```

### 命令行選項
```bash
# 正式模式（生成完整數據集）
python run_phase2.py

# Smoke 測試模式（快速測試）
python run_phase2.py --smoke --sample-size 1000

# 自定義輸出目錄
python run_phase2.py --output-dir my_output/

# 自定義原始數據路徑
python run_phase2.py --raw-path data/raw/my_data.csv

# 設置隨機種子
python run_phase2.py --seed 123
```

### 開發者指南
```python
# 在 Python 代碼中直接使用 Phase 2 pipeline
from src.pipelines.phase2_pipeline import run_phase2, validate_phase2_output

# 執行 Phase 2
result = run_phase2(
    raw_path='data/raw/fraud_data.csv',
    output_dir='data/processed',
    smoke=False,  # 正式模式
    seed=42
)

# 驗證輸出
validation = validate_phase2_output(result, check_files=True)
if validation['passed']:
    print("Phase 2 執行成功！")
```

## 數據集

### 合成數據生成
由於真實信用卡數據的隱私限制，我們首先生成合成數據集：
- **樣本數量**: 10,000 筆交易
- **特徵維度**: 30+ 個特徵 (V1-V28, Amount, Time, Class)
- **不平衡比例**: 欺詐交易約佔 0.5-1%
- **數據分佈**: 基於真實信用卡交易模式模擬

### 真實數據準備
後續可以替換為：
- Kaggle 信用卡欺詐檢測數據集
- IEEE-CIS Fraud Detection 數據集
- 其他公開的金融欺詐數據

## 項目路線圖

### Phase 1: 基礎設置 (已完成)
- [x] 項目初始化與結構設置
- [x] 合成數據生成
- [x] 數據探索性分析 (EDA)

### Phase 2: 特徵工程 (已完成)
- [x] 數據預處理與清洗
- [x] 特徵選擇與提取
- [x] 不平衡數據處理 (SMOTE, ADASYN)
- [x] 項目結構清潔與規範化

### Phase 3: 模型開發 (已完成)
- [x] 基準模型建立 (RandomForest)
- [x] 高級模型支持 (LightGBM, XGBoost 可選)
- [x] 完整的訓練 pipeline 實現
- [x] 標準化 artifacts 輸出
- [x] 工程交付層完善 (README, 驗收腳本)

### Phase 4: 部署與可解釋性 (已完成)
- [x] 部署為 REST API (FastAPI/Flask)
- [x] 模型解釋性分析 (特徵重要性提取)
- [x] 可解釋性 artifacts 生成與驗收
- [ ] 超參數優化 (Grid Search, Bayesian Optimization) - 未來工作

## 評估指標

由於數據不平衡，我們關注以下指標：
- **精確度-召回率曲線** (Precision-Recall Curve)
- **AUC-PR** (Area Under Precision-Recall Curve)
- **F1-Score** (精確率與召回率的調和平均)
- **混淆矩陣** (Confusion Matrix)
- **ROC-AUC** (Receiver Operating Characteristic)

## 驗收測試

### Phase 2 工程收斂驗收標準
以下測試確保 Phase 2 已完成嚴格的工程收斂：

1. **單一權威源測試**
   ```bash
   # 檢查是否只有一個 Phase 2 pipeline 實現
   grep -r "def run_phase2" src/ --include="*.py"
   # 應該只顯示 src/pipelines/phase2_pipeline.py
   ```

2. **Thin Wrapper 測試**
   ```bash
   # 檢查入口腳本是否只調用核心 pipeline
   grep -n "from src.pipelines.phase2_pipeline import" run_phase2.py smoke_phase2.py
   ```

3. **無 sys.path hack 測試**
   ```bash
   # 檢查是否有 sys.path.append 調用
   grep -r "sys.path.append" . --include="*.py" --exclude-dir=.venv
   # 應該沒有結果
   ```

4. **標準導入測試**
   ```bash
   # 測試所有腳本能否直接運行
   python -c "from src.pipelines.phase2_pipeline import run_phase2; print('導入成功')"
   ```

### 運行驗收測試
```bash
# 1. 運行冒煙測試（基本功能驗證）
python -m tools.qa.smoke_phase2

# 2. 運行完整 Phase 2（正式模式）
python run_phase2.py --smoke --sample-size 2000

# 3. 檢查生成的數據集
python -m tools.qa.check_datasets

# 4. 驗證工程收斂
echo "=== 工程收斂驗證 ==="
echo "1. 檢查單一權威源..."
grep -r "def run_phase2" src/ --include="*.py" | wc -l
echo "2. 檢查 thin wrapper 模式..."
grep -n "from src.pipelines.phase2_pipeline import" run_phase2.py smoke_phase2.py | wc -l
echo "3. 檢查 sys.path hack..."
grep -r "sys.path.append" . --include="*.py" --exclude-dir=.venv 2>/dev/null | wc -l
```

## 使用方法

### 環境設置
```bash
# 克隆倉庫
git clone https://github.com/Allen-so/fraud-detection.git
cd fraud-detection

# 創建虛擬環境
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# 安裝依賴 (最小安裝，包含 imbalanced-learn 用於 SMOTE/ADASYN)
pip install -r requirements-min.txt
```

### 運行 Phase 2 特徵工程
```bash
# 運行 Phase 2 主腳本 (生成 cleaned.csv, selected.csv, features.csv, train_smote.csv, train_adasyn.csv)
python run_phase2.py

# 運行冒煙測試 (測試產物保存到 artifacts/ 目錄)
python -m tools.qa.smoke_phase2

# 檢查數據集 (自動掃描 data/processed/*.csv)
python -m tools.qa.check_datasets
```

### 在 Jupyter Notebook 中運行
```bash
jupyter notebook 01_data_generation.ipynb
```

## Phase 3 驗收檢查清單

在進行任何 Phase 3 相關更改後，必須運行以下命令確保所有功能正常：

```bash
# 1. 檢查語法
python -m tools.qa.check_syntax

# 2. 運行冒煙測試
python -m tools.qa.smoke_phase3

# 3. 運行完整 Phase 3 測試
python run_phase3.py --model rf --data-mode raw --sample-n 2000 --test-size 0.2 --seed 42

# 4. 檢查生成的 artifacts
python -m tools.qa.check_phase3_artifacts
```

**注意**: 這些測試必須全部通過才能確認 Phase 3 功能正常。

### PowerShell 提示

```powershell
# 預覽 JSON 文件內容（無需 Unix head 命令）
Get-Content artifacts/phase3/run_*/metrics.json -TotalCount 50

# 或使用 Python 的 json.tool 模組
python -m json.tool artifacts/phase3/run_*/metrics.json | Select-Object -First 50

# 查看最新 run 目錄的配置
$latestRun = Get-ChildItem artifacts/phase3 -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content "$($latestRun.FullName)\config.json" | ConvertFrom-Json

# 注意：PowerShell 中沒有 'head' 命令，請使用上述替代方法
```

### Artifacts 清理

使用 `tools/prune_artifacts.py` 清理舊的 run 目錄，保留最新的 N 個：

```bash
# 乾運行模式，顯示要刪除的內容（默認）
python tools/prune_artifacts.py --dry-run

# 實際刪除，保留最新的 5 個（需要 --no-dry-run 和 --yes）
python tools/prune_artifacts.py --keep 5 --no-dry-run --yes

# 只清理特定目錄
python tools/prune_artifacts.py --targets artifacts/phase3 --dry-run

# 保留更多目錄
python tools/prune_artifacts.py --keep 10 --dry-run
```

**注意**：
- 默認為乾運行模式，只顯示不刪除
- 實際刪除需要同時使用 `--no-dry-run` 和 `--yes` 參數
- 永遠不會刪除 `data/raw`、`data/processed` 或 `src/` 目錄
- 安全保護：拒絕刪除 `artifacts/` 目錄外的目標路徑
- 默認清理目標包括：`artifacts/phase3`、`artifacts/smoke_phase3`、`artifacts/test_phase3`、`artifacts/demo_phase3`、`artifacts/phase4`、`artifacts/smoke_phase4`

## Phase 3 模型訓練

### Phase 3 架構設計

Phase 3 遵循與 Phase 2 相同的工程收斂原則，實現了完整的模型訓練 pipeline：

#### 工程收斂原則
1. **單一權威源**: 所有 Phase 3 邏輯統一在 `src/pipelines/phase3_train_pipeline.py` 中
2. **Thin Wrapper 模式**: 入口腳本 (`run_phase3.py`, `smoke_phase3.py`) 只做參數解析和調用核心 pipeline
3. **可選依賴處理**: LightGBM 和 XGBoost 為可選依賴，未安裝時自動跳過，不影響 RandomForest 運行
4. **避免數據泄露**: 訓練集 fit，測試集只 transform，確保評估指標可信
5. **標準化輸出**: 所有模型輸出遵循統一的 artifacts 格式

#### 核心組件
- **`src/pipelines/phase3_train_pipeline.py`**: Phase 3 核心 pipeline，包含 `run_phase3()` 和 `validate_phase3_output()` 函數
- **`run_phase3.py`**: 主入口點，提供命令行界面，使用標準導入
- **`smoke_phase3.py`**: 冒煙測試入口點，自動啟用 sample_n=1000，只跑 RandomForest
- **`check_phase3_artifacts.py`**: Phase 3 artifacts 驗收檢查工具

#### Phase 3 工作流程
```
Phase 2 輸出數據 (features.csv 或 raw 數據)
    ↓
[數據分割] → 訓練集 (70%) + 測試集 (30%)
    ↓
[模型訓練] → RandomForest / LightGBM / XGBoost
    ↓
[模型評估] → 計算 ROC-AUC, PR-AUC, F1, Recall, Precision
    ↓
[閾值優化] → 基於 F1-score 選擇最佳閾值
    ↓
[保存 artifacts] → model.joblib, config.json, metrics.json, threshold_report.json
```

### Phase 3 使用指南

#### 快速開始（Phase 3）
```bash
# 1. 安裝依賴（已包含在 requirements-min.txt 中）
pip install -r requirements-min.txt

# 2. 運行冒煙測試（快速驗證）
python -m tools.qa.smoke_phase3

# 3. 運行完整 Phase 3（使用 RandomForest 模型）
python run_phase3.py --model rf --data raw --sample_n 5000

# 4. 檢查生成的 artifacts
python -m tools.qa.check_phase3_artifacts
```

#### PowerShell 命令（Windows 用戶）
```powershell
# 1. 安裝依賴
pip install -r requirements-min.txt

# 2. 運行冒煙測試
python -m tools.qa.smoke_phase3

# 3. 運行完整 Phase 3（使用 RandomForest 模型）
python run_phase3.py --model rf --data raw --sample_n 5000

# 4. 檢查生成的 artifacts
python -m tools.qa.check_phase3_artifacts

# 5. 完整回歸測試（驗證 Phase 3 穩定性）
python -m compileall src
python -m tools.qa.check_syntax
python -m tools.qa.smoke_phase3
python run_phase3.py --model rf --data raw --sample-n 2000 --test-size 0.2 --seed 42
python -m tools.qa.check_phase3_artifacts

# 6. 查看最新 artifacts 的指標
$latestRun = Get-ChildItem artifacts/phase3 -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
python -m tools.qa.check_phase3_artifacts --run-dir $latestRun.FullName

# 7. 查看 metrics.json 內容
$latestRun = Get-ChildItem artifacts/phase3 -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content "$($latestRun.FullName)\metrics.json" | ConvertFrom-Json | Select-Object roc_auc, pr_auc

# 8. 查看 config.json 內容
$latestRun = Get-ChildItem artifacts/phase3 -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content "$($latestRun.FullName)\config.json" | ConvertFrom-Json | Select-Object model_name, data_mode, sample_n, test_size, seed

# 9. 批量清理舊的 artifacts（保留最近 5 個）
$runs = Get-ChildItem artifacts/phase3 -Directory | Sort-Object LastWriteTime -Descending
if ($runs.Count -gt 5) {
    $runs | Select-Object -Skip 5 | Remove-Item -Recurse -Force
    Write-Host "已清理 $(($runs.Count - 5)) 個舊的 artifacts"
}
```

#### 命令行選項
```bash
# 基本用法：使用 RandomForest 模型，從原始數據開始
python run_phase3.py --model rf --data raw

# 使用 Phase 2 特徵工程後的數據
python run_phase3.py --model rf --data phase2_features

# 嘗試 LightGBM 模型（如果已安裝）
python run_phase3.py --model lgbm --data raw

# 嘗試 XGBoost 模型（如果已安裝）
python run_phase3.py --model xgb --data raw

# 限制數據樣本數量（用於快速測試）
python run_phase3.py --model rf --data raw --sample_n 2000

# 設置測試集比例
python run_phase3.py --model rf --data raw --test_size 0.2

# 設置隨機種子
python run_phase3.py --model rf --data raw --seed 42

# Smoke 模式（自動啟用 sample_n=1000，只跑 RandomForest）
python run_phase3.py --smoke
```

#### 可選依賴說明
- **LightGBM 和 XGBoost 為可選依賴**：未安裝時會自動跳過，不影響 RandomForest 運行
- **RandomForest 為必備模型**：使用 scikit-learn 的 RandomForestClassifier，無需額外安裝
- **錯誤處理**：如果嘗試運行未安裝的模型，會顯示明確提示並自動跳過

#### 開發者指南
```python
# 在 Python 代碼中直接使用 Phase 3 pipeline
from src.pipelines.phase3_train_pipeline import run_phase3, validate_phase3_output

# 執行 Phase 3
result = run_phase3(
    data_mode='raw',           # 'raw' 或 'phase2_features'
    model_name='rf',           # 'rf', 'lgbm', 'xgb'
    sample_n=None,             # 限制樣本數量，None 表示使用全部數據
    test_size=0.3,             # 測試集比例
    smoke=False,               # Smoke 測試模式
    seed=42                    # 隨機種子
)

# 驗證輸出
validation = validate_phase3_output(result, check_files=True)
if validation['passed']:
    print("Phase 3 執行成功！")
```

## Phase 3 輸出文件

Phase 3 生成標準化的 artifacts，保存在 `artifacts/phase3/run_YYYYMMDD_HHMMSS/` 目錄中：

### 必須文件（驗收檢查目標）
1. **`model.joblib`** - 訓練好的模型（使用 joblib 序列化）
2. **`config.json`** - 訓練配置參數（數據模式、模型類型、樣本數量等）
3. **`metrics.json`** - 評估指標（ROC-AUC, PR-AUC, F1, Recall, Precision）
4. **`threshold_report.json`** - 閾值優化報告（最佳閾值、對應的 F1-score 等）

### 輔助文件
5. **`train_summary.json`** - 訓練過程摘要（訓練時間、特徵數量、類別分佈等）

### artifacts/phase3 目錄結構
```
artifacts/phase3/
├── run_20260202_231432/          # 每次運行創建獨立目錄
│   ├── config.json              # 配置參數
│   ├── metrics.json             # 評估指標
│   ├── model.joblib             # 序列化模型
│   ├── threshold_report.json    # 閾值報告
│   └── train_summary.json       # 訓練摘要
├── run_20260202_231025/          # 另一次運行
│   └── ...
└── ...
```

**注意**: `artifacts/` 目錄被 `.gitignore` 忽略，不會被 Git 跟踪。

## Phase 4 部署層

### Phase 4 架構設計

Phase 4 實現了模型部署層，將 Phase 3 訓練的模型部署為 REST API。遵循與 Phase 2/3 相同的工程收斂原則：

#### 工程收斂原則
1. **單一權威源**: 所有 Phase 4 部署邏輯統一在 `src/pipelines/phase4_deploy_pipeline.py` 中
2. **Thin Wrapper 模式**: 入口腳本 (`run_phase4.py`, `smoke_phase4.py`, `check_phase4_api.py`) 只做參數解析和調用核心 pipeline
3. **無重複代碼**: 模型加載和預測邏輯統一在權威實現中
4. **標準化 API**: 使用 FastAPI 提供標準化的 REST 端點
5. **環境變量支持**: 支持 `MODEL_RUN_DIR` 環境變量指定模型路徑

#### 核心組件
- **`src/pipelines/phase4_deploy_pipeline.py`**: Phase 4 核心 pipeline，包含模型加載、驗證和預測函數
- **`src/deployment/api.py`**: FastAPI 應用，提供 `/health`, `/model_info`, `/predict` 端點
- **`src/deployment/schemas.py`**: Pydantic 模型，用於請求/響應驗證
- **`src/deployment/model_loader.py`**: 模型加載器，支持單例模式和熱重載
- **`run_phase4.py`**: 主入口點，啟動 FastAPI 服務器
- **`smoke_phase4.py`**: 冒煙測試，在進程內測試 API 功能
- **`check_phase4_api.py`**: 驗收測試，測試運行中的 API 服務器
- **`requirements-phase4.txt`**: Phase 4 額外依賴 (FastAPI, uvicorn, pydantic)

#### Phase 4 工作流程
```
Phase 3 artifacts (artifacts/phase3/run_*/)
    ↓
[模型加載] → 自動加載最新模型或指定模型
    ↓
[API 服務] → FastAPI 提供 REST 端點
    ↓
[預測請求] → JSON 格式的數據行
    ↓
[預測響應] → 概率和標籤 (0/1)
```

### Phase 4 使用指南

#### 快速開始（Phase 4）
```bash
# 1. 安裝 Phase 4 依賴
pip install -r requirements-min.txt -r requirements-phase4.txt

# 2. 運行冒煙測試（快速驗證）
python -m tools.qa.smoke_phase4

# 3. 啟動 API 服務器
python run_phase4.py

# 4. 在另一個終端中運行驗收測試
python -m tools.qa.check_phase4_api

# 5. 訪問 API 文檔
# 瀏覽器打開: http://localhost:8000/docs
```

#### PowerShell 命令（Windows 用戶）
```powershell
# 1. 安裝 Phase 4 依賴
pip install -r requirements-min.txt -r requirements-phase4.txt

# 2. 運行冒煙測試
python -m tools.qa.smoke_phase4

# 3. 啟動 API 服務器（後台運行）
Start-Process python -ArgumentList "run_phase4.py" -NoNewWindow

# 4. 等待服務器啟動，然後運行驗收測試
Start-Sleep -Seconds 5
python -m tools.qa.check_phase4_api

# 5. 停止服務器（如果需要）
# 按 Ctrl+C 在服務器終端中停止

# 6. 使用特定模型目錄啟動服務器
$env:MODEL_RUN_DIR="artifacts/phase3/run_20260203_195510"
python run_phase4.py --host 127.0.0.1 --port 8080

# 7. 測試 API 端點
curl -X GET "http://localhost:8000/health"
curl -X GET "http://localhost:8000/model_info"
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{"rows": [{"Time": 0.0, "V1": -1.359807, "V2": -0.072781, "V3": 2.536347, "V4": 1.378155, "V5": -0.338321, "V6": 0.462388, "V7": 0.239599, "V8": 0.098698, "V9": 0.363787, "V10": 0.090794, "V11": -0.551600, "V12": -0.617801, "V13": -0.991390, "V14": -0.311169, "V15": 1.468177, "V16": -0.470401, "V17": 0.207971, "V18": 0.025791, "V19": 0.403993, "V20": 0.251412, "V21": -0.018307, "V22": 0.277838, "V23": -0.110474, "V24": 0.066928, "V25": 0.128539, "V26": -0.189115, "V27": 0.133558, "V28": -0.021053, "Amount": 149.62}]}'
```

#### 命令行選項（run_phase4.py）
```bash
# 基本用法：使用默認設置啟動服務器
python run_phase4.py

# 指定主機和端口
python run_phase4.py --host 127.0.0.1 --port 8080

# 使用特定模型目錄
python run_phase4.py --run-dir artifacts/phase3/run_20260203_195510

# 設置環境變量（等價於 --run-dir）
set MODEL_RUN_DIR=artifacts/phase3/run_20260203_195510
python run_phase4.py

# 啟用開發模式自動重載
python run_phase4.py --reload

# 設置工作進程數量
python run_phase4.py --workers 4
```

#### API 端點

##### 1. 健康檢查
```bash
GET /health
```
響應：
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2026-02-03T22:30:45.123456"
}
```

##### 2. 模型信息
```bash
GET /model_info
```
響應：
```json
{
  "run_id": "run_20260203_195510",
  "model_name": "rf",
  "threshold": 0.16,
  "config": {
    "data_mode": "raw",
    "model_name": "rf",
    "seed": 42,
    "sample_n": 2000,
    "test_size": 0.2,
    "smoke_mode": false,
    "run_id": "run_20260203_195510",
    "timestamp": "2026-02-03T19:55:16.818986",
    "git_commit_hash": "376889b",
    "requested_model": "rf"
  },
  "metrics_summary": {
    "best_f1_threshold": 0.16,
    "roc_auc": 0.7362521150592216,
    "pr_auc": 0.25231720956570897
  }
}
```

##### 3. 預測端點
```bash
POST /predict
```
請求：
```json
{
  "rows": [
    {
      "Time": 0.0,
      "V1": -1.359807,
      "V2": -0.072781,
      "V3": 2.536347,
      "V4": 1.378155,
      "V5": -0.338321,
      "V6": 0.462388,
      "V7": 0.239599,
      "V8": 0.098698,
      "V9": 0.363787,
      "V10": 0.090794,
      "V11": -0.551600,
      "V12": -0.617801,
      "V13": -0.991390,
      "V14": -0.311169,
      "V15": 1.468177,
      "V16": -0.470401,
      "V17": 0.207971,
      "V18": 0.025791,
      "V19": 0.403993,
      "V20": 0.251412,
      "V21": -0.018307,
      "V22": 0.277838,
      "V23": -0.110474,
      "V24": 0.066928,
      "V25": 0.128539,
      "V26": -0.189115,
      "V27": 0.133558,
      "V28": -0.021053,
      "Amount": 149.62
    }
  ]
}
```
響應：
```json
{
  "predictions": [
    {
      "probability": 0.123456789,
      "label": 0
    }
  ],
  "model_info": {
    "run_id": "run_20260203_195510",
    "model_name": "rf",
    "data_mode": "raw",
    "timestamp": "2026-02-03T19:55:16.818986"
  },
  "threshold": 0.16
}
```

#### 開發者指南
```python
# 在 Python 代碼中直接使用 Phase 4 pipeline
from src.pipelines.phase4_deploy_pipeline import (
    resolve_latest_run_dir,
    load_phase3_artifacts,
    predict
)

# 解析最新模型目錄
run_dir = resolve_latest_run_dir(base_dir="artifacts/phase3")
print(f"加載模型從: {run_dir}")

# 加載模型和 artifacts
model, config, metrics, threshold_report, threshold = load_phase3_artifacts(run_dir)

# 準備數據
import pandas as pd
df = pd.DataFrame([{
    "Time": 0.0,
    "V1": -1.359807,
    "V2": -0.072781,
    "V3": 2.536347,
    "V4": 1.378155,
    "V5": -0.338321,
    "V6": 0.462388,
    "V7": 0.239599,
    "V8": 0.098698,
    "V9": 0.363787,
    "V10": 0.090794,
    "V11": -0.551600,
    "V12": -0.617801,
    "V13": -0.991390,
    "V14": -0.311169,
    "V15": 1.468177,
    "V16": -0.470401,
    "V17": 0.207971,
    "V18": 0.025791,
    "V19": 0.403993,
    "V20": 0.251412,
    "V21": -0.018307,
    "V22": 0.277838,
    "V23": -0.110474,
    "V24": 0.066928,
    "V25": 0.128539,
    "V26": -0.189115,
    "V27": 0.133558,
    "V28": -0.021053,
    "Amount": 149.62
}])

# 進行預測
proba, labels = predict(df, model, threshold)
print(f"預測概率: {proba[0]:.4f}, 標籤: {labels[0]}")
```

### Phase 4 回歸檢查清單

在進行任何 Phase 4 相關更改後，必須運行以下命令確保所有功能正常：

```bash
# 1. 檢查語法
python -m tools.qa.check_syntax

# 2. 運行冒煙測試（進程內測試）
python -m tools.qa.smoke_phase4

# 3. 啟動 API 服務器（在一個終端中）
python run_phase4.py

# 4. 在另一個終端中運行驗收測試
python -m tools.qa.check_phase4_api

# 5. 檢查可解釋性 artifacts
python -m tools.qa.check_phase4_artifacts

# 6. 可選：測試特定模型目錄
python run_phase4.py --run-dir artifacts/phase3/run_20260203_195510
python -m tools.qa.check_phase4_api --url http://localhost:8000
```

**注意**: 這些測試必須全部通過才能確認 Phase 4 功能正常。

### Phase 4 一鍵回歸測試命令

為了簡化測試流程，可以使用以下一鍵命令進行完整的 Phase 4 回歸測試：

```bash
# 一鍵回歸測試（所有 Phase 4 功能）
echo "=== Phase 4 回歸測試開始 ==="
echo "1. 檢查語法..."
python -m tools.qa.check_syntax
echo "2. 運行冒煙測試..."
python -m tools.qa.smoke_phase4
echo "3. 啟動 API 服務器..."
python run_phase4.py &
SERVER_PID=$!
echo "API 服務器 PID: $SERVER_PID"
sleep 5
echo "4. 運行 API 驗收測試..."
python -m tools.qa.check_phase4_api
echo "5. 檢查可解釋性 artifacts..."
python -m tools.qa.check_phase4_artifacts
echo "6. 停止 API 服務器..."
kill $SERVER_PID
echo "=== Phase 4 回歸測試完成 ==="
```

**PowerShell 版本**:
```powershell
# PowerShell 一鍵回歸測試
Write-Host "=== Phase 4 回歸測試開始 ===" -ForegroundColor Green
Write-Host "1. 檢查語法..." -ForegroundColor Yellow
python -m tools.qa.check_syntax
Write-Host "2. 運行冒煙測試..." -ForegroundColor Yellow
python -m tools.qa.smoke_phase4
Write-Host "3. 啟動 API 服務器..." -ForegroundColor Yellow
$job = Start-Job -ScriptBlock { python run_phase4.py }
Start-Sleep -Seconds 5
Write-Host "4. 運行 API 驗收測試..." -ForegroundColor Yellow
python -m tools.qa.check_phase4_api
Write-Host "5. 檢查可解釋性 artifacts..." -ForegroundColor Yellow
python -m tools.qa.check_phase4_artifacts
Write-Host "6. 停止 API 服務器..." -ForegroundColor Yellow
Stop-Job $job
Remove-Job $job
Write-Host "=== Phase 4 回歸測試完成 ===" -ForegroundColor Green
```

**注意**: 一鍵命令會自動啟動和停止 API 服務器，確保測試環境乾淨。

### Phase 4 可解釋性功能

Phase 4 新增了模型可解釋性功能，提供特徵重要性分析和可解釋性 artifacts 生成：

#### 可解釋性端點
1. **GET /explain/feature_importance** - 獲取模型特徵重要性
   - 支持 RandomForest (feature_importances_), LogisticRegression (coef_) 等模型
   - 返回前20個重要特徵，包含累積重要性
   - 可選參數 `top_n` 指定返回的特徵數量

2. **GET /explain/artifact** - 獲取可解釋性 artifact 信息
   - 返回生成的 explainability.json 文件信息
   - 包含生成時間、模型信息、特徵重要性等

#### 可解釋性 artifacts
Phase 4 生成的可解釋性 artifacts 保存在 `artifacts/phase4/run_YYYYMMDD_HHMMSS/` 目錄中：
- **`explainability.json`** - 可解釋性 artifact，包含：
  - 模型信息和配置摘要
  - 特徵重要性數據（前20個重要特徵）
  - 累積重要性指標
  - 生成時間戳和模型類型

#### 驗收檢查
使用 `check_phase4_artifacts.py` 驗證可解釋性 artifacts：
```bash
# 檢查最新的 Phase 4 artifacts
python -m tools.qa.check_phase4_artifacts

# 檢查指定目錄
python -m tools.qa.check_phase4_artifacts --run-dir artifacts/phase4/run_20260204_002355

# 檢查與 Phase 3 的一致性
python -m tools.qa.check_phase4_artifacts --phase3-run-dir artifacts/phase3/run_20260203_225608
```

#### PowerShell 示例
```powershell
# 獲取特徵重要性
Invoke-RestMethod -Uri "http://localhost:8000/explain/feature_importance" -Method Get | ConvertTo-Json -Depth 4

# 獲取前5個重要特徵
Invoke-RestMethod -Uri "http://localhost:8000/explain/feature_importance?top_n=5" -Method Get | ConvertTo-Json -Depth 4

# 查看可解釋性 artifact
Invoke-RestMethod -Uri "http://localhost:8000/explain/artifact" -Method Get | ConvertTo-Json -Depth 4

# 檢查 artifacts
python -m tools.qa.check_phase4_artifacts --verbose
```

### Phase 4 項目結構更新

```
fraud_detection/
├── src/
│   ├── pipelines/
│   │   └── phase4_deploy_pipeline.py  # Phase 4 核心 pipeline
│   └── deployment/                    # 新增：部署模塊
│       ├── __init__.py
│       ├── api.py                     # FastAPI 應用
│       ├── schemas.py                 # Pydantic 模型
│       └── model_loader.py            # 模型加載器
├── run_phase4.py                      # Phase 4 主入口
├── smoke_phase4.py                    # Phase 4 冒煙測試
├── check_phase4_api.py                # Phase 4 API 驗收測試
└── requirements-phase4.txt            # Phase 4 額外依賴
```

## Phase 2 輸出文件

Phase 2 生成以下 5 個官方輸出文件（位於 `data/processed/`，被 `.gitignore` 忽略）：
1. `cleaned.csv` - 清洗後的數據
2. `selected.csv` - 選擇後的特徵
3. `features.csv` - 提取後的特徵
4. `train_smote.csv` - SMOTE 平衡後的訓練數據
5. `train_adasyn.csv` - ADASYN 平衡後的訓練數據

**注意**: 這些文件不會被 Git 跟踪，每次運行 `run_phase2.py` 時會重新生成。

## 安全清理工具 (Phase 2 工程收斂)

Phase 2 引入了安全清理工具 (`tools/cleanup.py`)，用於自動清理臨時文件和垃圾文件，避免污染項目目錄。

### 清理模式
- **safe 模式**: 只清理垃圾文件（默認）
  - `artifacts/`, `notebook_outputs/`
  - `**/__pycache__/`, `**/*.pyc`, `**/.ipynb_checkpoints/`
  - 臨時文件: `*.tmp`, `*.temp`, `*.log`, `*.cache`
- **all 模式**: 在 safe 基礎上擴展，清理更多臨時文件

### 使用示例
```bash
# 安全模式，只顯示要刪除的文件（dry-run）
python tools/cleanup.py --mode safe --dry-run

# 安全模式，實際執行刪除
python tools/cleanup.py --mode safe --yes

# 所有模式，顯示要刪除的文件
python tools/cleanup.py --mode all --dry-run

# 清理特定目錄（如 smoke 測試產物）
python tools/cleanup.py --target artifacts/smoke_phase2 --yes
```

### 安全保護
清理工具會自動保護重要文件：
- `data/raw/fraud_data.csv` (原始數據)
- `data/processed/` 目錄中的所有文件 (Phase 2 正式輸出)
- 所有源代碼文件 (`*.py`)
- 配置文件 (`*.md`, `*.txt`, `*.yml`, `*.yaml`)

## Git 忽略規則

項目使用 `.gitignore` 來管理大型文件和臨時文件：
- `data/processed/*.csv` - 忽略所有處理後的數據文件
- `!data/raw/fraud_data.csv` - 例外：保留原始數據文件
- `artifacts/` - 忽略測試產物
- `notebook_outputs/` - 忽略 Notebook 輸出
- `.venv/` - 忽略虛擬環境
- `**/__pycache__/`, `**/*.pyc`, `**/.ipynb_checkpoints/` - Phase 2 工程收斂清理目標

## 貢獻指南

1. Fork 本項目
2. 創建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 開啟 Pull Request

## 許可證

本項目採用 MIT 許可證 - 詳見 [LICENSE](LICENSE) 文件。

## 聯繫方式

**Allen Su** - 商業分析轉型 AI 工程師
- GitHub: [@Allen-so](https://github.com/Allen-so)
- LinkedIn: [Allen Su](https://linkedin.com/in/allen-su)

## 最終檢查清單 (FINAL CHECKLIST)

### 項目狀態驗證
✅ **所有測試通過**: 8/8 回歸測試全部通過
✅ **根目錄乾淨**: 只保留必要的用戶面向文件
✅ **Git 衛生良好**: 所有生成文件正確忽略
✅ **Phase 4 API 正確**: 空請求返回 HTTP 400 (非 500)
✅ **單一權威源**: 所有核心邏輯在 `src/` 目錄中
✅ **Thin Wrapper 模式**: 根目錄只有最小入口腳本
✅ **QA 腳本集中**: 所有測試腳本在 `tools/qa/` 目錄中

### 快速使用指南
```powershell
# 1. 安裝依賴
pip install -r requirements.txt

# 2. 運行完整回歸測試
powershell -ExecutionPolicy Bypass -File run_regression.ps1

# 3. 運行 Phase 2 (特徵工程)
python run_phase2.py

# 4. 運行 Phase 3 (模型訓練)
python run_phase3.py --model rf --data raw

# 5. 運行 Phase 4 (API 部署)
python run_phase4.py
# 在另一個終端中測試 API
python -m tools.qa.check_phase4_api
```

### 項目結構 (深度 2)
```
fraud_detection/
├── .gitignore
├── 01_data_generation.ipynb
├── 02_feature_engineering.ipynb
├── generate_data.py
├── README.md
├── requirements-optional.txt
├── requirements.txt
├── run_phase2.py
├── run_phase3.py
├── run_phase4.py
├── run_regression.ps1
├── artifacts/           # Git 忽略
├── data/
│   ├── processed/      # Git 忽略
│   └── raw/
│       └── fraud_data.csv
├── docs/
│   └── phase2/
├── notebook_outputs/   # Git 忽略
├── src/
│   ├── data/
│   ├── deployment/
│   ├── evaluation/
│   ├── features/
│   ├── models/
│   ├── pipelines/
│   └── visualization/
└── tools/
    ├── cleanup.py
    ├── prune_artifacts.py
    ├── run_notebook.py
    └── qa/
        ├── check_datasets.py
        ├── check_phase3_artifacts.py
        ├── check_phase4_api.py
        ├── check_phase4_artifacts.py
        ├── check_syntax.py
        ├── smoke_phase2.py
        ├── smoke_phase3.py
        ├── smoke_phase4.py
        └── verify_data.py
```

### Git 狀態驗證
```bash
# 應該顯示只有 artifacts/ 是未追蹤的
git status
# On branch master
# Untracked files:
#   (use "git add <file>..." to include in what will be committed)
#         artifacts/
# nothing added to commit but untracked files present (use "git add" to track)
```

## 致謝

- Kaggle 社區提供的數據集和解決方案
- Scikit-learn 和 Python 數據科學生態系統
- 所有開源貢獻者
