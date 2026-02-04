# Step 2 — 變更預覽清單

## 將被新增的文件：

1. **`src/pipelines/phase2_pipeline.py`**
   - **目的**：實現可複用的 Phase 2 核心 pipeline 函數 `run_phase2()`
   - **功能**：
     - 接受參數：`raw_path`, `output_dir`, `smoke`（布林值）, `seed`, `sample_size`（smoke 模式用）
     - 返回字典包含：產物路徑、形狀、Class 比例、處理摘要
     - 當 `smoke=True` 時：抽樣小數據集（默認 2000 行），跳過大型平衡輸出或限制樣本數

2. **`artifacts/smoke_phase2/` 目錄**
   - **目的**：smoke 測試的專用輸出目錄
   - **生成文件**：smoke 版本的 5 個官方輸出文件（前綴可能加 `smoke_` 或保持原名）

## 將被修改的文件：

1. **`run_phase2.py`**
   - **修改原因**：從完整的 pipeline 實現改為 thin wrapper
   - **修改內容**：
     - 添加 argparse 參數解析（`--raw-path`, `--output-dir`, `--smoke`, `--seed`）
     - 導入並調用 `src.pipelines.phase2_pipeline.run_phase2()`
     - 保持現有命令行界面向後兼容
     - 移除重複的 pipeline 邏輯代碼

2. **`smoke_phase2.py`**
   - **修改原因**：消除與 `run_phase2.py` 的重複代碼
   - **修改內容**：
     - 移除所有 pipeline 實現函數（`test_data_loading`, `test_preprocessing`, `test_feature_selection`, `test_feature_extraction`, `test_imbalance_handling`, `test_visualization`）
     - 改為：
       a) 導入檢查（複用 `tools/import_check.py` 或輕量實現）
       b) 調用 `run_phase2(smoke=True, output_dir='artifacts/smoke_phase2/')`
       c) 驗證產物（使用封裝的檢查函數）
     - 更新輸出目錄從 `artifacts/` 改為 `artifacts/smoke_phase2/`

3. **`check_datasets.py`**
   - **修改原因**：封裝檢查邏輯供 smoke 測試複用
   - **修改內容**：
     - 將核心檢查邏輯封裝為函數：`scan_processed(dir_path)`, `check_dataset(filepath, description)`
     - 添加可選參數支持檢查任意目錄（不僅限於 `data/processed/`）
     - 保持現有命令行界面不變

4. **`README.md`**（可選）
   - **修改原因**：更新文檔反映新的架構
   - **修改內容**：
     - 更新 Phase 2 運行說明
     - 添加 smoke 測試說明
     - 說明新的目錄結構

## 將被移動/刪除的文件：

**無** - 本次重構不涉及文件移動或刪除，只修改內容。

## 破壞性操作預覽：

**無破壞性操作** - 所有修改都是添加新文件和修改現有文件內容，不會刪除或移動現有文件。

## Smoke 模式策略：

1. **數據抽樣**：當 `smoke=True` 時，只讀取原始數據的前 2000 行
2. **特徵提取優化**：限制多項式特徵的 degree（從 2 降為 1）或跳過某些特徵提取步驟
3. **不平衡處理優化**：
   - 可選1：跳過 SMOTE/ADASYN 平衡，只返回原始不平衡數據
   - 可選2：應用平衡但限制生成樣本數（如最多 1000 個合成樣本）
   - **建議**：採用選項2，但添加 `max_samples` 參數限制

## 保持不變的約束：

- ✅ 5個官方輸出文件名不變（在正式模式中）
- ✅ Phase 2 核心算法邏輯不變（只在 smoke 模式中優化性能）
- ✅ `smoke` 模式產物寫到 `artifacts/smoke_phase2/`（不污染 `data/processed/`）

---

**請確認：OK 執行**

等待您的確認後，我將開始 Step 3 — 執行去重重構。