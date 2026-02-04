# Phase 2 工程收斂任務清單

## A. 統一權威實現
- [x] 確認 `src/pipelines/phase2_pipeline.py` 是唯一權威實現
- [x] 把根目錄 `run_phase2.py` 改為 thin wrapper
- [x] 把根目錄 `smoke_phase2.py` 改為 thin wrapper

## B. 去除 sys.path hack
- [ ] 在所有根目錄腳本中刪除 `sys.path.append('src')`
- [ ] 在 src 內腳本中刪除 `sys.path.append('src')`
- [ ] 使用標準導入：`from src.xxx import yyy`

## C. 對齊文件命名與檢查腳本
- [ ] 更新 `check_datasets.py` 檢查 5 個正式輸出
- [ ] 實現 chunksize 讀取避免爆內存

## D. .gitignore 工程化
- [ ] 在 .gitignore 增加忽略：.venv/, artifacts/, notebook_outputs/
- [ ] 保留例外：!data/raw/fraud_data.csv

## E. requirements-min.txt 補齊最小依賴
- [ ] 檢查並更新 requirements-min.txt
- [ ] 確保包含 Phase 2 最小依賴集合

## F. README.md 更新到與現狀一致
- [ ] 把 Phase 2 checklist 標記為完成
- [ ] 增加「如何運行」的順序
- [ ] 更新目錄結構

## 驗收標準
- [ ] `python smoke_phase2.py` 運行成功
- [ ] `python run_phase2.py` 能啟動並成功運行
- [ ] `python check_datasets.py` 能輸出檢查結果
- [ ] `git status` 不再出現雜亂文件