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
├── 02_feature_engineering.ipynb # 特徵工程
├── 03_model_training.ipynb      # 模型訓練與評估
├── 04_model_optimization.ipynb  # 超參數優化
├── 05_deployment.ipynb          # 模型部署與API
├── data/                        # 數據文件
│   ├── raw/                     # 原始數據
│   ├── processed/               # 處理後數據
│   └── external/                # 外部數據源
├── models/                      # 訓練好的模型
├── src/                         # 源代碼
│   ├── data/                    # 數據處理模塊
│   ├── features/                # 特徵工程模塊
│   ├── models/                  # 模型定義模塊
│   └── visualization/           # 可視化模塊
└── requirements.txt             # 依賴包列表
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

### Phase 1: 基礎設置 (當前)
- [x] 項目初始化與結構設置
- [x] 合成數據生成
- [ ] 數據探索性分析 (EDA)

### Phase 2: 特徵工程
- [ ] 數據預處理與清洗
- [ ] 特徵選擇與提取
- [ ] 不平衡數據處理 (SMOTE, ADASYN)

### Phase 3: 模型開發
- [ ] 基準模型建立 (Logistic Regression, Random Forest)
- [ ] 高級模型嘗試 (XGBoost, LightGBM, Neural Networks)
- [ ] 模型集成與堆疊

### Phase 4: 優化與部署
- [ ] 超參數優化 (Grid Search, Bayesian Optimization)
- [ ] 模型解釋性分析 (SHAP, LIME)
- [ ] 部署為 REST API (FastAPI/Flask)

## 評估指標

由於數據不平衡，我們關注以下指標：
- **精確度-召回率曲線** (Precision-Recall Curve)
- **AUC-PR** (Area Under Precision-Recall Curve)
- **F1-Score** (精確率與召回率的調和平均)
- **混淆矩陣** (Confusion Matrix)
- **ROC-AUC** (Receiver Operating Characteristic)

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

# 安裝依賴
pip install -r requirements.txt
```

### 運行數據生成
```python
# 在 Jupyter Notebook 中運行
jupyter notebook 01_data_generation.ipynb
```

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

## 致謝

- Kaggle 社區提供的數據集和解決方案
- Scikit-learn 和 Python 數據科學生態系統
- 所有開源貢獻者