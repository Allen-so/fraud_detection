"""
模型訓練器模塊

提供模型訓練、驗證和保存功能。
"""

import numpy as np
import pandas as pd
import os
import json
import warnings
import joblib
from typing import Dict, Any, Tuple, Optional
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from .config import ModelConfig, check_model_availability


class ModelTrainer:
    """
    模型訓練器
    
    負責加載數據、訓練模型、評估性能並保存結果。
    """
    
    def __init__(self, config: ModelConfig):
        """
        初始化訓練器
        
        參數:
        ----------
        config : ModelConfig
            模型配置
        """
        self.config = config
        self.model = None
        self.feature_names = None
        self.train_history = {}
        self.output_paths = config.get_output_paths()
        
        # 檢查模型可用性
        if not check_model_availability(config.model_type):
            if config.model_type == 'rf':
                raise ImportError("RandomForest 不可用，請確保 scikit-learn 已安裝")
            else:
                raise ImportError(f"{config.model_type.upper()} 不可用，將使用 RandomForest 替代")
    
    def load_data(self, data_source: str = 'raw', sample_n: Optional[int] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        加載數據
        
        參數:
        ----------
        data_source : str
            數據源類型: 'raw' (原始數據) 或 'phase2_features' (Phase 2 特徵)
        sample_n : Optional[int]
            抽樣行數（用於 smoke 測試或大數據集）
            
        返回:
        ----------
        Tuple[pd.DataFrame, pd.Series]
            特徵數據和目標變量
        """
        print(f"加載數據: {data_source}")
        
        if data_source == 'raw':
            # 加載原始數據
            data_path = 'data/raw/fraud_data.csv'
            if not os.path.exists(data_path):
                raise FileNotFoundError(f"原始數據文件不存在: {data_path}")
            
            df = pd.read_csv(data_path)
            
            # 檢查必要的列
            if 'Class' not in df.columns:
                raise ValueError("數據文件缺少 'Class' 列")
            
            # 抽樣（如果指定）
            if sample_n is not None and len(df) > sample_n:
                print(f"  抽樣前 {sample_n} 行數據")
                df = df.head(sample_n).copy()
            
            # 分離特徵和目標
            X = df.drop('Class', axis=1)
            y = df['Class']
            
        elif data_source == 'phase2_features':
            # 加載 Phase 2 特徵數據
            data_path = 'data/processed/features.csv'
            if not os.path.exists(data_path):
                raise FileNotFoundError(f"Phase 2 特徵文件不存在: {data_path}")
            
            df = pd.read_csv(data_path)
            
            # 檢查必要的列
            if 'Class' not in df.columns:
                raise ValueError("特徵文件缺少 'Class' 列")
            
            # 抽樣（如果指定）
            if sample_n is not None and len(df) > sample_n:
                print(f"  抽樣前 {sample_n} 行數據")
                df = df.head(sample_n).copy()
            
            # 分離特徵和目標
            X = df.drop('Class', axis=1)
            y = df['Class']
            
        else:
            raise ValueError(f"不支持的數據源類型: {data_source}")
        
        print(f"  數據形狀: {X.shape}")
        print(f"  特徵數量: {X.shape[1]}")
        print(f"  目標變量分佈: {y.value_counts().to_dict()}")
        print(f"  欺詐比例: {100 * y.mean():.4f}%")
        
        self.feature_names = X.columns.tolist()
        return X, y
    
    def create_model(self):
        """
        創建模型實例
        
        根據配置創建相應的模型。
        """
        model_type = self.config.model_type
        params = self.config.get_model_params()
        
        print(f"創建模型: {model_type}")
        
        if model_type == 'rf':
            from sklearn.ensemble import RandomForestClassifier
            self.model = RandomForestClassifier(**params)
            print(f"  使用 RandomForestClassifier")
            
        elif model_type == 'lgbm':
            if check_model_availability('lgbm'):
                import lightgbm as lgb
                self.model = lgb.LGBMClassifier(**params)
                print(f"  使用 LightGBMClassifier")
            else:
                print(f"  ⚠️ LightGBM 不可用，使用 RandomForest 替代")
                from sklearn.ensemble import RandomForestClassifier
                self.model = RandomForestClassifier(**self.config.rf_params)
                self.config.model_type = 'rf'  # 更新配置
                
        elif model_type == 'xgb':
            if check_model_availability('xgb'):
                import xgboost as xgb
                self.model = xgb.XGBClassifier(**params)
                print(f"  使用 XGBoostClassifier")
            else:
                print(f"  ⚠️ XGBoost 不可用，使用 RandomForest 替代")
                from sklearn.ensemble import RandomForestClassifier
                self.model = RandomForestClassifier(**self.config.rf_params)
                self.config.model_type = 'rf'  # 更新配置
                
        else:
            raise ValueError(f"不支持的模型類型: {model_type}")
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        訓練模型
        
        參數:
        ----------
        X : pd.DataFrame
            特徵數據
        y : pd.Series
            目標變量
            
        返回:
        ----------
        Dict[str, Any]
            訓練結果
        """
        print("\n開始訓練模型...")
        
        # 創建模型（如果尚未創建）
        if self.model is None:
            self.create_model()
        
        # 分割數據
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.config.test_size,
            random_state=self.config.seed,
            stratify=y
        )
        
        print(f"  訓練集: {X_train.shape[0]} 樣本")
        print(f"  測試集: {X_test.shape[0]} 樣本")
        
        # 訓練模型
        print(f"  訓練 {self.config.model_type.upper()} 模型...")
        self.model.fit(X_train, y_train)
        
        # 交叉驗證
        print(f"  進行 {self.config.cv_folds} 折交叉驗證...")
        cv_scores = cross_val_score(
            self.model, X_train, y_train,
            cv=self.config.cv_folds,
            scoring='roc_auc',
            n_jobs=self.config.n_jobs
        )
        
        # 預測
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # 計算指標
        train_result = self._compute_metrics(y_test, y_pred, y_pred_proba, cv_scores)
        
        # 保存訓練歷史
        self.train_history = {
            'train_shape': X_train.shape,
            'test_shape': X_test.shape,
            'cv_scores': cv_scores.tolist(),
            'cv_mean': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std()),
            **train_result
        }
        
        print(f"\n訓練完成:")
        print(f"  交叉驗證 AUC: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
        print(f"  測試集 AUC: {train_result['auc']:.4f}")
        print(f"  測試集準確率: {train_result['accuracy']:.4f}")
        
        return self.train_history
    
    def _compute_metrics(self, y_true, y_pred, y_pred_proba, cv_scores) -> Dict[str, Any]:
        """
        計算模型性能指標
        
        參數:
        ----------
        y_true : array-like
            真實標籤
        y_pred : array-like
            預測標籤
        y_pred_proba : array-like
            預測概率
        cv_scores : array-like
            交叉驗證分數
            
        返回:
        ----------
        Dict[str, Any]
            指標字典
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        # 基本指標
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        auc = roc_auc_score(y_true, y_pred_proba)
        
        # 混淆矩陣
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # 額外指標
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'auc': float(auc),
            'specificity': float(specificity),
            'npv': float(npv),
            'confusion_matrix': cm.tolist(),
            'true_negative': int(tn),
            'false_positive': int(fp),
            'false_negative': int(fn),
            'true_positive': int(tp)
        }
    
    def save_results(self):
        """
        保存訓練結果
        
        保存模型、配置、指標和訓練歷史。
        """
        print(f"\n保存結果到: {self.output_paths['config']}")
        
        # 保存配置
        self.config.save(self.output_paths['config'])
        
        # 保存模型
        joblib.dump(self.model, self.output_paths['model'])
        
        # 保存指標
        metrics_data = {
            'model_type': self.config.model_type,
            'run_id': self.config.run_id,
            'timestamp': datetime.now().isoformat(),
            'metrics': self.train_history,
            'feature_count': len(self.feature_names) if self.feature_names else 0,
            'feature_names': self.feature_names
        }
        
        with open(self.output_paths['metrics'], 'w', encoding='utf-8') as f:
            json.dump(metrics_data, f, indent=2, ensure_ascii=False)
        
        # 創建空的閾值報告文件（由評估模塊填充）
        threshold_report = {
            'model_type': self.config.model_type,
            'run_id': self.config.run_id,
            'timestamp': datetime.now().isoformat(),
            'optimal_threshold': 0.5,
            'threshold_analysis': []
        }
        
        with open(self.output_paths['threshold_report'], 'w', encoding='utf-8') as f:
            json.dump(threshold_report, f, indent=2, ensure_ascii=False)
        
        # 保存訓練日誌
        log_content = f"""Phase 3 模型訓練日誌
運行ID: {self.config.run_id}
模型類型: {self.config.model_type}
時間戳: {datetime.now().isoformat()}

配置:
{json.dumps(self.config.to_dict(), indent=2, ensure_ascii=False)}

訓練結果:
交叉驗證 AUC: {self.train_history.get('cv_mean', 0):.4f} (±{self.train_history.get('cv_std', 0):.4f})
測試集 AUC: {self.train_history.get('auc', 0):.4f}
測試集準確率: {self.train_history.get('accuracy', 0):.4f}
測試集 F1 分數: {self.train_history.get('f1_score', 0):.4f}

特徵數量: {len(self.feature_names) if self.feature_names else 0}
"""
        
        with open(self.output_paths['logs'], 'w', encoding='utf-8') as f:
            f.write(log_content)
        
        print(f"  配置已保存: {self.output_paths['config']}")
        print(f"  模型已保存: {self.output_paths['model']}")
        print(f"  指標已保存: {self.output_paths['metrics']}")
        print(f"  閾值報告已保存: {self.output_paths['threshold_report']}")
        print(f"  日誌已保存: {self.output_paths['logs']}")
    
    def run(self, data_source: str = 'raw', sample_n: Optional[int] = None) -> Dict[str, Any]:
        """
        運行完整的訓練流程
        
        參數:
        ----------
        data_source : str
            數據源類型
        sample_n : Optional[int]
            抽樣行數
            
        返回:
        ----------
        Dict[str, Any]
            訓練結果
        """
        try:
            # 加載數據
            X, y = self.load_data(data_source, sample_n)
            
            # 創建並訓練模型
            self.create_model()
            train_result = self.train(X, y)
            
            # 保存結果
            self.save_results()
            
            return {
                'success': True,
                'run_id': self.config.run_id,
                'model_type': self.config.model_type,
                'output_paths': self.output_paths,
                'metrics': train_result,
                'feature_count': len(self.feature_names) if self.feature_names else 0
            }
            
        except Exception as e:
            error_msg = f"訓練過程中發生錯誤: {str(e)}"
            print(f"\n❌ {error_msg}")
            
            return {
                'success': False,
                'error': error_msg,
                'run_id': self.config.run_id,
                'model_type': self.config.model_type
            }