"""
模型配置模塊

定義 Phase 3 模型訓練的配置參數和模型選擇邏輯。
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
import warnings


@dataclass
class ModelConfig:
    """
    模型訓練配置
    
    參數:
    ----------
    model_type : str
        模型類型，可選值: 'rf' (RandomForest), 'lgbm' (LightGBM), 'xgb' (XGBoost)
    seed : int
        隨機種子
    test_size : float
        測試集比例 (0.0-1.0)
    cv_folds : int
        交叉驗證折數
    n_jobs : int
        並行工作數 (-1 表示使用所有核心)
    output_dir : str
        輸出目錄路徑
    run_id : str
        運行標識符，用於區分不同實驗
    """
    
    model_type: str = 'rf'
    seed: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    n_jobs: int = -1
    output_dir: str = 'artifacts/phase3'
    run_id: str = 'default_run'
    
    # 模型特定參數
    rf_params: Dict[str, Any] = None
    lgbm_params: Dict[str, Any] = None
    xgb_params: Dict[str, Any] = None
    
    def __post_init__(self):
        """初始化後處理，設置默認參數"""
        if self.rf_params is None:
            self.rf_params = {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'max_features': 'sqrt',
                'bootstrap': True,
                'class_weight': 'balanced',
                'random_state': self.seed,
                'n_jobs': self.n_jobs
            }
        
        if self.lgbm_params is None:
            self.lgbm_params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'num_leaves': 31,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'reg_alpha': 0.0,
                'reg_lambda': 0.0,
                'random_state': self.seed,
                'n_jobs': self.n_jobs,
                'verbose': -1
            }
        
        if self.xgb_params is None:
            self.xgb_params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'reg_alpha': 0.0,
                'reg_lambda': 1.0,
                'random_state': self.seed,
                'n_jobs': self.n_jobs,
                'verbosity': 0
            }
    
    def get_model_params(self) -> Dict[str, Any]:
        """
        獲取當前模型類型的參數
        
        返回:
        ----------
        Dict[str, Any]
            模型參數字典
        """
        if self.model_type == 'rf':
            return self.rf_params
        elif self.model_type == 'lgbm':
            return self.lgbm_params
        elif self.model_type == 'xgb':
            return self.xgb_params
        else:
            raise ValueError(f"不支持的模型類型: {self.model_type}")
    
    def to_dict(self) -> Dict[str, Any]:
        """
        將配置轉換為字典
        
        返回:
        ----------
        Dict[str, Any]
            配置字典
        """
        return asdict(self)
    
    def save(self, filepath: str):
        """
        保存配置到 JSON 文件
        
        參數:
        ----------
        filepath : str
            文件路徑
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, filepath: str) -> 'ModelConfig':
        """
        從 JSON 文件加載配置
        
        參數:
        ----------
        filepath : str
            文件路徑
            
        返回:
        ----------
        ModelConfig
            加載的配置對象
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 創建配置對象
        config = cls()
        
        # 更新配置屬性
        for key, value in data.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        return config
    
    def get_output_paths(self) -> Dict[str, str]:
        """
        獲取標準化的輸出文件路徑
        
        返回:
        ----------
        Dict[str, str]
            輸出文件路徑字典
        """
        base_dir = os.path.join(self.output_dir, self.run_id)
        os.makedirs(base_dir, exist_ok=True)
        os.makedirs(os.path.join(base_dir, 'plots'), exist_ok=True)
        
        return {
            'config': os.path.join(base_dir, 'config.json'),
            'model': os.path.join(base_dir, 'model.joblib'),
            'metrics': os.path.join(base_dir, 'metrics.json'),
            'threshold_report': os.path.join(base_dir, 'threshold_report.json'),
            'plots_dir': os.path.join(base_dir, 'plots'),
            'logs': os.path.join(base_dir, 'logs.txt')
        }


def check_model_availability(model_type: str) -> bool:
    """
    檢查模型庫是否可用
    
    參數:
    ----------
    model_type : str
        模型類型: 'rf', 'lgbm', 'xgb'
        
    返回:
    ----------
    bool
        是否可用
    """
    if model_type == 'rf':
        # RandomForest 依賴 sklearn，應該總是可用
        try:
            from sklearn.ensemble import RandomForestClassifier
            return True
        except ImportError:
            return False
    
    elif model_type == 'lgbm':
        # 檢查 LightGBM
        try:
            import lightgbm
            return True
        except ImportError:
            warnings.warn("LightGBM 未安裝，將跳過 LightGBM 模型。使用 'pip install lightgbm' 安裝。")
            return False
    
    elif model_type == 'xgb':
        # 檢查 XGBoost
        try:
            import xgboost
            return True
        except ImportError:
            warnings.warn("XGBoost 未安裝，將跳過 XGBoost 模型。使用 'pip install xgboost' 安裝。")
            return False
    
    else:
        raise ValueError(f"不支持的模型類型: {model_type}")