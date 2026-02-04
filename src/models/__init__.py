"""
模型訓練與管理模塊

此模塊提供 Phase 3 模型訓練相關功能，包括：
- 模型定義與配置
- 模型訓練與驗證
- 模型保存與加載
"""

from .trainer import ModelTrainer
from .config import ModelConfig

__all__ = ['ModelTrainer', 'ModelConfig']