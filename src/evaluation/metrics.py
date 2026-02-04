"""
模型評估指標模塊

提供模型性能評估和指標計算功能。
"""

import numpy as np
import pandas as pd
import json
import os
from typing import Dict, Any, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)


class ModelEvaluator:
    """
    模型評估器
    
    負責計算和報告模型性能指標。
    """
    
    def __init__(self, model=None, feature_names=None):
        """
        初始化評估器
        
        Args:
            model: 訓練好的模型
            feature_names: 特徵名稱列表
        """
        self.model = model
        self.feature_names = feature_names
        self.evaluation_results = {}
    
    def evaluate(
        self, 
        X_test: pd.DataFrame, 
        y_test: pd.Series,
        y_pred: Optional[np.ndarray] = None,
        y_pred_proba: Optional[np.ndarray] = None,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        評估模型性能
        
        Args:
            X_test: 測試特徵
            y_test: 測試標籤
            y_pred: 預測標籤 (可選，如果不提供則使用模型預測)
            y_pred_proba: 預測概率 (可選，如果不提供則使用模型預測)
            threshold: 分類閾值
            
        Returns:
            評估結果字典
        """
        # 檢查輸入
        if X_test is None or y_test is None:
            raise ValueError("X_test 和 y_test 不能為 None")
        
        # 如果沒有提供預測結果，使用模型進行預測
        if y_pred is None or y_pred_proba is None:
            if self.model is None:
                raise ValueError("沒有提供預測結果且模型為 None")
            
            # 獲取預測概率
            if hasattr(self.model, 'predict_proba'):
                y_pred_proba = self.model.predict_proba(X_test)[:, 1]
            else:
                # 對於不支持 predict_proba 的模型，使用 decision_function 或 predict
                if hasattr(self.model, 'decision_function'):
                    decision_scores = self.model.decision_function(X_test)
                    # 將決策分數轉換為概率 (sigmoid)
                    y_pred_proba = 1 / (1 + np.exp(-decision_scores))
                else:
                    y_pred_proba = self.model.predict(X_test)
            
            # 根據閾值生成預測標籤
            y_pred = (y_pred_proba >= threshold).astype(int)
        
        # 計算基本指標
        basic_metrics = self._compute_basic_metrics(y_test, y_pred, y_pred_proba)
        
        # 計算 ROC 曲線和 AUC
        roc_data = self._compute_roc_curve(y_test, y_pred_proba)
        
        # 計算 PR 曲線和 AUC
        pr_data = self._compute_pr_curve(y_test, y_pred_proba)
        
        # 混淆矩陣
        cm = confusion_matrix(y_test, y_pred)
        
        # 分類報告
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # 保存結果
        self.evaluation_results = {
            **basic_metrics,
            **roc_data,
            **pr_data,
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'threshold': threshold,
            'test_set_size': len(y_test),
            'fraud_rate': float(np.mean(y_test))
        }
        
        # 打印摘要
        self._print_summary()
        
        return self.evaluation_results
    
    def _compute_basic_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray
    ) -> Dict[str, float]:
        """計算基本評估指標"""
        metrics = {}
        
        # 基本分類指標
        metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
        metrics['precision'] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics['recall'] = float(recall_score(y_true, y_pred, zero_division=0))
        metrics['f1'] = float(f1_score(y_true, y_pred, zero_division=0))
        
        # AUC 指標
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_true, y_pred_proba))
        except Exception:
            metrics['roc_auc'] = 0.0
        
        return metrics
    
    def _compute_roc_curve(
        self, 
        y_true: np.ndarray, 
        y_pred_proba: np.ndarray
    ) -> Dict[str, Any]:
        """計算 ROC 曲線數據"""
        try:
            fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred_proba)
            return {
                'roc_curve': {
                    'fpr': fpr.tolist(),
                    'tpr': tpr.tolist(),
                    'thresholds': roc_thresholds.tolist()
                }
            }
        except Exception:
            return {
                'roc_curve': {
                    'fpr': [],
                    'tpr': [],
                    'thresholds': []
                }
            }
    
    def _compute_pr_curve(
        self, 
        y_true: np.ndarray, 
        y_pred_proba: np.ndarray
    ) -> Dict[str, Any]:
        """計算 Precision-Recall 曲線數據"""
        try:
            precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
            
            # 計算 PR-AUC (使用梯形積分)
            pr_auc = float(np.trapz(precision, recall))
            
            return {
                'pr_curve': {
                    'precision': precision.tolist(),
                    'recall': recall.tolist(),
                    'thresholds': pr_thresholds.tolist()
                },
                'pr_auc': pr_auc
            }
        except Exception:
            return {
                'pr_curve': {
                    'precision': [],
                    'recall': [],
                    'thresholds': []
                },
                'pr_auc': 0.0
            }
    
    def _print_summary(self):
        """打印評估結果摘要"""
        if not self.evaluation_results:
            return
        
        print("\n" + "=" * 60)
        print("模型評估結果摘要")
        print("=" * 60)
        
        print(f"準確率: {self.evaluation_results['accuracy']:.4f}")
        print(f"精確率: {self.evaluation_results['precision']:.4f}")
        print(f"召回率: {self.evaluation_results['recall']:.4f}")
        print(f"F1 分數: {self.evaluation_results['f1']:.4f}")
        print(f"ROC-AUC: {self.evaluation_results['roc_auc']:.4f}")
        print(f"PR-AUC: {self.evaluation_results.get('pr_auc', 0.0):.4f}")
        print(f"分類閾值: {self.evaluation_results['threshold']:.4f}")
        
        # 混淆矩陣
        cm = np.array(self.evaluation_results['confusion_matrix'])
        print("\n混淆矩陣:")
        print(f"真正例 (TP): {cm[1, 1]}")
        print(f"真負例 (TN): {cm[0, 0]}")
        print(f"假正例 (FP): {cm[0, 1]}")
        print(f"假負例 (FN): {cm[1, 0]}")
        
        print("=" * 60)
    
    def save_evaluation(self, output_dir: str, filename_prefix: str = "metrics"):
        """
        保存評估結果到文件
        
        Args:
            output_dir: 輸出目錄
            filename_prefix: 文件名前綴
        """
        if not self.evaluation_results:
            raise ValueError("沒有評估結果可保存，請先調用 evaluate()")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存 JSON 格式的評估結果
        json_path = os.path.join(output_dir, f"{filename_prefix}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.evaluation_results, f, ensure_ascii=False, indent=2)
        
        # 保存文本格式的摘要報告
        report_path = os.path.join(output_dir, f"{filename_prefix}_report.txt")
        self._save_summary_report(report_path)
        
        print(f"評估結果已保存:")
        print(f"  JSON: {json_path}")
        print(f"  Report: {report_path}")
    
    def _save_summary_report(self, report_path: str):
        """保存文本格式的評估摘要報告"""
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("模型評估報告\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("基本指標:\n")
            f.write(f"  準確率: {self.evaluation_results['accuracy']:.4f}\n")
            f.write(f"  精確率: {self.evaluation_results['precision']:.4f}\n")
            f.write(f"  召回率: {self.evaluation_results['recall']:.4f}\n")
            f.write(f"  F1 分數: {self.evaluation_results['f1']:.4f}\n")
            f.write(f"  ROC-AUC: {self.evaluation_results['roc_auc']:.4f}\n")
            f.write(f"  PR-AUC: {self.evaluation_results.get('pr_auc', 0.0):.4f}\n")
            f.write(f"  分類閾值: {self.evaluation_results['threshold']:.4f}\n\n")
            
            # 混淆矩陣
            cm = np.array(self.evaluation_results['confusion_matrix'])
            f.write("混淆矩陣:\n")
            f.write(f"  真正例 (TP): {cm[1, 1]}\n")
            f.write(f"  真負例 (TN): {cm[0, 0]}\n")
            f.write(f"  假正例 (FP): {cm[0, 1]}\n")
            f.write(f"  假負例 (FN): {cm[1, 0]}\n\n")
            
            # 數據分佈
            dist = {
                'class_0': int(self.evaluation_results['test_set_size'] * (1 - self.evaluation_results['fraud_rate'])),
                'class_1': int(self.evaluation_results['test_set_size'] * self.evaluation_results['fraud_rate']),
                'fraud_ratio': float(self.evaluation_results['fraud_rate'])
            }
            
            f.write("測試集統計:\n")
            f.write(f"  總樣本數: {self.evaluation_results['test_set_size']}\n")
            f.write(f"  正常交易: {dist['class_0']} ({100 * (1 - dist['fraud_ratio']):.2f}%)\n")
            f.write(f"  欺詐交易: {dist['class_1']} ({100 * dist['fraud_ratio']:.2f}%)\n\n")
            
            f.write("=" * 60 + "\n")
    
    def get_feature_importance(self, model=None) -> Optional[pd.DataFrame]:
        """
        獲取特徵重要性
        
        Args:
            model: 模型對象 (如果不提供，使用 self.model)
            
        Returns:
            特徵重要性 DataFrame 或 None
        """
        if model is None:
            model = self.model
        
        if model is None:
            return None
        
        # 嘗試獲取特徵重要性
        importance = None
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0]) if len(model.coef_.shape) > 1 else np.abs(model.coef_)
        
        if importance is None:
            return None
        
        # 構建 DataFrame
        if self.feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importance))]
        else:
            feature_names = self.feature_names
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
