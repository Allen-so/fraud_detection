"""
閾值優化模塊

提供分類閾值優化功能，用於平衡精確率和召回率。
"""

import numpy as np
import pandas as pd
import json
from typing import Dict, Any, List, Tuple
from sklearn.metrics import precision_score, recall_score, f1_score


class ThresholdOptimizer:
    """
    閾值優化器
    
    用於優化分類閾值，平衡精確率和召回率。
    """
    
    def __init__(self, y_true: np.ndarray, y_pred_proba: np.ndarray):
        """
        初始化優化器
        
        參數:
        ----------
        y_true : np.ndarray
            真實標籤
        y_pred_proba : np.ndarray
            預測概率
        """
        self.y_true = y_true
        self.y_pred_proba = y_pred_proba
        self.thresholds = np.linspace(0.01, 0.99, 99)
        self.analysis_results = []
    
    def analyze_thresholds(self) -> List[Dict[str, Any]]:
        """
        分析不同閾值的性能
        
        返回:
        ----------
        List[Dict[str, Any]]
            閾值分析結果列表
        """
        print("分析不同分類閾值...")
        
        for threshold in self.thresholds:
            # 應用閾值
            y_pred = (self.y_pred_proba >= threshold).astype(int)
            
            # 計算指標
            precision = precision_score(self.y_true, y_pred, zero_division=0)
            recall = recall_score(self.y_true, y_pred, zero_division=0)
            f1 = f1_score(self.y_true, y_pred, zero_division=0)
            
            # 計算其他統計量
            positive_rate = y_pred.mean()
            true_positive = ((y_pred == 1) & (self.y_true == 1)).sum()
            false_positive = ((y_pred == 1) & (self.y_true == 0)).sum()
            false_negative = ((y_pred == 0) & (self.y_true == 1)).sum()
            true_negative = ((y_pred == 0) & (self.y_true == 0)).sum()
            
            result = {
                'threshold': float(threshold),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'positive_rate': float(positive_rate),
                'true_positive': int(true_positive),
                'false_positive': int(false_positive),
                'false_negative': int(false_negative),
                'true_negative': int(true_negative),
                'youden_j': float(recall - (false_positive / (false_positive + true_negative)) if (false_positive + true_negative) > 0 else 0)
            }
            
            self.analysis_results.append(result)
        
        return self.analysis_results
    
    def find_optimal_threshold(self, metric: str = 'f1_score', verbose: bool = True) -> Dict[str, Any]:
        """
        根據指定指標找到最優閾值
        
        參數:
        ----------
        metric : str
            優化指標，可選值: 'f1_score', 'youden_j', 'precision', 'recall'
        verbose : bool
            是否打印詳細信息
            
        返回:
        ----------
        Dict[str, Any]
            最優閾值結果
        """
        if not self.analysis_results:
            self.analyze_thresholds()
        
        # 根據指標排序
        if metric == 'f1_score':
            sorted_results = sorted(self.analysis_results, key=lambda x: x['f1_score'], reverse=True)
        elif metric == 'youden_j':
            sorted_results = sorted(self.analysis_results, key=lambda x: x['youden_j'], reverse=True)
        elif metric == 'precision':
            sorted_results = sorted(self.analysis_results, key=lambda x: x['precision'], reverse=True)
        elif metric == 'recall':
            sorted_results = sorted(self.analysis_results, key=lambda x: x['recall'], reverse=True)
        else:
            raise ValueError(f"不支持的指標: {metric}")
        
        optimal_result = sorted_results[0]
        
        if verbose:
            print(f"\n最優閾值分析 (根據 {metric}):")
            print(f"  最優閾值: {optimal_result['threshold']:.4f}")
            print(f"  精確率: {optimal_result['precision']:.4f}")
            print(f"  召回率: {optimal_result['recall']:.4f}")
            print(f"  F1 分數: {optimal_result['f1_score']:.4f}")
            print(f"  陽性預測率: {optimal_result['positive_rate']:.4f}")
        
        return optimal_result
    
    def find_balanced_threshold(self, min_precision: float = 0.8, min_recall: float = 0.8, verbose: bool = True) -> Dict[str, Any]:
        """
        找到平衡精確率和召回率的閾值
        
        參數:
        ----------
        min_precision : float
            最小精確率要求
        min_recall : float
            最小召回率要求
        verbose : bool
            是否打印詳細信息
            
        返回:
        ----------
        Dict[str, Any]
            平衡閾值結果
        """
        if not self.analysis_results:
            self.analyze_thresholds()
        
        # 過濾滿足最小要求的結果
        filtered_results = [
            r for r in self.analysis_results 
            if r['precision'] >= min_precision and r['recall'] >= min_recall
        ]
        
        if not filtered_results:
            if verbose:
                print(f"警告: 沒有閾值同時滿足精確率>={min_precision}和召回率>={min_recall}")
                print("將放寬條件尋找最接近的閾值...")
            
            # 計算距離分數
            for result in self.analysis_results:
                precision_dist = max(0, min_precision - result['precision'])
                recall_dist = max(0, min_recall - result['recall'])
                result['distance_score'] = precision_dist + recall_dist
            
            filtered_results = sorted(self.analysis_results, key=lambda x: x['distance_score'])
        
        # 選擇 F1 分數最高的
        optimal_result = max(filtered_results, key=lambda x: x['f1_score'])
        
        if verbose:
            print(f"\n平衡閾值分析 (精確率>={min_precision}, 召回率>={min_recall}):")
            print(f"  平衡閾值: {optimal_result['threshold']:.4f}")
            print(f"  精確率: {optimal_result['precision']:.4f}")
            print(f"  召回率: {optimal_result['recall']:.4f}")
            print(f"  F1 分數: {optimal_result['f1_score']:.4f}")
        
        return optimal_result
    
    def generate_threshold_report(self, verbose: bool = True) -> Dict[str, Any]:
        """
        生成閾值分析報告
        
        參數:
        ----------
        verbose : bool
            是否打印詳細信息
            
        返回:
        ----------
        Dict[str, Any]
            完整的閾值分析報告
        """
        if not self.analysis_results:
            self.analyze_thresholds()
        
        # 找到不同指標的最優閾值（不打印詳細信息）
        optimal_f1 = self.find_optimal_threshold('f1_score', verbose=verbose)
        optimal_youden = self.find_optimal_threshold('youden_j', verbose=False)
        optimal_precision = self.find_optimal_threshold('precision', verbose=False)
        optimal_recall = self.find_optimal_threshold('recall', verbose=False)
        balanced = self.find_balanced_threshold(0.8, 0.8, verbose=False)
        
        # 統計摘要
        f1_scores = [r['f1_score'] for r in self.analysis_results]
        precisions = [r['precision'] for r in self.analysis_results]
        recalls = [r['recall'] for r in self.analysis_results]
        
        report = {
            'threshold_analysis': self.analysis_results,
            'optimal_thresholds': {
                'f1_score': optimal_f1,
                'youden_j': optimal_youden,
                'precision': optimal_precision,
                'recall': optimal_recall,
                'balanced': balanced
            },
            'statistics': {
                'f1_score_range': [float(min(f1_scores)), float(max(f1_scores))],
                'precision_range': [float(min(precisions)), float(max(precisions))],
                'recall_range': [float(min(recalls)), float(max(recalls))],
                'recommended_threshold': optimal_f1['threshold']
            },
            'recommendation': self._generate_recommendation(optimal_f1, optimal_precision, optimal_recall, balanced)
        }
        
        return report
    
    def _generate_recommendation(self, optimal_f1: Dict, optimal_precision: Dict, 
                                optimal_recall: Dict, balanced: Dict) -> Dict[str, Any]:
        """
        生成閾值選擇建議
        
        參數:
        ----------
        optimal_f1 : Dict
            F1 最優結果
        optimal_precision : Dict
            精確率最優結果
        optimal_recall : Dict
            召回率最優結果
        balanced : Dict
            平衡結果
            
        返回:
        ----------
        Dict[str, Any]
            建議字典
        """
        recommendations = []
        
        # 根據業務需求提供建議
        if optimal_f1['precision'] > 0.9 and optimal_f1['recall'] > 0.7:
            recommendations.append({
                'scenario': '通用場景',
                'threshold': optimal_f1['threshold'],
                'reason': 'F1 分數最高，平衡精確率和召回率',
                'precision': optimal_f1['precision'],
                'recall': optimal_f1['recall']
            })
        
        if optimal_precision['precision'] > 0.95:
            recommendations.append({
                'scenario': '高精確率需求（減少誤報）',
                'threshold': optimal_precision['threshold'],
                'reason': '精確率最高，最小化誤報',
                'precision': optimal_precision['precision'],
                'recall': optimal_precision['recall']
            })
        
        if optimal_recall['recall'] > 0.95:
            recommendations.append({
                'scenario': '高召回率需求（減少漏報）',
                'threshold': optimal_recall['threshold'],
                'reason': '召回率最高，最小化漏報',
                'precision': optimal_recall['precision'],
                'recall': optimal_recall['recall']
            })
        
        if balanced['precision'] >= 0.8 and balanced['recall'] >= 0.8:
            recommendations.append({
                'scenario': '平衡需求',
                'threshold': balanced['threshold'],
                'reason': '精確率和召回率都達到 80% 以上',
                'precision': balanced['precision'],
                'recall': balanced['recall']
            })
        
        return {
            'recommendations': recommendations,
            'default_threshold': 0.5,
            'note': '根據具體業務需求選擇合適的閾值。欺詐檢測通常需要高召回率。'
        }
    
    def save_report(self, filepath: str):
        """
        保存閾值分析報告
        
        參數:
        ----------
        filepath : str
            文件路徑
        """
        report = self.generate_threshold_report()
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"閾值分析報告已保存至: {filepath}")
        
        # 保存簡要摘要
        summary_path = filepath.replace('.json', '_summary.txt')
        self._save_summary(summary_path, report)
    
    def _save_summary(self, filepath: str, report: Dict[str, Any]):
        """
        保存簡要摘要
        
        參數:
        ----------
        filepath : str
            文件路徑
        report : Dict[str, Any]
            完整報告
        """
        optimal = report['optimal_thresholds']['f1_score']
        stats = report['statistics']
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("閾值優化摘要報告\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("推薦閾值:\n")
            f.write(f"  最優閾值 (F1): {optimal['threshold']:.4f}\n")
            f.write(f"  精確率: {optimal['precision']:.4f}\n")
            f.write(f"  召回率: {optimal['recall']:.4f}\n")
            f.write(f"  F1 分數: {optimal['f1_score']:.4f}\n\n")
            
            f.write("指標範圍:\n")
            f.write(f"  F1 分數範圍: [{stats['f1_score_range'][0]:.4f}, {stats['f1_score_range'][1]:.4f}]\n")
            f.write(f"  精確率範圍: [{stats['precision_range'][0]:.4f}, {stats['precision_range'][1]:.4f}]\n")
            f.write(f"  召回率範圍: [{stats['recall_range'][0]:.4f}, {stats['recall_range'][1]:.4f}]\n\n")
            
            f.write("業務建議:\n")
            for i, rec in enumerate(report['recommendation']['recommendations'], 1):
                f.write(f"  {i}. {rec['scenario']}:\n")
                f.write(f"     閾值: {rec['threshold']:.4f}\n")
                f.write(f"     精確率: {rec['precision']:.4f}, 召回率: {rec['recall']:.4f}\n")
                f.write(f"     理由: {rec['reason']}\n\n")
            
            f.write("=" * 60 + "\n")