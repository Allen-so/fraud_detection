#!/usr/bin/env python3
"""
Phase 3 artifacts 驗收檢查腳本

檢查 Phase 3 生成的 artifacts 是否符合要求：
1. 必須文件存在性檢查
2. 核心指標讀取和顯示
3. 文件完整性驗證
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime


def find_latest_run_dir(artifacts_dir='artifacts/phase3'):
    """
    查找最新的 Phase 3 run 目錄
    
    參數:
    ----------
    artifacts_dir : str
        artifacts 目錄路徑
    
    返回:
    ----------
    str or None
        最新的 run 目錄路徑，如果沒有找到則返回 None
    """
    if not os.path.exists(artifacts_dir):
        print(f"❌ artifacts 目錄不存在: {artifacts_dir}")
        return None
    
    # 查找所有 run_ 開頭的目錄
    run_dirs = []
    for item in os.listdir(artifacts_dir):
        item_path = os.path.join(artifacts_dir, item)
        if os.path.isdir(item_path) and item.startswith('run_'):
            run_dirs.append(item_path)
    
    if not run_dirs:
        print(f"❌ 在 {artifacts_dir} 中沒有找到 run 目錄")
        return None
    
    # 按修改時間排序，取最新的
    latest_dir = max(run_dirs, key=os.path.getmtime)
    return latest_dir


def check_required_files(run_dir):
    """
    檢查必須文件是否存在
    
    參數:
    ----------
    run_dir : str
        run 目錄路徑
    
    返回:
    ----------
    tuple (bool, dict)
        (是否所有文件都存在, 文件狀態字典)
    """
    required_files = {
        'config.json': '配置文件',
        'metrics.json': '評估指標文件',
        'model.joblib': '模型文件',
        'threshold_report.json': '閾值報告文件'
    }
    
    file_status = {}
    all_exist = True
    
    print(f"🔍 檢查必須文件 (目錄: {run_dir})")
    print("-" * 60)
    
    for filename, description in required_files.items():
        filepath = os.path.join(run_dir, filename)
        exists = os.path.exists(filepath)
        
        if exists:
            file_size = os.path.getsize(filepath)
            status = f"✅ {description}: {filename} ({file_size:,} 字節)"
        else:
            status = f"❌ {description}: {filename} (文件不存在)"
            all_exist = False
        
        file_status[filename] = {
            'exists': exists,
            'path': filepath,
            'description': description,
            'status': status
        }
        
        print(f"  {status}")
    
    print("-" * 60)
    return all_exist, file_status


def validate_metrics_structure(metrics):
    """
    驗證 metrics 結構是否符合要求
    
    參數:
    ----------
    metrics : dict
        metrics.json 內容
    
    返回:
    ----------
    tuple (bool, list)
        (是否驗證通過, 錯誤信息列表)
    """
    errors = []
    
    # 檢查必要頂層鍵
    required_top_keys = ['roc_auc', 'pr_auc', 'default_threshold_0.5', 'best_f1_threshold']
    for key in required_top_keys:
        if key not in metrics:
            errors.append(f"缺少必要頂層鍵: {key}")
    
    # 檢查 default_threshold_0.5 結構
    if 'default_threshold_0.5' in metrics:
        default_metrics = metrics['default_threshold_0.5']
        required_default_keys = ['accuracy', 'precision', 'recall', 'f1_score', 'confusion_matrix']
        for key in required_default_keys:
            if key not in default_metrics:
                errors.append(f"default_threshold_0.5 缺少必要鍵: {key}")
        
        # 檢查混淆矩陣格式
        if 'confusion_matrix' in default_metrics:
            cm = default_metrics['confusion_matrix']
            if not (isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2):
                errors.append("default_threshold_0.5.confusion_matrix 格式不正確")
    
    # 檢查 best_f1_threshold 結構
    if 'best_f1_threshold' in metrics:
        best_info = metrics['best_f1_threshold']
        if 'threshold' not in best_info:
            errors.append("best_f1_threshold 缺少 'threshold' 鍵")
        if 'metrics' not in best_info:
            errors.append("best_f1_threshold 缺少 'metrics' 鍵")
        else:
            best_metrics = best_info['metrics']
            required_best_keys = ['accuracy', 'precision', 'recall', 'f1_score', 'confusion_matrix']
            for key in required_best_keys:
                if key not in best_metrics:
                    errors.append(f"best_f1_threshold.metrics 缺少必要鍵: {key}")
            
            # 檢查混淆矩陣格式
            if 'confusion_matrix' in best_metrics:
                cm = best_metrics['confusion_matrix']
                if not (isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2):
                    errors.append("best_f1_threshold.metrics.confusion_matrix 格式不正確")
    
    return len(errors) == 0, errors


def read_and_display_metrics(metrics_path):
    """
    讀取並顯示核心指標
    
    參數:
    ----------
    metrics_path : str
        metrics.json 文件路徑
    
    返回:
    ----------
    bool
        是否成功讀取和顯示指標
    """
    if not os.path.exists(metrics_path):
        print(f"❌ 指標文件不存在: {metrics_path}")
        return False
    
    try:
        with open(metrics_path, 'r', encoding='utf-8') as f:
            metrics = json.load(f)
        
        # 驗證 metrics 結構
        is_valid, errors = validate_metrics_structure(metrics)
        if not is_valid:
            print(f"❌ metrics.json 結構驗證失敗:")
            for error in errors:
                print(f"   - {error}")
            return False
        
        print(f"📊 核心評估指標 (文件: {metrics_path})")
        print("-" * 60)
        
        # 顯示 ROC-AUC 和 PR-AUC（頂層指標）
        if 'roc_auc' in metrics:
            print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        if 'pr_auc' in metrics:
            print(f"  PR-AUC: {metrics['pr_auc']:.4f}")
        
        # 顯示默認閾值 (0.5) 的指標
        if 'default_threshold_0.5' in metrics:
            default_metrics = metrics['default_threshold_0.5']
            print(f"\n  📈 默認閾值 (0.5) 指標:")
            print(f"     準確率: {default_metrics.get('accuracy', 'N/A'):.4f}")
            print(f"     精確率: {default_metrics.get('precision', 'N/A'):.4f}")
            print(f"     召回率: {default_metrics.get('recall', 'N/A'):.4f}")
            print(f"     F1 分數: {default_metrics.get('f1_score', 'N/A'):.4f}")
            
            # 顯示混淆矩陣
            if 'confusion_matrix' in default_metrics:
                cm = default_metrics['confusion_matrix']
                if isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2:
                    print(f"     混淆矩陣: TP={cm[1][1]}, TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}")
        
        # 顯示最佳 F1 閾值的指標
        if 'best_f1_threshold' in metrics:
            best_info = metrics['best_f1_threshold']
            best_threshold = best_info.get('threshold', 'N/A')
            best_metrics = best_info.get('metrics', {})
            
            print(f"\n  🎯 最佳 F1 閾值指標:")
            print(f"     最佳閾值: {best_threshold:.4f}")
            print(f"     準確率: {best_metrics.get('accuracy', 'N/A'):.4f}")
            print(f"     精確率: {best_metrics.get('precision', 'N/A'):.4f}")
            print(f"     召回率: {best_metrics.get('recall', 'N/A'):.4f}")
            print(f"     F1 分數: {best_metrics.get('f1_score', 'N/A'):.4f}")
            
            # 顯示混淆矩陣
            if 'confusion_matrix' in best_metrics:
                cm = best_metrics['confusion_matrix']
                if isinstance(cm, list) and len(cm) == 2 and len(cm[0]) == 2:
                    print(f"     混淆矩陣: TP={cm[1][1]}, TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}")
        
        print("-" * 60)
        return True
        
    except json.JSONDecodeError as e:
        print(f"❌ metrics.json JSON 解析失敗: {str(e)}")
        return False
    except Exception as e:
        print(f"❌ 讀取指標文件失敗: {str(e)}")
        return False


def read_config_info(config_path):
    """
    讀取配置信息
    
    參數:
    ----------
    config_path : str
        config.json 文件路徑
    
    返回:
    ----------
    bool
        是否成功讀取配置
    """
    if not os.path.exists(config_path):
        print(f"❌ 配置文件不存在: {config_path}")
        return False
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        print(f"⚙️  運行配置信息")
        print("-" * 60)
        
        # 顯示關鍵配置
        key_configs = [
            ('data_mode', '數據模式'),
            ('model_name', '模型名稱'),
            ('seed', '隨機種子'),
            ('sample_n', '抽樣大小'),
            ('test_size', '測試集比例'),
            ('smoke_mode', 'Smoke 模式'),
            ('run_id', 'Run ID'),
            ('timestamp', '時間戳'),
            ('git_commit_hash', 'Git Commit Hash'),
            ('feature_columns', '特徵列')
        ]
        
        # 檢查 feature_columns 是否存在
        if 'feature_columns' in config:
            feature_cols = config['feature_columns']
            if isinstance(feature_cols, list):
                print(f"  特徵列數量: {len(feature_cols)}")
                if len(feature_cols) > 0:
                    print(f"  前5個特徵列: {feature_cols[:5]}")
                    if len(feature_cols) > 5:
                        print(f"  ... 和 {len(feature_cols) - 5} 個更多")
            else:
                print(f"  ⚠️  警告: feature_columns 不是列表類型: {type(feature_cols)}")
        else:
            print(f"  ⚠️  警告: config.json 缺少 feature_columns 欄位 (舊版本)")
        
        for config_key, config_name in key_configs:
            if config_key in config and config_key != 'feature_columns':  # feature_columns 已經處理過了
                value = config[config_key]
                print(f"  {config_name}: {value}")
        
        print("-" * 60)
        return True
        
    except Exception as e:
        print(f"❌ 讀取配置文件失敗: {str(e)}")
        return False


def check_model_file(model_path):
    """
    檢查模型文件
    
    參數:
    ----------
    model_path : str
        model.joblib 文件路徑
    
    返回:
    ----------
    bool
        模型文件是否有效
    """
    if not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return False
    
    try:
        file_size = os.path.getsize(model_path)
        print(f"🤖 模型文件檢查")
        print("-" * 60)
        print(f"  文件路徑: {model_path}")
        print(f"  文件大小: {file_size:,} 字節")
        
        # 檢查文件大小是否合理
        if file_size < 1024:  # 小於 1KB
            print(f"  ⚠️  警告：模型文件過小，可能未正確保存")
            return False
        elif file_size > 100 * 1024 * 1024:  # 大於 100MB
            print(f"  ⚠️  警告：模型文件過大 ({file_size:,} 字節)")
        
        print(f"  ✅ 模型文件大小正常")
        print("-" * 60)
        return True
        
    except Exception as e:
        print(f"❌ 檢查模型文件失敗: {str(e)}")
        return False


def main():
    """主函數"""
    parser = argparse.ArgumentParser(
        description='檢查 Phase 3 artifacts',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  # 檢查最新的 Phase 3 run
  python check_phase3_artifacts.py
  
  # 檢查指定的 run 目錄
  python check_phase3_artifacts.py --run-dir artifacts/phase3/run_20260202_123456
  
  # 檢查並顯示詳細信息
  python check_phase3_artifacts.py --verbose
  
  # 只檢查文件存在性
  python check_phase3_artifacts.py --check-files-only
        """
    )
    
    parser.add_argument(
        '--run-dir',
        type=str,
        default=None,
        help='指定要檢查的 run 目錄路徑'
    )
    
    parser.add_argument(
        '--artifacts-dir',
        type=str,
        default='artifacts/phase3',
        help='artifacts 目錄路徑 (默認: artifacts/phase3)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='顯示詳細信息'
    )
    
    parser.add_argument(
        '--check-files-only',
        action='store_true',
        help='只檢查文件存在性，不讀取內容'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Phase 3 Artifacts 驗收檢查")
    print("=" * 70)
    
    # 確定要檢查的 run 目錄
    if args.run_dir:
        run_dir = args.run_dir
        if not os.path.exists(run_dir):
            print(f"❌ 指定的 run 目錄不存在: {run_dir}")
            sys.exit(1)
        print(f"📁 檢查指定目錄: {run_dir}")
    else:
        print(f"🔍 查找最新 run 目錄...")
        run_dir = find_latest_run_dir(args.artifacts_dir)
        if not run_dir:
            print(f"❌ 未找到可檢查的 run 目錄")
            sys.exit(1)
        print(f"📁 找到最新目錄: {run_dir}")
    
    # 檢查必須文件
    all_files_exist, file_status = check_required_files(run_dir)
    
    if not all_files_exist:
        print(f"\n❌ 錯誤：缺少必須文件")
        missing_files = [f for f, status in file_status.items() if not status['exists']]
        print(f"   缺少的文件: {', '.join(missing_files)}")
        sys.exit(1)
    
    print(f"\n✅ 所有必須文件都存在")
    
    if args.check_files_only:
        print(f"\n📋 文件存在性檢查完成")
        sys.exit(0)
    
    # 讀取並驗證配置信息
    config_path = os.path.join(run_dir, 'config.json')
    if not read_config_info(config_path):
        print(f"❌ 錯誤：讀取配置信息失敗")
        sys.exit(1)
    
    # 讀取並驗證指標
    metrics_path = os.path.join(run_dir, 'metrics.json')
    if not read_and_display_metrics(metrics_path):
        print(f"❌ 錯誤：讀取評估指標失敗")
        sys.exit(1)
    
    # 檢查模型文件
    model_path = os.path.join(run_dir, 'model.joblib')
    if not check_model_file(model_path):
        print(f"❌ 錯誤：模型文件檢查失敗")
        sys.exit(1)
    
    # 檢查閾值報告文件
    threshold_path = os.path.join(run_dir, 'threshold_report.json')
    if os.path.exists(threshold_path):
        try:
            with open(threshold_path, 'r', encoding='utf-8') as f:
                threshold_report = json.load(f)
            
            # 基本驗證閾值報告
            required_threshold_keys = ['threshold_analysis', 'optimal_thresholds', 'statistics', 'recommendation']
            for key in required_threshold_keys:
                if key not in threshold_report:
                    print(f"❌ 錯誤：threshold_report.json 缺少必要鍵: {key}")
                    sys.exit(1)
            
            if 'optimal_thresholds' in threshold_report:
                optimal = threshold_report['optimal_thresholds']
                if 'f1_score' not in optimal:
                    print(f"❌ 錯誤：threshold_report.json 缺少 optimal_thresholds.f1_score")
                    sys.exit(1)
            
            print(f"✅ 閾值報告文件驗證通過")
            
            if 'optimal_thresholds' in threshold_report:
                optimal = threshold_report['optimal_thresholds']
                if 'f1_score' in optimal:
                    best = optimal['f1_score']
                    print(f"🎯 最佳閾值: {best.get('threshold', 'N/A'):.4f}")
                    print(f"   最佳 F1: {best.get('f1_score', 'N/A'):.4f}")
                    print(f"   最佳 Precision: {best.get('precision', 'N/A'):.4f}")
                    print(f"   最佳 Recall: {best.get('recall', 'N/A'):.4f}")
        except json.JSONDecodeError as e:
            print(f"❌ 錯誤：threshold_report.json JSON 解析失敗: {str(e)}")
            sys.exit(1)
        except Exception as e:
            print(f"❌ 錯誤：讀取閾值報告失敗: {str(e)}")
            sys.exit(1)
    else:
        print(f"❌ 錯誤：閾值報告文件不存在")
        sys.exit(1)
    
    # 顯示摘要
    print(f"\n📋 檢查摘要")
    print("-" * 60)
    print(f"  Run 目錄: {run_dir}")
    print(f"  檢查時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  文件數量: {len(file_status)} 個必須文件")
    print(f"  檢查結果: ✅ 通過")
    
    if args.verbose:
        # 顯示目錄內容
        print(f"\n📁 目錄內容:")
        print("-" * 60)
        for item in sorted(os.listdir(run_dir)):
            item_path = os.path.join(run_dir, item)
            if os.path.isfile(item_path):
                file_size = os.path.getsize(item_path)
                print(f"  {item} ({file_size:,} 字節)")
    
    print("\n" + "=" * 70)
    print("✅ Phase 3 Artifacts 驗收檢查完成")
    print("=" * 70)


if __name__ == '__main__':
    main()