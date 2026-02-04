#!/usr/bin/env python3
"""
Phase 4 artifacts 驗收檢查腳本

檢查 Phase 4 生成的可解釋性 artifacts 是否符合要求：
1. 必須文件存在性檢查
2. 可解釋性 artifact 結構驗證
3. 特徵重要性數據驗證
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime


def find_latest_phase4_run_dir(artifacts_dir='artifacts/phase4'):
    """
    查找最新的 Phase 4 run 目錄
    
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
        print(f"❌ Phase 4 artifacts 目錄不存在: {artifacts_dir}")
        return None
    
    # 查找所有 run_ 開頭的目錄
    run_dirs = []
    for item in os.listdir(artifacts_dir):
        item_path = os.path.join(artifacts_dir, item)
        if os.path.isdir(item_path) and item.startswith('run_'):
            run_dirs.append(item_path)
    
    if not run_dirs:
        print(f"❌ 在 {artifacts_dir} 中沒有找到 Phase 4 run 目錄")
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
        'explainability.json': '可解釋性 artifact 文件',
    }
    
    file_status = {}
    all_exist = True
    
    print(f"🔍 檢查 Phase 4 必須文件 (目錄: {run_dir})")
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


def validate_explainability_structure(artifact):
    """
    驗證 explainability artifact 結構是否符合要求
    
    參數:
    ----------
    artifact : dict
        explainability.json 內容
    
    返回:
    ----------
    tuple (bool, list)
        (是否驗證通過, 錯誤信息列表)
    """
    errors = []
    
    # 檢查必要頂層鍵
    required_top_keys = ['generated_at', 'phase4_run_id', 'source_phase3_run_id', 'model_name', 'model_type', 'feature_importance']
    for key in required_top_keys:
        if key not in artifact:
            errors.append(f"缺少必要頂層鍵: {key}")
    
    # 檢查 feature_importance 結構
    if 'feature_importance' in artifact:
        feature_importance = artifact['feature_importance']
        
        # 檢查是否可用
        if 'available' not in feature_importance:
            errors.append("feature_importance 缺少 'available' 鍵")
        else:
            if feature_importance['available']:
                # 如果可用，檢查必要鍵
                required_fi_keys = ['importance_type', 'total_features', 'top_features', 'cumulative_importance']
                for key in required_fi_keys:
                    if key not in feature_importance:
                        errors.append(f"feature_importance 缺少必要鍵: {key}")
                
                # 檢查 top_features
                if 'top_features' in feature_importance:
                    top_features = feature_importance['top_features']
                    if not isinstance(top_features, list):
                        errors.append("feature_importance.top_features 不是列表")
                    else:
                        for i, item in enumerate(top_features):
                            if not isinstance(item, dict):
                                errors.append(f"feature_importance.top_features[{i}] 不是字典")
                            else:
                                if 'feature' not in item:
                                    errors.append(f"feature_importance.top_features[{i}] 缺少 'feature' 鍵")
                                if 'importance' not in item:
                                    errors.append(f"feature_importance.top_features[{i}] 缺少 'importance' 鍵")
            else:
                # 如果不可用，檢查是否有 message
                if 'message' not in feature_importance:
                    errors.append("feature_importance 不可用但缺少 'message' 鍵")
    
    return len(errors) == 0, errors


def read_and_display_explainability(artifact_path):
    """
    讀取並顯示可解釋性信息
    
    參數:
    ----------
    artifact_path : str
        explainability.json 文件路徑
    
    返回:
    ----------
    bool
        是否成功讀取和顯示信息
    """
    if not os.path.exists(artifact_path):
        print(f"❌ 可解釋性文件不存在: {artifact_path}")
        return False
    
    try:
        with open(artifact_path, 'r', encoding='utf-8') as f:
            artifact = json.load(f)
        
        # 驗證 artifact 結構
        is_valid, errors = validate_explainability_structure(artifact)
        if not is_valid:
            print(f"❌ explainability.json 結構驗證失敗:")
            for error in errors:
                print(f"   - {error}")
            return False
        
        print(f"📊 可解釋性信息 (文件: {artifact_path})")
        print("-" * 60)
        
        # 顯示基本信息
        print(f"  生成時間: {artifact.get('generated_at', 'unknown')}")
        print(f"  Phase 4 Run ID: {artifact.get('phase4_run_id', 'unknown')}")
        print(f"  Source Phase 3 Run ID: {artifact.get('source_phase3_run_id', 'unknown')}")
        print(f"  模型名稱: {artifact.get('model_name', 'unknown')}")
        print(f"  模型類型: {artifact.get('model_type', 'unknown')}")
        
        # 顯示配置摘要
        if 'config_summary' in artifact:
            config = artifact['config_summary']
            print(f"\n  ⚙️  配置摘要:")
            for key, value in config.items():
                if value is not None:
                    print(f"    {key}: {value}")
        
        # 顯示指標摘要
        if 'metrics_summary' in artifact:
            metrics = artifact['metrics_summary']
            print(f"\n  📈 指標摘要:")
            for key, value in metrics.items():
                if value is not None:
                    print(f"    {key}: {value}")
        
        # 顯示特徵重要性
        feature_importance = artifact.get('feature_importance', {})
        available = feature_importance.get('available', False)
        
        print(f"\n  🔍 特徵重要性:")
        if not available:
            print(f"    ❌ 不可用: {feature_importance.get('message', '未知原因')}")
        else:
            importance_type = feature_importance.get('importance_type', 'unknown')
            total_features = feature_importance.get('total_features', 0)
            top_n = feature_importance.get('top_n', 0)
            cumulative_importance = feature_importance.get('cumulative_importance', 0.0)
            
            print(f"    類型: {importance_type}")
            print(f"    總特徵數: {total_features}")
            print(f"    顯示前 {top_n} 個特徵")
            print(f"    累積重要性: {cumulative_importance:.4f}")
            
            # 顯示前10個重要特徵
            top_features = feature_importance.get('top_features', [])
            if top_features:
                print(f"\n    🏆 前10個重要特徵:")
                for i, item in enumerate(top_features[:10]):
                    feature = item.get('feature', 'unknown')
                    importance = item.get('importance', 0.0)
                    importance_raw = item.get('importance_raw')
                    
                    if importance_raw is not None:
                        print(f"      {i+1:2d}. {feature:15s} - 重要性: {importance:.6f} (原始: {importance_raw:.6f})")
                    else:
                        print(f"      {i+1:2d}. {feature:15s} - 重要性: {importance:.6f}")
        
        print("-" * 60)
        return True
        
    except json.JSONDecodeError as e:
        print(f"❌ explainability.json JSON 解析失敗: {str(e)}")
        return False
    except Exception as e:
        print(f"❌ 讀取可解釋性文件失敗: {str(e)}")
        return False


def check_artifact_consistency(artifact_path, phase3_run_dir=None):
    """
    檢查 Phase 4 artifact 與 Phase 3 artifacts 的一致性
    
    參數:
    ----------
    artifact_path : str
        explainability.json 文件路徑
    phase3_run_dir : str or None
        Phase 3 run 目錄路徑，如果為 None 則嘗試自動查找
    
    返回:
    ----------
    bool
        是否一致
    """
    if not os.path.exists(artifact_path):
        print(f"❌ 可解釋性文件不存在: {artifact_path}")
        return False
    
    try:
        with open(artifact_path, 'r', encoding='utf-8') as f:
            artifact = json.load(f)
        
        # 獲取 Phase 3 run ID (從 source_phase3_run_id)
        source_phase3_run_id = artifact.get('source_phase3_run_id', '')
        if not source_phase3_run_id:
            print(f"⚠️  Phase 4 artifact 中缺少 source_phase3_run_id")
            return True  # 不視為錯誤
        
        # 如果提供了 Phase 3 run 目錄，檢查一致性
        if phase3_run_dir:
            # 檢查 config.json 是否存在
            phase3_config_path = os.path.join(phase3_run_dir, 'config.json')
            if os.path.exists(phase3_config_path):
                with open(phase3_config_path, 'r', encoding='utf-8') as f:
                    phase3_config = json.load(f)
                
                phase3_run_id = phase3_config.get('run_id', '')
                if phase3_run_id and source_phase3_run_id != phase3_run_id:
                    print(f"⚠️  Run ID 不一致: Phase 3={phase3_run_id}, Phase 4 source={source_phase3_run_id}")
                    return False
        
        return True
        
    except Exception as e:
        print(f"❌ 檢查一致性失敗: {str(e)}")
        return False


def main():
    """主函數"""
    parser = argparse.ArgumentParser(
        description='檢查 Phase 4 artifacts',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  # 檢查最新的 Phase 4 run
  python check_phase4_artifacts.py
  
  # 檢查指定的 run 目錄
  python check_phase4_artifacts.py --run-dir artifacts/phase4/run_20260203_123456
  
  # 檢查並驗證與 Phase 3 的一致性
  python check_phase4_artifacts.py --phase3-run-dir artifacts/phase3/run_20260203_123456
  
  # 只檢查文件存在性
  python check_phase4_artifacts.py --check-files-only
        """
    )
    
    parser.add_argument(
        '--run-dir',
        type=str,
        default=None,
        help='指定要檢查的 Phase 4 run 目錄路徑'
    )
    
    parser.add_argument(
        '--artifacts-dir',
        type=str,
        default='artifacts/phase4',
        help='Phase 4 artifacts 目錄路徑 (默認: artifacts/phase4)'
    )
    
    parser.add_argument(
        '--phase3-run-dir',
        type=str,
        default=None,
        help='Phase 3 run 目錄路徑，用於一致性檢查'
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
    
    parser.add_argument(
        '--skip-consistency-check',
        action='store_true',
        help='跳過與 Phase 3 的一致性檢查'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Phase 4 Artifacts 驗收檢查 (可解釋性)")
    print("=" * 70)
    
    # 確定要檢查的 run 目錄
    if args.run_dir:
        run_dir = args.run_dir
        if not os.path.exists(run_dir):
            print(f"❌ 指定的 run 目錄不存在: {run_dir}")
            sys.exit(1)
        print(f"📁 檢查指定目錄: {run_dir}")
    else:
        print(f"🔍 查找最新 Phase 4 run 目錄...")
        run_dir = find_latest_phase4_run_dir(args.artifacts_dir)
        if not run_dir:
            print(f"❌ 未找到可檢查的 Phase 4 run 目錄")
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
    
    # 讀取並驗證可解釋性信息
    artifact_path = os.path.join(run_dir, 'explainability.json')
    if not read_and_display_explainability(artifact_path):
        print(f"❌ 錯誤：讀取可解釋性信息失敗")
        sys.exit(1)
    
    # 檢查一致性（如果未跳過）
    if not args.skip_consistency_check:
        print(f"\n🔗 檢查與 Phase 3 的一致性...")
        if not check_artifact_consistency(artifact_path, args.phase3_run_dir):
            print(f"❌ 錯誤：與 Phase 3 artifacts 不一致")
            sys.exit(1)
        print(f"✅ 一致性檢查通過")
    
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
    print("✅ Phase 4 Artifacts 驗收檢查完成")
    print("=" * 70)


if __name__ == '__main__':
    main()