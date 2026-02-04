#!/usr/bin/env python3
"""
Artifacts 清理工具

用於清理舊的 run 目錄，保留最新的 N 個。
支持 Windows PowerShell 環境，無需 Unix 工具。
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import List, Dict, Tuple
import sys


def get_run_dirs(target_dir: Path) -> List[Path]:
    """
    獲取目標目錄下所有 run_* 目錄
    
    參數:
    ----------
    target_dir : Path
        目標目錄路徑
    
    返回:
    ----------
    List[Path]
        run_* 目錄列表，按修改時間排序（最新的在前）
    """
    if not target_dir.exists():
        return []
    
    run_dirs = []
    for item in target_dir.iterdir():
        if item.is_dir() and item.name.startswith('run_'):
            run_dirs.append(item)
    
    # 按修改時間排序，最新的在前
    run_dirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return run_dirs


def calculate_size(path: Path) -> int:
    """
    計算目錄大小（字節）
    
    參數:
    ----------
    path : Path
        目錄路徑
    
    返回:
    ----------
    int
        目錄大小（字節）
    """
    total_size = 0
    for file_path in path.rglob('*'):
        if file_path.is_file():
            try:
                total_size += file_path.stat().st_size
            except (OSError, PermissionError):
                continue
    return total_size


def format_size(size_bytes: int) -> str:
    """
    格式化文件大小
    
    參數:
    ----------
    size_bytes : int
        字節大小
    
    返回:
    ----------
    str
        格式化後的大小字符串
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def prune_artifacts(
    targets: List[str],
    keep: int = 5,
    dry_run: bool = True,
    confirm: bool = False
) -> Dict[str, Dict]:
    """
    清理 artifacts 目錄
    
    參數:
    ----------
    targets : List[str]
        目標目錄列表
    keep : int
        每個目標目錄保留的最新 run 目錄數量
    dry_run : bool
        是否為乾運行模式（只顯示，不刪除）
    confirm : bool
        是否實際執行刪除（需要與 --yes 一起使用）
    
    返回:
    ----------
    Dict[str, Dict]
        清理結果摘要
    """
    results = {
        'targets_processed': 0,
        'total_folders_found': 0,
        'total_folders_to_delete': 0,
        'total_size_to_free': 0,
        'details': {}
    }
    
    print("=" * 70)
    print("Artifacts 清理工具")
    print("=" * 70)
    
    if dry_run and not confirm:
        print("📋 乾運行模式 (只顯示，不刪除)")
        print("   使用 --yes 參數實際執行刪除")
    elif confirm:
        print("🗑️  實際刪除模式")
        print("   將刪除以下目錄:")
    print()
    
    for target_str in targets:
        target_path = Path(target_str)
        if not target_path.exists():
            print(f"⚠️  目標目錄不存在: {target_path}")
            continue
        
        results['targets_processed'] += 1
        run_dirs = get_run_dirs(target_path)
        
        if not run_dirs:
            print(f"📁 {target_path}: 沒有找到 run_* 目錄")
            continue
        
        results['total_folders_found'] += len(run_dirs)
        
        # 確定要保留和刪除的目錄
        to_keep = run_dirs[:keep]
        to_delete = run_dirs[keep:]
        
        results['total_folders_to_delete'] += len(to_delete)
        
        # 計算要刪除的目錄大小
        delete_size = 0
        for dir_path in to_delete:
            delete_size += calculate_size(dir_path)
        
        results['total_size_to_free'] += delete_size
        
        # 存儲詳細信息
        results['details'][str(target_path)] = {
            'found': len(run_dirs),
            'keep': len(to_keep),
            'delete': len(to_delete),
            'size_to_free': delete_size,
            'to_keep': [str(p) for p in to_keep],
            'to_delete': [str(p) for p in to_delete]
        }
        
        # 顯示摘要
        print(f"📁 {target_path}:")
        print(f"   找到 {len(run_dirs)} 個 run 目錄")
        print(f"   保留最新的 {len(to_keep)} 個")
        print(f"   刪除最舊的 {len(to_delete)} 個")
        print(f"   釋放空間: {format_size(delete_size)}")
        
        if to_delete:
            print(f"\n   要刪除的目錄:")
            for i, dir_path in enumerate(to_delete, 1):
                dir_size = format_size(calculate_size(dir_path))
                print(f"     {i}. {dir_path.name} ({dir_size})")
        
        if to_keep:
            print(f"\n   保留的目錄:")
            for i, dir_path in enumerate(to_keep, 1):
                dir_size = format_size(calculate_size(dir_path))
                print(f"     {i}. {dir_path.name} ({dir_size})")
        
        print("-" * 70)
    
    # 顯示總摘要
    print("\n📋 總摘要:")
    print(f"   處理的目標目錄: {results['targets_processed']}")
    print(f"   找到的總目錄數: {results['total_folders_found']}")
    print(f"   要刪除的目錄數: {results['total_folders_to_delete']}")
    print(f"   總釋放空間: {format_size(results['total_size_to_free'])}")
    
    # 實際執行刪除
    if confirm and not dry_run:
        print("\n🗑️  開始刪除...")
        deleted_count = 0
        for target_info in results['details'].values():
            for dir_path_str in target_info['to_delete']:
                dir_path = Path(dir_path_str)
                try:
                    shutil.rmtree(dir_path)
                    print(f"   ✅ 已刪除: {dir_path}")
                    deleted_count += 1
                except Exception as e:
                    print(f"   ❌ 刪除失敗 {dir_path}: {e}")
        
        print(f"\n✅ 刪除完成: 成功刪除 {deleted_count} 個目錄")
    elif results['total_folders_to_delete'] > 0 and dry_run:
        print("\n💡 提示: 使用 --yes 參數實際執行刪除")
        print("   例如: python tools/prune_artifacts.py --keep 5 --yes")
    
    print("=" * 70)
    return results


def main():
    """主函數"""
    parser = argparse.ArgumentParser(
        description='清理舊的 artifacts run 目錄，保留最新的 N 個',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  # 乾運行模式，顯示要刪除的內容（默認）
  python tools/prune_artifacts.py
  
  # 實際刪除，保留最新的 5 個（需要 --no-dry-run 和 --yes）
  python tools/prune_artifacts.py --keep 5 --no-dry-run --yes
  
  # 只清理特定目錄
  python tools/prune_artifacts.py --targets artifacts/phase3 --dry-run
  
  # 保留更多目錄
  python tools/prune_artifacts.py --keep 10 --dry-run
  
注意:
  - 默認為乾運行模式，只顯示不刪除
  - 實際刪除需要同時使用 --no-dry-run 和 --yes 參數
  - 永遠不會刪除 data/raw、data/processed 或 src/ 目錄
  - 安全保護：拒絕刪除 artifacts/ 目錄外的目標路徑
  - 重要：真正刪除文件需要兩個步驟：1) 關閉乾運行模式 (--no-dry-run) 2) 確認刪除 (--yes)
        """
    )
    
    parser.add_argument(
        '--keep',
        type=int,
        default=5,
        help='每個目標目錄保留的最新 run 目錄數量 (默認: 5)'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        default=True,
        help='乾運行模式，只顯示不刪除 (默認: True)'
    )
    
    parser.add_argument(
        '--no-dry-run',
        action='store_false',
        dest='dry_run',
        help='關閉乾運行模式（需要與 --yes 一起使用進行實際刪除）'
    )
    
    parser.add_argument(
        '--yes',
        action='store_true',
        default=False,
        help='實際執行刪除（需要與 --no-dry-run 一起使用）'
    )
    
    parser.add_argument(
        '--targets',
        type=str,
        nargs='+',
        default=[
            'artifacts/phase3',
            'artifacts/smoke_phase3',
            'artifacts/test_phase3',
            'artifacts/demo_phase3',
            'artifacts/phase4',
            'artifacts/smoke_phase4'
        ],
        help='要清理的目標目錄列表 (默認: artifacts/phase3 artifacts/smoke_phase3 artifacts/test_phase3 artifacts/demo_phase3 artifacts/phase4 artifacts/smoke_phase4)'
    )
    
    args = parser.parse_args()
    
    # 安全檢查：確保不會刪除重要目錄
    protected_paths = ['data/raw', 'data/processed', 'src']
    artifacts_root = Path('artifacts').resolve()
    
    for target in args.targets:
        target_path = Path(target).resolve()
        
        # 檢查是否在 artifacts/ 目錄內
        if artifacts_root not in target_path.parents and target_path != artifacts_root:
            print(f"❌ 錯誤: 目標目錄不在 artifacts/ 目錄內: {target}")
            print(f"   只能清理 artifacts/ 目錄內的內容")
            sys.exit(1)
        
        # 檢查是否為受保護目錄
        for protected in protected_paths:
            protected_path = Path(protected).resolve()
            if target_path == protected_path or protected_path in target_path.parents:
                print(f"❌ 錯誤: 不能清理受保護的目錄: {target}")
                print(f"   受保護的目錄包括: {', '.join(protected_paths)}")
                sys.exit(1)
    
    # 檢查參數組合是否有效
    if args.yes and args.dry_run:
        print("❌ 錯誤: 不能同時使用 --yes 和乾運行模式")
        print("   使用 --no-dry-run 與 --yes 一起進行實際刪除")
        sys.exit(1)
    
    # 執行清理
    prune_artifacts(
        targets=args.targets,
        keep=args.keep,
        dry_run=args.dry_run,
        confirm=args.yes
    )


if __name__ == '__main__':
    main()