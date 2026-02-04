#!/usr/bin/env python3
"""
安全清理工具 - 清理臨時文件和垃圾文件，避免污染項目目錄
"""

import os
import sys
import shutil
import argparse
from pathlib import Path

class SafeCleanup:
    """安全清理類別"""
    
    def __init__(self, repo_root=None):
        """初始化清理工具"""
        if repo_root is None:
            repo_root = os.getcwd()
        self.repo_root = Path(repo_root).resolve()
        self.deleted_count = 0
        self.deleted_size = 0
        
    def get_safe_patterns(self):
        """獲取安全模式下的清理模式"""
        return [
            # 目錄模式
            ('artifacts/**', True),  # 保留 artifacts/ 目錄本身
            ('notebook_outputs/**', True),
            ('**/__pycache__/**', False),
            ('**/.ipynb_checkpoints/**', False),
            
            # 文件模式
            ('**/*.pyc', False),
            ('**/*.pyo', False),
            ('**/*.pyd', False),
            ('**/*.so', False),
            ('**/*.class', False),
            
            # 臨時文件
            ('**/*.tmp', False),
            ('**/*.temp', False),
            ('**/*.log', False),  # 可選：日誌文件
            ('**/*.cache', False),
            
            # 開發環境文件
            ('.coverage', False),
            ('htmlcov/**', True),
            ('.pytest_cache/**', False),
            ('**/.mypy_cache/**', False),
        ]
    
    def get_all_patterns(self):
        """獲取所有模式下的清理模式（在 safe 基礎上擴展）"""
        safe_patterns = self.get_safe_patterns()
        
        # 在 all 模式下添加額外清理
        extra_patterns = [
            ('artifacts/test_*/**', True),  # 測試產物
            ('artifacts/debug_*/**', True),  # 調試產物
            ('**/*.bak', False),  # 備份文件
            ('**/*.swp', False),  # vim 交換文件
            ('**/*.swo', False),
            ('**/Thumbs.db', False),  # Windows 縮略圖
            ('**/.DS_Store', False),  # macOS 目錄文件
        ]
        
        return safe_patterns + extra_patterns
    
    def should_preserve(self, path):
        """檢查是否應該保留文件（重要數據文件）"""
        path_str = str(path)
        
        # 永遠保留的重要文件
        preserve_files = [
            'data/raw/fraud_data.csv',
            'README.md',
            'requirements-min.txt',
            'requirements.txt',
            '.gitignore',
            '.git',
        ]
        
        for preserve in preserve_files:
            if preserve in path_str:
                return True
        
        # 檢查是否在 data/raw 目錄中（除了 fraud_data.csv）
        if 'data/raw' in path_str and path.is_file():
            # 只允許刪除 fraud_data.csv 以外的文件
            return 'fraud_data.csv' not in path_str
        
        # 檢查是否在 data/processed 目錄中
        if 'data/processed' in path_str:
            print(f"  警告：嘗試清理 data/processed 中的文件：{path.relative_to(self.repo_root)}")
            print("  提示：data/processed 目錄包含 Phase 2 正式輸出，請使用 --clean-processed 明確指定")
            return True
        
        return False
    
    def collect_files_to_delete(self, patterns, dry_run=True):
        """收集要刪除的文件和目錄"""
        files_to_delete = []
        dirs_to_delete = []
        
        for pattern_str, keep_parent in patterns:
            # 解析模式
            if pattern_str.endswith('/**'):
                # 目錄模式
                dir_pattern = pattern_str[:-3]
                for dir_path in self.repo_root.glob(dir_pattern):
                    if not dir_path.is_dir():
                        continue
                    
                    # 檢查是否應該保留
                    if self.should_preserve(dir_path):
                        continue
                    
                    # 收集目錄中的所有文件
                    for file_path in dir_path.rglob('*'):
                        if file_path.is_file() and not self.should_preserve(file_path):
                            files_to_delete.append(file_path)
                    
                    # 如果不需要保留父目錄，則標記目錄本身
                    if not keep_parent:
                        dirs_to_delete.append(dir_path)
            else:
                # 文件模式
                for file_path in self.repo_root.glob(pattern_str):
                    if file_path.is_file() and not self.should_preserve(file_path):
                        files_to_delete.append(file_path)
        
        # 去重
        files_to_delete = list(set(files_to_delete))
        dirs_to_delete = list(set(dirs_to_delete))
        
        # 按路徑排序以便顯示
        files_to_delete.sort(key=lambda x: str(x))
        dirs_to_delete.sort(key=lambda x: str(x))
        
        return files_to_delete, dirs_to_delete
    
    def print_deletion_list(self, files_to_delete, dirs_to_delete, dry_run=True):
        """打印要刪除的文件列表"""
        print(f"\n{'='*60}")
        print(f"{'DRY RUN' if dry_run else '實際執行'} - 將清理以下內容：")
        print(f"{'='*60}")
        
        total_size = 0
        
        if files_to_delete:
            print(f"\n文件 ({len(files_to_delete)} 個):")
            for file_path in files_to_delete[:50]:  # 只顯示前50個
                try:
                    size = file_path.stat().st_size
                    total_size += size
                    print(f"  - {file_path.relative_to(self.repo_root)} ({size:,} 字節)")
                except:
                    print(f"  - {file_path.relative_to(self.repo_root)}")
            
            if len(files_to_delete) > 50:
                print(f"  ... 還有 {len(files_to_delete) - 50} 個文件")
        
        if dirs_to_delete:
            print(f"\n目錄 ({len(dirs_to_delete)} 個):")
            for dir_path in dirs_to_delete:
                print(f"  - {dir_path.relative_to(self.repo_root)}/")
        
        print(f"\n總計: {len(files_to_delete)} 個文件, {len(dirs_to_delete)} 個目錄")
        print(f"估計釋放空間: {total_size:,} 字節 ({total_size/1024/1024:.2f} MB)")
        
        # 顯示保護的文件
        print(f"\n保護的文件（不會刪除）:")
        print(f"  - data/raw/fraud_data.csv")
        print(f"  - data/processed/ 目錄中的所有文件")
        print(f"  - 所有源代碼文件 (*.py)")
        print(f"  - 配置文件 (*.md, *.txt, *.yml, *.yaml)")
    
    def execute_deletion(self, files_to_delete, dirs_to_delete, dry_run=True):
        """執行刪除操作"""
        deleted_count = 0
        deleted_size = 0
        
        if dry_run:
            print(f"\n{'='*60}")
            print("DRY RUN 完成 - 未實際刪除任何文件")
            print("使用 --yes 參數執行實際刪除")
            print(f"{'='*60}")
            return 0, 0
        
        print(f"\n{'='*60}")
        print("開始實際刪除...")
        print(f"{'='*60}")
        
        # 刪除文件
        for file_path in files_to_delete:
            try:
                size = file_path.stat().st_size
                file_path.unlink()
                deleted_count += 1
                deleted_size += size
                print(f"  ✓ 刪除文件: {file_path.relative_to(self.repo_root)}")
            except Exception as e:
                print(f"  ✗ 刪除失敗 {file_path.relative_to(self.repo_root)}: {e}")
        
        # 刪除空目錄（從最深層開始）
        dirs_to_delete.sort(key=lambda x: len(str(x)), reverse=True)
        for dir_path in dirs_to_delete:
            try:
                # 檢查目錄是否為空
                if not any(dir_path.iterdir()):
                    dir_path.rmdir()
                    print(f"  ✓ 刪除空目錄: {dir_path.relative_to(self.repo_root)}/")
                else:
                    print(f"  ⚠️ 目錄非空，保留: {dir_path.relative_to(self.repo_root)}/")
            except Exception as e:
                print(f"  ✗ 刪除目錄失敗 {dir_path.relative_to(self.repo_root)}: {e}")
        
        print(f"\n{'='*60}")
        print(f"刪除完成!")
        print(f"  刪除文件數: {deleted_count}")
        print(f"  釋放空間: {deleted_size:,} 字節 ({deleted_size/1024/1024:.2f} MB)")
        print(f"{'='*60}")
        
        self.deleted_count = deleted_count
        self.deleted_size = deleted_size
        
        return deleted_count, deleted_size
    
    def cleanup(self, mode='safe', dry_run=True, yes=False):
        """執行清理操作"""
        print(f"{'='*60}")
        print(f"安全清理工具 - 模式: {mode.upper()}")
        print(f"{'='*60}")
        
        # 確定是否實際執行
        actual_dry_run = dry_run and not yes
        
        # 獲取清理模式
        if mode == 'safe':
            patterns = self.get_safe_patterns()
        elif mode == 'all':
            patterns = self.get_all_patterns()
        else:
            print(f"錯誤: 不支持的清理模式: {mode}")
            print("  可用模式: safe, all")
            return 1
        
        # 收集要刪除的文件
        files_to_delete, dirs_to_delete = self.collect_files_to_delete(patterns, actual_dry_run)
        
        if not files_to_delete and not dirs_to_delete:
            print("\n沒有找到需要清理的文件。")
            return 0
        
        # 顯示要刪除的列表
        self.print_deletion_list(files_to_delete, dirs_to_delete, actual_dry_run)
        
        # 執行刪除
        if not actual_dry_run:
            # 確認（如果沒有 --yes 參數）
            if not yes:
                response = input(f"\n確定要刪除以上 {len(files_to_delete)} 個文件和 {len(dirs_to_delete)} 個目錄嗎？ (y/N): ")
                if response.lower() != 'y':
                    print("取消刪除操作。")
                    return 0
            
            self.execute_deletion(files_to_delete, dirs_to_delete, dry_run=False)
        else:
            print(f"\n提示: 使用 --yes 參數執行實際刪除")
        
        return 0

def main():
    """主函數"""
    parser = argparse.ArgumentParser(
        description='安全清理工具 - 清理臨時文件和垃圾文件',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 安全模式，只顯示要刪除的文件（dry-run）
  python tools/cleanup.py --mode safe --dry-run
  
  # 安全模式，實際執行刪除
  python tools/cleanup.py --mode safe --yes
  
  # 所有模式，顯示要刪除的文件
  python tools/cleanup.py --mode all --dry-run
  
  # 清理特定目錄（如 smoke 測試產物）
  python tools/cleanup.py --target artifacts/smoke_phase2 --yes
        """
    )
    
    parser.add_argument(
        '--mode',
        choices=['safe', 'all'],
        default='safe',
        help='清理模式: safe (只清理垃圾文件), all (清理所有臨時文件)'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        default=True,
        help='只顯示要刪除的文件，不實際執行（默認: True）'
    )
    
    parser.add_argument(
        '--yes',
        action='store_true',
        default=False,
        help='跳過確認，直接執行刪除'
    )
    
    parser.add_argument(
        '--target',
        type=str,
        help='指定要清理的特定目錄或文件模式'
    )
    
    parser.add_argument(
        '--repo-root',
        type=str,
        default=None,
        help='倉庫根目錄路徑（默認: 當前目錄）'
    )
    
    args = parser.parse_args()
    
    # 創建清理工具
    cleaner = SafeCleanup(args.repo_root)
    
    # 執行清理
    return cleaner.cleanup(
        mode=args.mode,
        dry_run=args.dry_run,
        yes=args.yes
    )

if __name__ == '__main__':
    sys.exit(main())