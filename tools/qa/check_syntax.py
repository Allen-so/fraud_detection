#!/usr/bin/env python3
"""
檢查 src/ 目錄中所有 Python 文件的語法錯誤
"""

import sys
import os
from pathlib import Path

def check_syntax():
    """檢查 src/ 目錄中所有 Python 文件的語法"""
    errors = []
    src_dir = Path('src')
    
    if not src_dir.exists():
        print(f"錯誤: src 目錄不存在: {src_dir}")
        return 1
    
    print(f"檢查 {src_dir} 目錄中的 Python 文件語法...")
    
    for py_file in src_dir.rglob('*.py'):
        try:
            # 讀取文件內容
            content = py_file.read_text(encoding='utf-8')
            # 編譯檢查語法
            compile(content, str(py_file), 'exec')
            print(f"  ✓ {py_file.relative_to(src_dir.parent)}")
        except SyntaxError as e:
            errors.append(f'{py_file}:{e.lineno}: {e.msg}')
            print(f"  ✗ {py_file.relative_to(src_dir.parent)}: 第 {e.lineno} 行 - {e.msg}")
        except Exception as e:
            errors.append(f'{py_file}: {str(e)}')
            print(f"  ✗ {py_file.relative_to(src_dir.parent)}: {str(e)}")
    
    if errors:
        print(f"\n發現 {len(errors)} 個語法錯誤:")
        for err in errors:
            print(f"  {err}")
        return 1
    else:
        print(f"\n✅ 所有 Python 文件語法正確!")
        return 0

if __name__ == '__main__':
    sys.exit(check_syntax())