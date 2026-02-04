#!/usr/bin/env python3
"""
Phase 2 冒煙測試 - 輕量級測試入口點

此腳本使用 Phase 2 核心 pipeline 的 smoke 模式進行快速測試，
不再複製 pipeline 邏輯，專注於驗證基本功能。
"""

import sys
import os

def main():
    """主函數 - 執行 smoke 測試"""
    print("=" * 60)
    print("Phase 2 冒煙測試")
    print("=" * 60)
    
    try:
        # 導入核心 pipeline
        from src.pipelines.phase2_pipeline import run_phase2, validate_phase2_output
        
        # 設置 smoke 測試輸出目錄
        smoke_output_dir = 'artifacts/smoke_phase2'
        
        print(f"輸出目錄: {smoke_output_dir}")
        print(f"樣本大小: 1000 行")
        print(f"跳過多項式特徵和不平衡處理以優化性能")
        print()
        
        # 執行 smoke 模式的 Phase 2
        result = run_phase2(
            raw_path='data/raw/fraud_data.csv',
            output_dir=smoke_output_dir,
            smoke=True,
            seed=42,
            sample_size=1000  # 使用較小的樣本以加快測試
        )
        
        if not result['success']:
            print(f"✗ Phase 2 smoke 測試失敗")
            if 'error' in result:
                print(f"  錯誤: {result['error']}")
            return 1
        
        print(f"✓ Phase 2 smoke 測試執行成功")
        
        # 顯示生成的文件
        print(f"\n生成的文件:")
        for file_type, file_path in result['output_files'].items():
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path)
                status = "✓" if file_size > 0 else "⚠️ (空文件，smoke 模式預期)"
                print(f"  {status} {file_type}: {os.path.basename(file_path)} ({file_size:,} 字節)")
        
        # 驗證輸出
        print(f"\n驗證 smoke 測試輸出...")
        validation = validate_phase2_output(
            result, 
            check_files=True,
            min_rows=1  # smoke 模式允許較少的行數
        )
        
        print("\n" + "=" * 60)
        if validation['passed']:
            print("✓ Phase 2 冒煙測試通過")
            print("  所有基本功能正常，pipeline 可正常工作")
            return 0
        else:
            print("✗ Phase 2 冒煙測試失敗")
            print(f"  問題: {validation['summary']}")
            if validation['issues']:
                print(f"  詳細問題:")
                for i, issue in enumerate(validation['issues'][:10], 1):
                    print(f"    {i}. {issue}")
            return 1
            
    except ImportError as e:
        print(f"✗ 導入錯誤: {e}")
        print("  請確保已安裝所有依賴並正確設置 Python 路徑")
        return 1
    except Exception as e:
        print(f"✗ 執行過程中發生錯誤: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())