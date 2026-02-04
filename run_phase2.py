#!/usr/bin/env python3
"""
Phase 2 特徵工程流程 - 主入口點

此腳本是 Phase 2 pipeline 的 thin wrapper，提供命令行界面。
核心邏輯在 src/pipelines/phase2_pipeline.py 中實現。
"""

import argparse
import sys
import os

def main():
    """主函數 - 解析參數並調用 Phase 2 pipeline"""
    
    parser = argparse.ArgumentParser(
        description='執行 Phase 2 特徵工程流程',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 正式模式（生成 data/processed/ 下的完整輸出）
  python run_phase2.py
  
  # 使用自定義原始數據路徑
  python run_phase2.py --raw-path data/raw/my_data.csv
  
  # Smoke 測試模式（快速測試，輸出到 artifacts/smoke_phase2/）
  python run_phase2.py --smoke
  
  # 自定義輸出目錄
  python run_phase2.py --output-dir output/custom/
  
  # 設置隨機種子
  python run_phase2.py --seed 123
        """
    )
    
    parser.add_argument(
        '--raw-path',
        default='data/raw/fraud_data.csv',
        help='原始數據文件路徑（默認: data/raw/fraud_data.csv）'
    )
    
    parser.add_argument(
        '--output-dir',
        default='data/processed',
        help='輸出目錄路徑（默認: data/processed）'
    )
    
    parser.add_argument(
        '--smoke',
        action='store_true',
        help='啟用 smoke 測試模式（使用小樣本，優化性能）'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='隨機種子（默認: 42）'
    )
    
    parser.add_argument(
        '--sample-size',
        type=int,
        default=2000,
        help='smoke 模式下的樣本大小（默認: 2000）'
    )
    
    args = parser.parse_args()
    
    # 導入核心 pipeline 模塊
    try:
        from src.pipelines.phase2_pipeline import run_phase2
    except ImportError as e:
        print(f"❌ 無法導入 Phase 2 pipeline 模塊: {e}")
        print("請確保 src/pipelines/phase2_pipeline.py 存在")
        sys.exit(1)
    
    # 執行 Phase 2 pipeline
    print("=" * 60)
    print("Phase 2 特徵工程流程 - 主入口點")
    print("=" * 60)
    
    print(f"\n配置:")
    print(f"  原始數據路徑: {args.raw_path}")
    print(f"  輸出目錄: {args.output_dir}")
    print(f"  模式: {'Smoke 測試' if args.smoke else '正式'}")
    print(f"  隨機種子: {args.seed}")
    
    if args.smoke:
        print(f"  樣本大小: {args.sample_size}")
    
    print("\n" + "-" * 60)
    
    # 檢查原始數據文件是否存在
    if not os.path.exists(args.raw_path):
        print(f"❌ 原始數據文件不存在: {args.raw_path}")
        sys.exit(1)
    
    # 執行 pipeline
    result = run_phase2(
        raw_path=args.raw_path,
        output_dir=args.output_dir,
        smoke=args.smoke,
        seed=args.seed,
        sample_size=args.sample_size
    )
    
    # 處理結果
    if result['success']:
        print(f"\n✅ Phase 2 特徵工程{' (Smoke 測試) ' if args.smoke else ' '}已完成！")
        
        # 顯示生成的文件摘要
        print(f"\n生成的文件摘要:")
        for file_type, file_path in result['output_files'].items():
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path)
                print(f"  - {file_type}: {file_path} ({file_size:,} 字節)")
        
        sys.exit(0)
    else:
        print(f"\n❌ Phase 2 執行失敗")
        if 'error' in result:
            print(f"錯誤: {result['error']}")
        sys.exit(1)

if __name__ == '__main__':
    main()