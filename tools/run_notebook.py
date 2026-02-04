#!/usr/bin/env python3
"""
Notebook 執行腳本
用於自動執行 Jupyter Notebook 並捕獲輸出
"""

import os
import sys
import argparse
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
from nbconvert import HTMLExporter
import traceback

def run_notebook(notebook_path, output_dir='notebook_outputs'):
    """
    執行 Jupyter Notebook 並保存結果
    
    Args:
        notebook_path (str): Notebook 文件路徑
        output_dir (str): 輸出目錄
    
    Returns:
        bool: 執行是否成功
    """
    try:
        # 確保輸出目錄存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 讀取 notebook
        print(f"正在讀取 notebook: {notebook_path}")
        with open(notebook_path, 'r', encoding='utf-8') as f:
            nb = nbformat.read(f, as_version=4)
        
        # 配置執行預處理器
        ep = ExecutePreprocessor(
            timeout=600,  # 10分鐘超時
            kernel_name='python3',
            allow_errors=True
        )
        
        # 執行 notebook
        print("正在執行 notebook...")
        ep.preprocess(nb, {'metadata': {'path': os.path.dirname(notebook_path)}})
        
        # 保存執行後的 notebook
        notebook_name = os.path.splitext(os.path.basename(notebook_path))[0]
        executed_path = os.path.join(output_dir, f"{notebook_name}_executed.ipynb")
        
        with open(executed_path, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        
        print(f"執行後的 notebook 已保存至: {executed_path}")
        
        # 生成 HTML 報告
        html_exporter = HTMLExporter()
        html_data, _ = html_exporter.from_notebook_node(nb)
        
        html_path = os.path.join(output_dir, f"{notebook_name}_report.html")
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_data)
        
        print(f"HTML 報告已生成: {html_path}")
        
        # 檢查是否有錯誤
        errors = []
        for cell in nb.cells:
            if cell.cell_type == 'code' and 'outputs' in cell:
                for output in cell.outputs:
                    if output.output_type == 'error':
                        errors.append({
                            'cell_index': nb.cells.index(cell),
                            'error_name': output.ename,
                            'error_value': output.evalue,
                            'traceback': output.traceback
                        })
        
        if errors:
            print(f"警告: 發現 {len(errors)} 個錯誤")
            for error in errors:
                print(f"  單元格 {error['cell_index']}: {error['error_name']}: {error['error_value']}")
            return False
        
        print("✅ Notebook 執行成功！")
        return True
        
    except Exception as e:
        print(f"❌ 執行 notebook 時發生錯誤: {str(e)}")
        traceback.print_exc()
        return False

def main():
    """主函數"""
    parser = argparse.ArgumentParser(
        description='執行 Jupyter Notebook 並生成報告',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
範例:
  %(prog)s 02_feature_engineering.ipynb
  %(prog)s --output-dir my_outputs notebook1.ipynb notebook2.ipynb
        """
    )
    parser.add_argument(
        'notebooks', 
        nargs='*', 
        default=['02_feature_engineering.ipynb'],
        help='要執行的 notebook 文件路徑 (預設: 02_feature_engineering.ipynb)'
    )
    parser.add_argument(
        '--output-dir', 
        default='notebook_outputs', 
        help='輸出目錄 (預設: notebook_outputs)'
    )
    
    args = parser.parse_args()
    
    # 設置工作目錄
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    print("=" * 60)
    print("開始執行 Notebook")
    print("=" * 60)
    
    all_success = True
    
    for notebook in args.notebooks:
        print(f"\n執行: {notebook}")
        print("-" * 40)
        
        if not os.path.exists(notebook):
            print(f"❌ 找不到文件: {notebook}")
            all_success = False
            continue
        
        success = run_notebook(notebook, args.output_dir)
        if not success:
            all_success = False
    
    print("\n" + "=" * 60)
    if all_success:
        print("✅ 所有 notebook 執行完成！")
        print(f"輸出文件保存在: {args.output_dir}/")
    else:
        print("❌ 部分 notebook 執行失敗")
    
    print("=" * 60)
    
    return 0 if all_success else 1

if __name__ == '__main__':
    sys.exit(main())