#!/usr/bin/env pwsh
<#
.SYNOPSIS
Fraud Detection 項目一鍵回歸測試腳本

.DESCRIPTION
運行所有 Phase 2-4 的回歸測試，包括語法檢查、冒煙測試、artifacts 檢查和 API 測試。

.PARAMETER SkipApi
跳過 API 測試（Phase 4 API 測試需要啟動 API 服務）

.PARAMETER Verbose
顯示詳細輸出

.EXAMPLE
.\run_regression.ps1
運行所有測試

.EXAMPLE
.\run_regression.ps1 -SkipApi
跳過 API 測試

.NOTES
作者: Fraud Detection 項目團隊
版本: 1.0
日期: 2026-02-04
#>

param(
    [switch]$SkipApi,
    [switch]$Verbose
)

# 設置顏色
$ErrorColor = "Red"
$SuccessColor = "Green"
$WarningColor = "Yellow"
$InfoColor = "Cyan"

# 測試結果數組
$script:testResults = @()

# 函數：運行測試並記錄結果
function Run-Test {
    param(
        [string]$TestName,
        [string]$Command,
        [string]$Description
    )
    
    Write-Host "`n[$TestName] $Description" -ForegroundColor $InfoColor
    if ($Verbose) {
        Write-Host "執行命令: $Command" -ForegroundColor Gray
    }
    
    $startTime = Get-Date
    try {
        # 執行命令
        $output = Invoke-Expression $Command 2>&1
        $exitCode = $LASTEXITCODE
        
        $endTime = Get-Date
        $duration = ($endTime - $startTime).TotalSeconds
        
        if ($exitCode -eq 0) {
            Write-Host "  ✅ 通過 ($([math]::Round($duration, 2)) 秒)" -ForegroundColor $SuccessColor
            if ($Verbose -and $output) {
                Write-Host "輸出:" -ForegroundColor Gray
                $output | ForEach-Object { Write-Host "  $_" -ForegroundColor Gray }
            }
            
            $script:testResults += [PSCustomObject]@{
                TestName = $TestName
                Status = "通過"
                Duration = $duration
                ExitCode = $exitCode
            }
            return $true
        } else {
            Write-Host "  ❌ 失敗 ($([math]::Round($duration, 2)) 秒)" -ForegroundColor $ErrorColor
            Write-Host "退出碼: $exitCode" -ForegroundColor $ErrorColor
            if ($output) {
                Write-Host "錯誤輸出:" -ForegroundColor $ErrorColor
                $output | ForEach-Object { Write-Host "  $_" -ForegroundColor $ErrorColor }
            }
            
            $script:testResults += [PSCustomObject]@{
                TestName = $TestName
                Status = "失敗"
                Duration = $duration
                ExitCode = $exitCode
            }
            return $false
        }
    } catch {
        $endTime = Get-Date
        $duration = ($endTime - $startTime).TotalSeconds
        
        Write-Host "  ❌ 異常 ($([math]::Round($duration, 2)) 秒)" -ForegroundColor $ErrorColor
        Write-Host "錯誤: $_" -ForegroundColor $ErrorColor
        
        $script:testResults += [PSCustomObject]@{
            TestName = $TestName
            Status = "異常"
            Duration = $duration
            ExitCode = 1
        }
        return $false
    }
}

# 主函數
function Main {
    Write-Host ("=" * 70) -ForegroundColor White
    Write-Host "Fraud Detection 項目回歸測試套件" -ForegroundColor White
    Write-Host ("=" * 70) -ForegroundColor White
    Write-Host "開始時間: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Gray
    Write-Host "工作目錄: $(Get-Location)" -ForegroundColor Gray
    Write-Host ""
    
    $allPassed = $true
    
    # 1. 語法檢查
    $passed = Run-Test -TestName "語法檢查" -Command "python -m tools.qa.check_syntax" -Description "檢查所有 Python 文件的語法"
    $allPassed = $allPassed -and $passed
    
    # 2. Phase 2 冒煙測試
    $passed = Run-Test -TestName "Phase 2 冒煙測試" -Command "python -m tools.qa.smoke_phase2" -Description "運行 Phase 2 冒煙測試"
    $allPassed = $allPassed -and $passed
    
    # 3. Phase 3 冒煙測試
    $passed = Run-Test -TestName "Phase 3 冒煙測試" -Command "python -m tools.qa.smoke_phase3" -Description "運行 Phase 3 冒煙測試"
    $allPassed = $allPassed -and $passed
    
    # 4. Phase 4 冒煙測試
    $passed = Run-Test -TestName "Phase 4 冒煙測試" -Command "python -m tools.qa.smoke_phase4" -Description "運行 Phase 4 冒煙測試"
    $allPassed = $allPassed -and $passed
    
    # 5. Phase 3 artifacts 檢查
    $passed = Run-Test -TestName "Phase 3 artifacts" -Command "python -m tools.qa.check_phase3_artifacts" -Description "檢查 Phase 3 artifacts"
    $allPassed = $allPassed -and $passed
    
    # 6. Phase 4 artifacts 檢查
    $passed = Run-Test -TestName "Phase 4 artifacts" -Command "python -m tools.qa.check_phase4_artifacts" -Description "檢查 Phase 4 artifacts"
    $allPassed = $allPassed -and $passed
    
    # 7. 數據集檢查
    $passed = Run-Test -TestName "數據集檢查" -Command "python -m tools.qa.check_datasets" -Description "檢查數據集完整性"
    $allPassed = $allPassed -and $passed
    
    # 8. Phase 4 API 測試（可選）
    if (-not $SkipApi) {
        Write-Host "`n[API 測試] 啟動 Phase 4 API 服務..." -ForegroundColor $InfoColor
        
        # 啟動 API 服務（後台運行）
        $apiProcess = Start-Process python -ArgumentList "run_phase4.py" -PassThru -NoNewWindow
        Write-Host "  API 服務已啟動 (PID: $($apiProcess.Id))" -ForegroundColor Gray
        
        # 等待 API 啟動
        Write-Host "  等待 API 啟動..." -ForegroundColor Gray
        Start-Sleep -Seconds 5
        
        # 運行 API 測試
        $passed = Run-Test -TestName "Phase 4 API" -Command "python -m tools.qa.check_phase4_api" -Description "測試 Phase 4 API 端點"
        $allPassed = $allPassed -and $passed
        
        # 停止 API 服務
        Write-Host "  停止 API 服務..." -ForegroundColor Gray
        Stop-Process -Id $apiProcess.Id -Force -ErrorAction SilentlyContinue
    } else {
        Write-Host "`n[API 測試] 已跳過 (使用 -SkipApi 參數)" -ForegroundColor $WarningColor
        $script:testResults += [PSCustomObject]@{
            TestName = "Phase 4 API"
            Status = "跳過"
            Duration = 0
            ExitCode = 0
        }
    }
    
    # 顯示測試結果摘要
    Write-Host "`n" + ("=" * 70) -ForegroundColor White
    Write-Host "測試結果摘要" -ForegroundColor White
    Write-Host ("=" * 70) -ForegroundColor White
    
    $passedCount = ($script:testResults | Where-Object { $_.Status -eq "通過" }).Count
    $failedCount = ($script:testResults | Where-Object { $_.Status -eq "失敗" -or $_.Status -eq "異常" }).Count
    $skippedCount = ($script:testResults | Where-Object { $_.Status -eq "跳過" }).Count
    $totalCount = $script:testResults.Count
    
    Write-Host "總測試數: $totalCount" -ForegroundColor Gray
    Write-Host "通過: $passedCount" -ForegroundColor $SuccessColor
    Write-Host "失敗: $failedCount" -ForegroundColor $(if ($failedCount -gt 0) { $ErrorColor } else { "Gray" })
    Write-Host "跳過: $skippedCount" -ForegroundColor $(if ($skippedCount -gt 0) { $WarningColor } else { "Gray" })
    
    # 顯示詳細結果
    Write-Host "`n詳細結果:" -ForegroundColor Gray
    foreach ($result in $script:testResults) {
        $color = switch ($result.Status) {
            "通過" { $SuccessColor }
            "失敗" { $ErrorColor }
            "異常" { $ErrorColor }
            "跳過" { $WarningColor }
            default { "Gray" }
        }
        
        $durationStr = if ($result.Duration -gt 0) { "($([math]::Round($result.Duration, 2)) 秒)" } else { "" }
        Write-Host "  $($result.TestName.PadRight(20)): [$($result.Status.PadRight(4))] $durationStr" -ForegroundColor $color
    }
    
    # 總計時間
    $totalDuration = ($script:testResults | Measure-Object -Property Duration -Sum).Sum
    Write-Host "`n總執行時間: $([math]::Round($totalDuration, 2)) 秒" -ForegroundColor Gray
    Write-Host "結束時間: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Gray
    
    # 最終狀態
    Write-Host "`n" + ("=" * 70) -ForegroundColor White
    if ($allPassed) {
        Write-Host "🎉 所有測試通過！項目處於健康狀態。" -ForegroundColor $SuccessColor
        Write-Host ("=" * 70) -ForegroundColor $SuccessColor
        return 0
    } else {
        Write-Host "⚠️  有測試失敗，請檢查上述錯誤。" -ForegroundColor $ErrorColor
        Write-Host ("=" * 70) -ForegroundColor $ErrorColor
        
        # 顯示失敗的測試
        $failedTests = $script:testResults | Where-Object { $_.Status -in @("失敗", "異常") }
        if ($failedTests) {
            Write-Host "`n失敗的測試:" -ForegroundColor $ErrorColor
            foreach ($test in $failedTests) {
                Write-Host "  - $($test.TestName)" -ForegroundColor $ErrorColor
            }
        }
        
        return 1
    }
}

# 運行主函數
try {
    $exitCode = Main
    exit $exitCode
} catch {
    Write-Host "`n腳本執行異常: $_" -ForegroundColor $ErrorColor
    Write-Host "堆棧跟踪: $($_.ScriptStackTrace)" -ForegroundColor $ErrorColor
    exit 1
}