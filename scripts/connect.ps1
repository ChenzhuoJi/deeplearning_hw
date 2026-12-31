# 一键建立 SSH 隧道：把服务器（10.40.13.232）上的端口映射到本机 127.0.0.1 同端口
#   11434 -> Ollama REST API
#   7860  -> 作业2 Gradio 聊天窗
#   7861  -> 作业3 多模态应用（如已启动）
#   7862  -> 作业4 RAG/Agent 应用（如已启动）
#
# 用法（在 deeplearning_hw 工作区根目录）：
#   powershell -ExecutionPolicy Bypass -File scripts\connect.ps1
# 或指定端口：
#   powershell -ExecutionPolicy Bypass -File scripts\connect.ps1 -Ports 11434,7860
# 隧道建立后保持该窗口打开；按 Ctrl+C 关闭隧道。

param(
    [string]$User = "ubuntu",
    [string]$Server = "10.40.13.232",
    [int[]]$Ports = @(11434, 7860, 7861, 7862),
    [switch]$Background
)

$ErrorActionPreference = "Stop"

$sshArgs = @()
if ($Background) { $sshArgs += "-f" }
$sshArgs += "-N"
foreach ($p in $Ports) {
    $sshArgs += "-L"
    $sshArgs += "${p}:127.0.0.1:${p}"
}
$sshArgs += "-o", "BatchMode=yes"
$sshArgs += "-o", "ExitOnForwardFailure=yes"
$sshArgs += "-o", "ServerAliveInterval=30"
$sshArgs += "-o", "ServerAliveCountMax=3"
$sshArgs += "$User@$Server"

Write-Host "正在建立 SSH 隧道：ssh $($sshArgs -join ' ')" -ForegroundColor Cyan
Write-Host "映射端口：$($Ports -join ', ')" -ForegroundColor Cyan

if (-not $Background) {
    Write-Host "隧道建立后，本机可访问：" -ForegroundColor Green
    Write-Host "  Ollama API : http://127.0.0.1:11434"
    Write-Host "  作业2 聊天窗: http://127.0.0.1:7860"
    Write-Host "按 Ctrl+C 关闭隧道。"
}

& ssh @sshArgs

if ($Background -and $LASTEXITCODE -eq 0) {
    Write-Host "SSH 隧道已在后台建立。" -ForegroundColor Green
    Start-Sleep -Seconds 1
    $code = & curl.exe -s -o NUL -w "%{http_code}" --max-time 5 http://127.0.0.1:7860/
    Write-Host "验证 http://127.0.0.1:7860/ -> HTTP $code"
}
