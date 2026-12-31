# connect.ps1 —— 在 Windows 本机建立到实验室服务器的 SSH 隧道（Ollama 11434 + Gradio 7860/7861/7862）
# 用法（PowerShell）：
#   powershell -ExecutionPolicy Bypass -File scripts\connect.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\connect.ps1 -Ports 11434,7862
param(
    [string]$User = "ubuntu",
    [string]$Server = "10.40.13.232",
    [int[]]$Ports = @(11434, 7860, 7861, 7862)
)

$sshArgs = @("-N", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3")
foreach ($p in $Ports) {
    $sshArgs += @("-L", "${p}:127.0.0.1:${p}")
}
$sshArgs += "${User}@${Server}"

Write-Host "建立 SSH 隧道：$($sshArgs -join ' ')"
Write-Host "隧道建立后可在浏览器访问 http://127.0.0.1:7862/ ，Ctrl+C 结束隧道。"
& ssh @sshArgs
