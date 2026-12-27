param([int]$Port = 8013)
Set-Location $PSScriptRoot

$mongod = "C:\Projects\mongodb\mongodb-win32-x86_64-windows-8.0.4\bin\mongod.exe"
$dbpath = "C:\Projects\mongodb\data"
if (Test-Path $mongod) {
    $listening = $false
    try {
        $tcp = New-Object System.Net.Sockets.TcpClient
        $ar = $tcp.BeginConnect('127.0.0.1', 27017, $null, $null)
        $listening = $ar.AsyncWaitHandle.WaitOne(500, $false) -and $tcp.Connected
        $tcp.Close()
    } catch {}
    if (-not $listening) {
        New-Item -ItemType Directory -Force -Path $dbpath | Out-Null
        Start-Process -FilePath $mongod -ArgumentList @("--dbpath", $dbpath, "--bind_ip", "127.0.0.1", "--port", "27017") -WindowStyle Hidden
        Start-Sleep -Seconds 2
    }
}

& .\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port $Port
