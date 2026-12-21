<#
.SYNOPSIS
Start a dedicated CARLA 1.0 server on Windows and run the adapter in WSL.
#>
[CmdletBinding(DefaultParameterSetName = 'Drive')]
param(
    [Parameter(Mandatory)] [string] $CarlaDirectory,
    [Parameter(Mandatory)] [string] $Openpilot,
    [string] $Distribution,
    [string] $CarlaHost = '127.0.0.1',
    [ValidateRange(1, 65533)] [int] $Port = 2260,
    [switch] $Cuda,
    [Parameter(ParameterSetName = 'Check')] [switch] $Check,
    [Parameter(ParameterSetName = 'Drive')] [ValidateRange(1, 1000000)] [int] $Frames = 365
)

$ErrorActionPreference = 'Stop'
$binary = Join-Path $CarlaDirectory 'CarlaUnreal\Binaries\Win64\CarlaUnreal-Win64-Shipping.exe'
if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) { throw "Missing $binary" }
$listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
$ports = @($Port, ($Port + 1), ($Port + 2))
if (8260 -in $ports -or ($listeners | Where-Object { $_.Port -in $ports -or $_.Port -eq 8260 })) {
    throw "Reserve TCP ports $Port through $($Port + 2) and a separate free port 8260."
}

$wsl = @()
if ($Distribution) { $wsl += @('--distribution', $Distribution) }
$scriptPath = Join-Path $PSScriptRoot 'run_drive.py'
$scriptLinux = wsl.exe @wsl --exec wslpath -a $scriptPath
if ($LASTEXITCODE -ne 0) { throw "WSL cannot resolve $scriptPath" }
$wsl += @('--cd', $Openpilot, '--exec', '.venv/bin/python', $scriptLinux, '--host', $CarlaHost, '--port', $Port)
if ($Cuda) { $wsl += '--cuda' }
if ($Check) { $wsl += '--test-drive' } else { $wsl += @('--frames', $Frames) }

$options = @('CarlaUnreal', '/Game/Carla/Maps/Town10HD_Opt', '-RenderOffScreen', '-nosound',
    '-unattended', '-notrace', '-quality-level=Low', '-ResX=640', '-ResY=360', "-carla-rpc-port=$Port")
$server = Start-Process -FilePath $binary -ArgumentList $options -WorkingDirectory $CarlaDirectory -WindowStyle Hidden -PassThru
try {
    Write-Host "Starting Town10HD_Opt on port $Port."
    wsl.exe @wsl
    if ($LASTEXITCODE -ne 0) { throw "The drive exited with status $LASTEXITCODE." }
}
finally {
    try {
        if (-not $server.HasExited) {
            $server.Kill()
            if (-not $server.WaitForExit(30000)) {
                Write-Host "Waiting for Windows to release CARLA process $($server.Id)."
                if (-not $server.WaitForExit(150000)) {
                    throw "CARLA process $($server.Id) did not exit within 180 seconds."
                }
            }
        }
    }
    finally {
        $server.Dispose()
    }
}
