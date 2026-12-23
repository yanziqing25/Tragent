# Runs the API, Celery worker, Celery beat, broker, and Vite on a Windows host until Ctrl+C, as
# dev.sh does elsewhere. Uses the project's .venv, or else the python on PATH, and the node on PATH.
# The infrastructure stays in Docker, started with: docker compose up -d --wait
#Requires -Version 7.3
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root

$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()

$graceSeconds = 20

function Stop-Launch([string]$Message) {
    [Console]::Error.WriteLine($Message)
    exit 1
}

function Test-Port([string]$Address, [int]$Port) {
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        return $client.ConnectAsync($Address, $Port).Wait(1000)
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

$python = "$root\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
if (-not (Get-Command $python -ErrorAction SilentlyContinue)) {
    Stop-Launch 'There is no .venv in the project, and python is not on PATH.'
}
if (-not (Get-Command node -ErrorAction SilentlyContinue)) { Stop-Launch 'node is not on PATH.' }
if (-not (Test-Path -LiteralPath "$root\frontend\node_modules\vite")) {
    Stop-Launch 'Vite is missing. Run npm ci in frontend.'
}

# The services' own settings name the infrastructure, so .env decides where each one is checked.
$endpoints = & $python -c @'
from tragent.config import load_settings

settings = load_settings()
kafka_host, _, kafka_port = settings.kafka_bootstrap_servers.split(",")[0].rpartition(":")
print("postgres", settings.postgres_host, settings.postgres_port)
print("redis", settings.redis_url.host, settings.redis_url.port)
print("kafka", kafka_host, kafka_port)
print("seaweedfs", settings.s3_endpoint_url.host, settings.s3_endpoint_url.port)
'@
if ($LASTEXITCODE -ne 0) { Stop-Launch "$python cannot load Tragent's settings." }
foreach ($endpoint in $endpoints) {
    $name, $address, $port = $endpoint -split ' '
    if (-not (Test-Port $address $port)) {
        Stop-Launch "$name is not reachable at ${address}:$port. Run: docker compose up -d --wait"
    }
}

# Vite proxies to 8000 and brokers return users to 5173, so neither port can move.
$listeners = Get-NetTCPConnection -State Listen -LocalPort 8000, 5173 -ErrorAction SilentlyContinue
foreach ($listener in $listeners) {
    $holder = Get-Process -Id $listener.OwningProcess -ErrorAction SilentlyContinue
    Stop-Launch "Port $($listener.LocalPort) is already in use by $($holder.Name) ($($holder.Id))."
}

# A second broker would fight over each Gateway's clientId, and a second beat would double the
# morning's deployments.
$services = 'tragent\.api\.app:create_app|-A tragent\.worker|tragent\.trading\.broker'
$running = Get-CimInstance Win32_Process -Filter "Name LIKE 'python%' OR Name LIKE 'celery%' OR Name LIKE 'uvicorn%'" |
    Where-Object CommandLine -Match $services
if ($running) { Stop-Launch "Already running on the host: $($running.ProcessId -join ', ')" }
$containers = docker ps --format '{{.Names}}' 2>$null |
    Where-Object { $_ -match '^tragent-(api|worker|beat|broker)-\d+$' }
if ($containers) { Stop-Launch "Already running in Docker: $($containers -join ', ')" }

# Windows delivers Ctrl+C to a whole console, not to one process, and uvicorn reloads with it. Each
# Python service therefore runs as `python -m` would on a hidden console of its own, and presses
# Ctrl+C there itself once this script releases the mutex, or dies and abandons it.
$mutexName = "tragent-dev-$PID"
$mutex = [System.Threading.Mutex]::new($true, $mutexName)
$module = @'
import os, runpy, signal, sys, threading
import win32api, win32con, win32event

# A background shell can pass on that it ignores Ctrl+C.
win32api.SetConsoleCtrlHandler(None, False)
# uvicorn sends its reload to its child's ID, where it never arrives, so that goes to the console.
kill = os.kill
os.kill = lambda pid, sig: kill(0 if sig == signal.CTRL_C_EVENT else pid, sig)
mutex = win32event.OpenMutex(win32con.SYNCHRONIZE, False, sys.argv.pop(1))

def stop_with_script():
    win32event.WaitForSingleObject(mutex, win32event.INFINITE)
    win32event.ReleaseMutex(mutex)
    os.kill(0, signal.CTRL_C_EVENT)

threading.Thread(target=stop_with_script, daemon=True).start()
try:
    runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
except KeyboardInterrupt:
    sys.exit(130)
'@

$processes = [ordered]@{}
$outputs = [System.Collections.Generic.List[hashtable]]::new()

function Start-Child([string]$Name, [int]$Color, [string]$File, [string[]]$Arguments, [switch]$Hidden) {
    $start = [System.Diagnostics.ProcessStartInfo]::new($File, $Arguments)
    $start.CreateNoWindow = $Hidden
    $start.RedirectStandardOutput = $start.RedirectStandardError = $true
    $start.StandardOutputEncoding = $start.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    $process = [System.Diagnostics.Process]::Start($start)
    $processes[$Name] = $process
    $tag = "`e[${Color}m$($Name.PadRight(6))|`e[0m "
    foreach ($reader in $process.StandardOutput, $process.StandardError) {
        $outputs.Add(@{ Tag = $tag; Reader = $reader; Line = $reader.ReadLineAsync() })
    }
}

function Start-Module([string]$Name, [int]$Color, [string[]]$Arguments) {
    Start-Child $Name $Color $python (@('-c', $module, $mutexName) + $Arguments) -Hidden
}

function Write-Outputs {
    foreach ($output in $outputs) {
        while ($output.Line.IsCompleted -and $null -ne $output.Line.Result) {
            [Console]::WriteLine($output.Tag + $output.Line.Result)
            $output.Line = $output.Reader.ReadLineAsync()
        }
    }
}

try {
    # A study's event stream stays open until the study ends, so a reload does not wait for it.
    Start-Module api 36 uvicorn, tragent.api.app:create_app, --factory, --reload, --reload-dir, src, --timeout-graceful-shutdown, 3
    Start-Module worker 33 celery, -A, tragent.worker, worker, --loglevel=info
    Start-Module beat 35 celery, -A, tragent.worker, beat, --loglevel=info
    Start-Module broker 32 tragent.trading.broker
    # Vite shares this console, so Ctrl+C and closing the terminal end it too.
    Start-Child web 34 node "$root\frontend\node_modules\vite\bin\vite.js", "$root\frontend", --strictPort

    # The services only work together, so losing one stops them all.
    do {
        Start-Sleep -Milliseconds 100
        Write-Outputs
        $exited = $processes.Keys.Where({ $processes[$_].HasExited }, 'First')
    } until ($exited)
    [Console]::Error.WriteLine(
        "$exited exited with status $($processes["$exited"].ExitCode). Stopping the others.")
    exit 1
} finally {
    $mutex.ReleaseMutex()
    # Vite has nothing to finish, and does not watch the mutex.
    if ($processes['web']) { $processes['web'].Kill() }
    $deadline = [DateTime]::Now.AddSeconds($graceSeconds)
    while ([DateTime]::Now -lt $deadline -and $processes.Values.Where({ -not $_.HasExited })) {
        [System.Threading.Thread]::Sleep(100)
        Write-Outputs
    }
    $processes.Values.Where({ -not $_.HasExited }).ForEach({ $_.Kill($true) })
    Write-Outputs
}
