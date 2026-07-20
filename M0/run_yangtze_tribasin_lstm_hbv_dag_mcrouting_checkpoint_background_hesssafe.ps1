param(
    [ValidateSet('start','resume','status','monitor','stop')]
    [string]$Action = 'start',

    [string]$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path,
    [string]$ScriptPath = '',
    [string]$PythonExe = '',
    [string]$RunRoot = '',

    [int]$Epochs = 200,
    [int]$BlockSize = 20,
    [int]$CheckpointEvery = 20,
    [int]$TrainChunksPerEpoch = 20,
    [int]$LocalWarmupDays = 180,
    [int]$EvalWarmupDays = 365,
    [int]$MinValidObsPerChunk = 30,

    [int]$LSTMHiddenSize = 48,
    [int]$BasinEmbedDim = 4,
    [double]$LearningRate = 0.006,
    [double]$MinLR = 0.00001,
    [double]$WeightDecay = 0.0001,
    [double]$GradClip = 1.0,

    [double]$MaxGpuMemoryFraction = 0.65,
    [int]$TorchThreads = 8,
    [int]$OmpThreads = 8,
    [int]$MklThreads = 8,

    [switch]$DisableEarlyStopping,
    [int]$EarlyStopPatienceBlocks = 4,
    [double]$EarlyStopMinDelta = 0.0005,
    [int]$EarlyStopStartEpoch = 80,

    [ValidateSet('auto','cuda','cpu')]
    [string]$DeviceMode = 'auto',

    [int]$JinshaOutletGridcode = 303,
    [int]$JialingOutletGridcode = 146,
    [int]$XiangOutletGridcode = 7,

    [string]$JialingQobsPath = 'D:\data.etc\YREmomicZone\jialingjiang\flow\jialing__flow__2018.csv',
    [string]$XiangQobsPath = 'D:\data.etc\YREmomicZone\xiangjiang\discharge\xiangjiang_discharge_2018.csv',
    [string]$JinshaQobsPath = '',

    [switch]$EnablePlots,
    [switch]$DisableWatchdog,
    [int]$GpuTempLimitC = 86,
    [int]$GpuMemoryLimitMB = 6800,
    [int]$SystemMemoryLimitPercent = 90,
    [int]$WatchdogIntervalSeconds = 60
)

$ErrorActionPreference = 'Stop'

function Write-Info([string]$msg) {
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
}

function Resolve-Python {
    param([string]$Given)
    if ($Given -and (Test-Path $Given)) { return (Resolve-Path $Given).Path }
    $candidates = @(
        'C:\ProgramData\miniconda3\envs\hydro313\python.exe'
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) { return $p }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw 'Cannot find python.exe. Pass -PythonExe "C:\path\to\python.exe".'
}

function Resolve-Script {
    param([string]$Given, [string]$ProjectDir)
    if ($Given -and (Test-Path $Given)) { return (Resolve-Path $Given).Path }
    $names = @('yangtze_tribasin_lstm_hbv_dag_mcrouting_calibrate_hesssafe.py')
    foreach ($name in $names) {
        $p = Join-Path $ProjectDir $name
        if (Test-Path $p) { return (Resolve-Path $p).Path }
    }
    $here = Split-Path -Parent $MyInvocation.ScriptName
    foreach ($name in $names) {
        $p2 = Join-Path $here $name
        if (Test-Path $p2) { return (Resolve-Path $p2).Path }
    }
    throw 'Cannot find the publication M0 script. Place it next to this .ps1 or pass -ScriptPath.'
}

function Get-LatestRunRoot {
    param([string]$ProjectDir)
    $runsDir = Join-Path $ProjectDir 'runs'
    if (-not (Test-Path $runsDir)) { return '' }
    $runs = Get-ChildItem -Path $runsDir -Directory -Filter 'yangtze_tribasin_lstm_hbv_dag_mcrouting_*' -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending
    if ($runs.Count -eq 0) { return '' }
    return $runs[0].FullName
}

function Show-Tail {
    param([string]$Path, [int]$N = 40)
    if (Test-Path $Path) {
        Write-Host "----- tail: $Path -----"
        Get-Content -Path $Path -Tail $N -ErrorAction SilentlyContinue
    }
}

function Get-RunPaths {
    param([string]$Root)
    return [ordered]@{
        RunRoot = $Root
        Outputs = Join-Path $Root 'outputs'
        Checkpoints = Join-Path $Root 'checkpoints'
        Logs = Join-Path $Root 'logs'
        Status = Join-Path $Root 'status'
        Stdout = Join-Path (Join-Path $Root 'logs') 'stdout.txt'
        Stderr = Join-Path (Join-Path $Root 'logs') 'stderr.txt'
        RunLog = Join-Path (Join-Path $Root 'logs') 'run_log.txt'
        StatusFile = Join-Path (Join-Path $Root 'status') 'status.txt'
        StopFlag = Join-Path (Join-Path $Root 'status') 'STOP_REQUESTED.flag'
        PidFile = Join-Path (Join-Path $Root 'status') 'python.pid'
        WatchdogPidFile = Join-Path (Join-Path $Root 'status') 'watchdog.pid'
        WatchdogLog = Join-Path (Join-Path $Root 'logs') 'watchdog_log.txt'
    }
}

if (-not (Test-Path $ProjectDir)) {
    New-Item -ItemType Directory -Path $ProjectDir -Force | Out-Null
}

if ($Action -eq 'start') {
    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    if (-not $RunRoot) {
        $RunRoot = Join-Path (Join-Path $ProjectDir 'runs') "yangtze_tribasin_lstm_hbv_dag_mcrouting_$timestamp"
    }
    $ResumeFlag = '0'
} elseif ($Action -eq 'resume') {
    if (-not $RunRoot) { $RunRoot = Get-LatestRunRoot -ProjectDir $ProjectDir }
    if (-not $RunRoot) { throw 'No previous run found. Use -Action start first.' }
    $ResumeFlag = '1'
} elseif ($Action -in @('status','monitor','stop')) {
    if (-not $RunRoot) { $RunRoot = Get-LatestRunRoot -ProjectDir $ProjectDir }
    if (-not $RunRoot) { throw 'No run found.' }
}

$paths = Get-RunPaths -Root $RunRoot

if ($Action -eq 'status') {
    Write-Info "RunRoot: $($paths.RunRoot)"
    if (Test-Path $paths.PidFile) {
        $pidText = (Get-Content $paths.PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($pidText) {
            $proc = Get-Process -Id ([int]$pidText) -ErrorAction SilentlyContinue
            if ($proc) {
                Write-Info "Python process: RUNNING PID=$pidText CPU=$([math]::Round($proc.CPU,2))s RAM=$([math]::Round($proc.WorkingSet64/1MB,1))MB"
            } else {
                Write-Info "Python process: NOT RUNNING. Last PID=$pidText"
            }
        }
    } else {
        Write-Info 'No python pid file.'
    }
    if (Test-Path $paths.WatchdogPidFile) {
        $wdPid = (Get-Content $paths.WatchdogPidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($wdPid) {
            $wd = Get-Process -Id ([int]$wdPid) -ErrorAction SilentlyContinue
            if ($wd) { Write-Info "Watchdog: RUNNING PID=$wdPid" } else { Write-Info "Watchdog: NOT RUNNING. Last PID=$wdPid" }
        }
    }
    if (Test-Path $paths.StatusFile) { Get-Content $paths.StatusFile -ErrorAction SilentlyContinue }
    Show-Tail -Path $paths.RunLog -N 35
    Show-Tail -Path $paths.WatchdogLog -N 10
    Show-Tail -Path $paths.Stderr -N 20
    exit 0
}

if ($Action -eq 'monitor') {
    Write-Info "Monitoring run: $($paths.RunRoot)"
    Write-Info 'Press Ctrl+C to exit monitor only; the model keeps running.'
    while ($true) {
        Clear-Host
        Write-Info "RunRoot: $($paths.RunRoot)"
        if (Test-Path $paths.PidFile) {
            $pidText = (Get-Content $paths.PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
            $proc = if ($pidText) { Get-Process -Id ([int]$pidText) -ErrorAction SilentlyContinue } else { $null }
            if ($proc) { Write-Info "Python RUNNING PID=$pidText RAM=$([math]::Round($proc.WorkingSet64/1MB,1))MB" } else { Write-Info "Python NOT RUNNING. Last PID=$pidText" }
        }
        if (Test-Path $paths.StatusFile) { Get-Content $paths.StatusFile -ErrorAction SilentlyContinue }
        Show-Tail -Path $paths.RunLog -N 35
        Show-Tail -Path $paths.WatchdogLog -N 8
        Show-Tail -Path $paths.Stderr -N 10
        Start-Sleep -Seconds 10
    }
}

if ($Action -eq 'stop') {
    New-Item -ItemType Directory -Path $paths.Status -Force | Out-Null
    Set-Content -Path $paths.StopFlag -Value "stop requested at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding UTF8
    Write-Info "Stop flag written: $($paths.StopFlag)"
    if (Test-Path $paths.PidFile) {
        $pidText = (Get-Content $paths.PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($pidText) {
            $proc = Get-Process -Id ([int]$pidText) -ErrorAction SilentlyContinue
            if ($proc) {
                Write-Info "Waiting up to 30 seconds for graceful Python shutdown PID=$pidText..."
                $proc.WaitForExit(30000)
                $proc = Get-Process -Id ([int]$pidText) -ErrorAction SilentlyContinue
                if ($proc) {
                    Write-Info "Force stopping Python PID=$pidText"
                    Stop-Process -Id ([int]$pidText) -Force -ErrorAction SilentlyContinue
                }
            }
        }
    }
    if (Test-Path $paths.WatchdogPidFile) {
        $wdPid = (Get-Content $paths.WatchdogPidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($wdPid) {
            Stop-Process -Id ([int]$wdPid) -Force -ErrorAction SilentlyContinue
        }
    }
    exit 0
}

# start / resume
$py = Resolve-Python -Given $PythonExe
$script = Resolve-Script -Given $ScriptPath -ProjectDir $ProjectDir
foreach ($d in @($paths.RunRoot, $paths.Outputs, $paths.Checkpoints, $paths.Logs, $paths.Status)) {
    New-Item -ItemType Directory -Path $d -Force | Out-Null
}
if (Test-Path $paths.StopFlag) { Remove-Item $paths.StopFlag -Force -ErrorAction SilentlyContinue }

$env:RUN_ROOT = $paths.RunRoot
$env:OUT_DIR = $paths.Outputs
$env:CHECKPOINT_DIR = $paths.Checkpoints
$env:LOG_DIR = $paths.Logs
$env:STATUS_DIR = $paths.Status
$env:STOP_FLAG_PATH = $paths.StopFlag
$env:RESUME = $ResumeFlag
$env:EPOCHS = [string]$Epochs
$env:BLOCK_SIZE = [string]$BlockSize
$env:CHECKPOINT_EVERY = [string]$CheckpointEvery
$env:TRAIN_CHUNKS_PER_EPOCH = [string]$TrainChunksPerEpoch
$env:LOCAL_WARMUP_DAYS = [string]$LocalWarmupDays
$env:EVAL_WARMUP_DAYS = [string]$EvalWarmupDays
$env:MIN_VALID_OBS_PER_CHUNK = [string]$MinValidObsPerChunk
$env:LSTM_HIDDEN_SIZE = [string]$LSTMHiddenSize
$env:BASIN_EMBED_DIM = [string]$BasinEmbedDim
$env:LEARNING_RATE = [string]$LearningRate
$env:MIN_LR = [string]$MinLR
$env:WEIGHT_DECAY = [string]$WeightDecay
$env:GRAD_CLIP = [string]$GradClip
$env:MAX_GPU_MEMORY_FRACTION = [string]$MaxGpuMemoryFraction
$env:DEVICE_MODE = $DeviceMode
$env:JINSHA_OUTLET_GRIDCODE = [string]$JinshaOutletGridcode
if ($JialingOutletGridcode -gt 0) { $env:JIALING_OUTLET_GRIDCODE = [string]$JialingOutletGridcode } else { Remove-Item Env:JIALING_OUTLET_GRIDCODE -ErrorAction SilentlyContinue }
if ($XiangOutletGridcode -gt 0) { $env:XIANG_OUTLET_GRIDCODE = [string]$XiangOutletGridcode } else { Remove-Item Env:XIANG_OUTLET_GRIDCODE -ErrorAction SilentlyContinue }

if ($JialingQobsPath -and (Test-Path $JialingQobsPath)) {
    $env:JIALING_QOBS_PATH = (Resolve-Path $JialingQobsPath).Path
} elseif ($JialingQobsPath) {
    Write-Info "[WARN] JialingQobsPath not found before launch: $JialingQobsPath. Python will try recursive fallback."
    $env:JIALING_QOBS_PATH = $JialingQobsPath
}
if ($XiangQobsPath -and (Test-Path $XiangQobsPath)) {
    $env:XIANG_QOBS_PATH = (Resolve-Path $XiangQobsPath).Path
} elseif ($XiangQobsPath) {
    Write-Info "[WARN] XiangQobsPath not found before launch: $XiangQobsPath. Python will try recursive fallback."
    $env:XIANG_QOBS_PATH = $XiangQobsPath
}
if ($JinshaQobsPath -and (Test-Path $JinshaQobsPath)) {
    $env:JINSHA_QOBS_PATH = (Resolve-Path $JinshaQobsPath).Path
} elseif ($JinshaQobsPath) {
    Write-Info "[WARN] JinshaQobsPath not found before launch: $JinshaQobsPath. Python will try recursive fallback."
    $env:JINSHA_QOBS_PATH = $JinshaQobsPath
}
$env:EARLY_STOPPING = $(if ($DisableEarlyStopping) { '0' } else { '1' })
$env:EARLY_STOP_PATIENCE = [string]$EarlyStopPatienceBlocks
$env:EARLY_STOP_MIN_DELTA = [string]$EarlyStopMinDelta
$env:EARLY_STOP_START_EPOCH = [string]$EarlyStopStartEpoch
$env:KEEP_EPOCH_CHECKPOINTS = '0'
$env:CLEAN_LATEST_AFTER_SUCCESS = '0'
$env:STRICT_CHUNK_VALIDATION = '0'
$env:PLOT_OUTPUTS = $(if ($EnablePlots) { '1' } else { '0' })

# OpenMP/MKL safety: the Python stack may load libomp.dll and libiomp5md.dll together on Windows.
# This prevents a hard abort while keeping thread counts modest so the desktop remains responsive.
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$env:KMP_WARNINGS = '0'
$env:KMP_BLOCKTIME = '0'
$env:OMP_WAIT_POLICY = 'PASSIVE'
$env:MKL_SERVICE_FORCE_INTEL = '1'
$env:MPLBACKEND = 'Agg'

$env:OMP_NUM_THREADS = [string]$OmpThreads
$env:MKL_NUM_THREADS = [string]$MklThreads
$env:OPENBLAS_NUM_THREADS = [string]$OmpThreads
$env:NUMEXPR_NUM_THREADS = [string]$OmpThreads
$env:NUMEXPR_MAX_THREADS = [string]$OmpThreads
$env:TORCH_NUM_THREADS = [string]$TorchThreads
$env:TORCH_NUM_INTEROP_THREADS = '2'
$env:PYTHONUNBUFFERED = '1'
$env:CUDA_MODULE_LOADING = 'LAZY'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True,max_split_size_mb:128'

Write-Info "Python: $py"
Write-Info "Script: $script"
Write-Info "RunRoot: $($paths.RunRoot)"
Write-Info "RESUME=$ResumeFlag  Epochs=$Epochs  Chunks/Epoch=$TrainChunksPerEpoch  Device=$DeviceMode  GPUFrac=$MaxGpuMemoryFraction  Plots=$($env:PLOT_OUTPUTS)"

$argsList = @('-u', $script)
$proc = Start-Process -FilePath $py `
    -ArgumentList $argsList `
    -WorkingDirectory $ProjectDir `
    -RedirectStandardOutput $paths.Stdout `
    -RedirectStandardError $paths.Stderr `
    -WindowStyle Hidden `
    -PassThru

Set-Content -Path $paths.PidFile -Value $proc.Id -Encoding ASCII
Write-Info "Started three-basin LSTM-HBV-DAG-MCRouting run. Python PID=$($proc.Id)"

if (-not $DisableWatchdog) {
    $wdScript = @"
`$pidFile = '$($paths.PidFile)'
`$stopFlag = '$($paths.StopFlag)'
`$logFile = '$($paths.WatchdogLog)'
`$gpuTempLimit = $GpuTempLimitC
`$gpuMemLimit = $GpuMemoryLimitMB
`$sysMemLimit = $SystemMemoryLimitPercent
`$interval = $WatchdogIntervalSeconds
function WLog([string]`$m) { Add-Content -Path `$logFile -Value ("[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), `$m) -Encoding UTF8 }
WLog "Watchdog started. gpuTempLimit=`$gpuTempLimit C, gpuMemLimit=`$gpuMemLimit MB, systemMemLimit=`$sysMemLimit %."
while (`$true) {
    try {
        if (-not (Test-Path `$pidFile)) { WLog 'No pid file; watchdog exiting.'; break }
        `$pidText = (Get-Content `$pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if (-not `$pidText) { WLog 'Empty pid file; watchdog exiting.'; break }
        `$p = Get-Process -Id ([int]`$pidText) -ErrorAction SilentlyContinue
        if (-not `$p) { WLog "Python PID `$pidText not running; watchdog exiting."; break }
        `$os = Get-CimInstance Win32_OperatingSystem
        `$total = [double]`$os.TotalVisibleMemorySize
        `$free = [double]`$os.FreePhysicalMemory
        `$memPct = [math]::Round((1.0 - `$free / `$total) * 100.0, 1)
        if (`$memPct -ge `$sysMemLimit) {
            Set-Content -Path `$stopFlag -Value "watchdog stop: system memory `$memPct% >= `$sysMemLimit%" -Encoding UTF8
            WLog "STOP requested: system memory `$memPct% >= `$sysMemLimit%."
            break
        }
        `$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if (`$smi) {
            `$raw = & nvidia-smi --query-gpu=temperature.gpu,memory.used --format=csv,noheader,nounits 2>`$null
            if (`$raw) {
                `$parts = (`$raw | Select-Object -First 1).Split(',') | ForEach-Object { `$_.Trim() }
                if (`$parts.Count -ge 2) {
                    `$temp = [int]`$parts[0]
                    `$mem = [int]`$parts[1]
                    if (`$temp -ge `$gpuTempLimit) {
                        Set-Content -Path `$stopFlag -Value "watchdog stop: gpu temp `$temp C >= `$gpuTempLimit C" -Encoding UTF8
                        WLog "STOP requested: GPU temp `$temp C >= `$gpuTempLimit C."
                        break
                    }
                    if (`$mem -ge `$gpuMemLimit) {
                        Set-Content -Path `$stopFlag -Value "watchdog stop: gpu memory `$mem MB >= `$gpuMemLimit MB" -Encoding UTF8
                        WLog "STOP requested: GPU memory `$mem MB >= `$gpuMemLimit MB."
                        break
                    }
                    WLog "OK: systemMem=`$memPct%, gpuTemp=`$temp C, gpuMem=`$mem MB, pyRAM=`$([math]::Round(`$p.WorkingSet64/1MB,1)) MB"
                }
            }
        } else {
            WLog "OK: systemMem=`$memPct%, pyRAM=`$([math]::Round(`$p.WorkingSet64/1MB,1)) MB; nvidia-smi unavailable."
        }
    } catch {
        WLog "Watchdog warning: `$($_.Exception.Message)"
    }
    Start-Sleep -Seconds `$interval
}
"@
    $wdPath = Join-Path $paths.Status 'watchdog.ps1'
    Set-Content -Path $wdPath -Value $wdScript -Encoding UTF8
    $wd = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File', $wdPath) -WindowStyle Hidden -PassThru
    Set-Content -Path $paths.WatchdogPidFile -Value $wd.Id -Encoding ASCII
    Write-Info "Watchdog started. PID=$($wd.Id)"
}

Write-Info "Use -Action status or -Action monitor to inspect progress."
Start-Sleep -Seconds 5
$check = Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
if (-not $check) {
    Write-Info 'Python exited within 5 seconds. Diagnostics:'
    Show-Tail -Path $paths.Stderr -N 100
    Show-Tail -Path $paths.Stdout -N 60
    Show-Tail -Path $paths.RunLog -N 60
    throw 'Python process exited immediately.'
}
