param(
    [ValidateSet('start','resume','status','monitor','stop','gdwcheck')]
    [string]$Action = 'start',

    [string]$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path,
    [string]$ScriptPath = '',
    [string]$PythonExe = '',
    [string]$RunRoot = '',

    [int]$Epochs = 240,
    [int]$BlockSize = 20,
    [int]$TrainChunksPerEpoch = 24,
    [int]$LocalWarmupDays = 365,
    [int]$EvalWarmupDays = 365,
    [int]$MinValidObsPerChunk = 30,

    [int]$LSTMHiddenSize = 64,
    [int]$TokenDim = 10,
    [int]$PrototypeCount = 5,
    [int]$StaticEncoderHidden = 96,
    [double]$LearningRate = 0.004,
    [double]$MinLR = 0.00001,
    [double]$WeightDecay = 0.0001,
    [double]$GradClip = 1.0,
    [double]$GatePriorWeight = 0.008,
    [double]$BasinScoreStdPenalty = 0.08,

    [string]$DynamicLuccPath = 'D:\data.etc\GIS\CLCD_subbasin_lucc_fraction\all_basins_clcd_lucc_fraction_yearly_wide.csv',
    [ValidateSet('step','linear')]
    [string]$DynamicLuccMode = 'linear',
    [switch]$DisableDynamicLucc,
    [switch]$AllowMissingDynamicLucc,

    [double]$DynVegCmaxCoef = 0.30,
    [double]$DynForestCmaxCoef = 0.20,
    [double]$DynImpervCmaxCoef = 0.18,
    [double]$DynImpervDirectCoef = 0.35,
    [double]$DynBarrenDirectCoef = 0.10,
    [double]$DynForestDirectCoef = 0.06,
    [double]$DynWaterEtCoef = 0.08,

    [switch]$DisableGdwReservoir,
    [switch]$RequireGdwReservoir,
    [switch]$AllowZeroGdw,
    [switch]$AllowZeroGdwCache,
    [switch]$RefreshGdwCache,
    [string]$GdwRootDir = 'D:\data.etc\GDW_v1_0_shp\GDW_v1_0_shp',
    [string]$GdwBarriersShpPath = '',
    [string]$GdwBarriersTxtPath = '',
    [string]$GdwReservoirsShpPath = '',
    [string]$GdwCacheDir = 'D:\data.etc\GIS\GDW_reservoir_cache_albers_v8',
    [int]$GdwQualityMax = 4,
    [double]$GdwPointToleranceM = 2500.0,
    [double]$GdwBBoxPadDeg = 0.08,
    [string]$GdwDistanceCrs = 'AUTO',
    [string]$SubbasinCrsOverride = '',
    [string]$JinshaSubbasinCrsOverride = '',
    [string]$JialingSubbasinCrsOverride = '',
    [string]$XiangSubbasinCrsOverride = '',
    [switch]$DisableGdwYearDynamicSignal,
    [switch]$GdwUnknownYearInactive,
    [switch]$DisableGdwPointOnlyBarriers,
    [switch]$SkipGdwDependencyCheck,
    [double]$GdwCaptureCoef = 0.35,
    [double]$GdwMaxCaptureFrac = 0.45,
    [double]$GdwReleaseRate = 0.045,
    [double]$GdwReleaseAnomCoef = 0.35,
    [double]$GdwMaxReleaseRate = 0.18,
    [double]$GdwEvapCoef = 0.00,
    [double]$GdwRouteTauBoost = 0.65,
    [double]$GdwRouteXBoost = 0.15,

    [string]$JinshaSubbasinShpPath = 'D:\data.etc\YREmomicZone\jinshajiang\GIS\image\js_subbasins.shp',
    [string]$JialingSubbasinShpPath = 'D:\data.etc\YREmomicZone\jialingjiang\GIS\image\jl_subbasins.shp',
    [string]$XiangSubbasinShpPath = 'D:\data.etc\YREmomicZone\xiangjiang\GIS\image\xj_subbasins.shp',

    [ValidateSet('auto','cuda','cpu')]
    [string]$DeviceMode = 'auto',
    [double]$MaxGpuMemoryFraction = 0.70,
    [int]$TorchThreads = 8,
    [int]$OmpThreads = 8,
    [int]$MklThreads = 8,

    [switch]$DisableEarlyStopping,
    [int]$EarlyStopPatienceBlocks = 5,
    [double]$EarlyStopMinDelta = 0.0005,
    [int]$EarlyStopStartEpoch = 100,

    [int]$JinshaOutletGridcode = 303,
    [int]$JialingOutletGridcode = 146,
    [int]$XiangOutletGridcode = 7,

    [string]$JinshaQobsPath = 'D:\data.etc\YREmomicZone\jinshajiang\discharge\pingshan_discharge_2018.csv',
    [string]$JialingQobsPath = 'D:\data.etc\YREmomicZone\jialingjiang\flow\jialing__flow__2018.csv',
    [string]$XiangQobsPath = 'D:\data.etc\YREmomicZone\xiangjiang\discharge\xiangjiang_discharge_2018.csv',

    [switch]$EnablePlots,
    [ValidateSet('clean','fallback','force')]
    [string]$OpenMPSafeMode = 'fallback'
)

$ErrorActionPreference = 'Stop'

function Write-Info([string]$msg) {
    Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
}

function Resolve-Python {
    param([string]$Given)
    if ($Given -and (Test-Path $Given)) { return (Resolve-Path $Given).Path }
    $candidates = @(
        'C:\ProgramData\miniconda3\envs\hydro313\python.exe',
        'C:\ProgramData\miniconda3\envs\hydro\python.exe',
        'C:\Users\Public\miniconda3\envs\hydro313\python.exe'
    )
    foreach ($p in $candidates) { if (Test-Path $p) { return $p } }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw 'Cannot find python.exe. Pass -PythonExe "C:\path\to\python.exe".'
}

function Resolve-Script {
    param([string]$Given, [string]$ProjectDir)
    if ($Given -and (Test-Path $Given)) { return (Resolve-Path $Given).Path }
    $names = @('yangtze_tribasin_trg_dhbv_dag_lucc_gdw_reservoir_albers_v8.py')
    foreach ($name in $names) {
        $p = Join-Path $ProjectDir $name
        if (Test-Path $p) { return (Resolve-Path $p).Path }
    }
    $here = Split-Path -Parent $MyInvocation.ScriptName
    foreach ($name in $names) {
        $p2 = Join-Path $here $name
        if (Test-Path $p2) { return (Resolve-Path $p2).Path }
    }
    throw 'Cannot find yangtze_tribasin_trg_dhbv_dag_lucc_gdw_reservoir_albers_v8.py. Place it next to this .ps1 or pass -ScriptPath.'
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
    }
}

function Get-LatestRunRoot {
    param([string]$ProjectDir)
    $runsDir = Join-Path $ProjectDir 'runs'
    if (-not (Test-Path $runsDir)) { return '' }
    $runs = Get-ChildItem -Path $runsDir -Directory -Filter 'trg_dhbv_dag_lucc_gdw_albers_v8_*' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending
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


function Invoke-NativeLogged {
    param(
        [Parameter(Mandatory=$true)][string]$FilePath,
        [Parameter(Mandatory=$true)][string[]]$ArgumentList,
        [Parameter(Mandatory=$true)][string]$WorkingDirectory,
        [Parameter(Mandatory=$true)][string]$StdoutPath,
        [Parameter(Mandatory=$true)][string]$StderrPath,
        [switch]$EchoOutput
    )
    $outDir = Split-Path -Parent $StdoutPath
    $errDir = Split-Path -Parent $StderrPath
    if ($outDir) { New-Item -ItemType Directory -Path $outDir -Force | Out-Null }
    if ($errDir) { New-Item -ItemType Directory -Path $errDir -Force | Out-Null }
    Remove-Item $StdoutPath,$StderrPath -Force -ErrorAction SilentlyContinue

    # Start-Process keeps native stdout/stderr outside the PowerShell error stream. This is
    # essential for Windows PowerShell 5.1, where `2>&1` plus ErrorActionPreference=Stop can
    # turn harmless Python warnings into terminating NativeCommandError records.
    $proc = Start-Process -FilePath $FilePath `
        -ArgumentList $ArgumentList `
        -WorkingDirectory $WorkingDirectory `
        -RedirectStandardOutput $StdoutPath `
        -RedirectStandardError $StderrPath `
        -PassThru -Wait -NoNewWindow

    if ($EchoOutput) {
        if (Test-Path $StdoutPath) {
            Get-Content -Path $StdoutPath -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
        }
        if (Test-Path $StderrPath) {
            Get-Content -Path $StderrPath -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
        }
    }
    return [int]$proc.ExitCode
}

if (-not (Test-Path $ProjectDir)) { New-Item -ItemType Directory -Path $ProjectDir -Force | Out-Null }

if ($Action -in @('start','gdwcheck')) {
    $timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    if (-not $RunRoot) { $RunRoot = Join-Path (Join-Path $ProjectDir 'runs') "trg_dhbv_dag_lucc_gdw_albers_v8_$timestamp" }
    $ResumeFlag = '0'
} elseif ($Action -eq 'resume') {
    if (-not $RunRoot) { $RunRoot = Get-LatestRunRoot -ProjectDir $ProjectDir }
    if (-not $RunRoot) { throw 'No previous Albers-v8 dynamic-LUCC-GDW run found. Use -Action start first.' }
    $ResumeFlag = '1'
} else {
    if (-not $RunRoot) { $RunRoot = Get-LatestRunRoot -ProjectDir $ProjectDir }
    if (-not $RunRoot) { throw 'No Albers-v8 dynamic-LUCC-GDW run found.' }
}

$paths = Get-RunPaths -Root $RunRoot

if ($Action -eq 'status') {
    Write-Info "RunRoot: $($paths.RunRoot)"
    if (Test-Path $paths.PidFile) {
        $pidText = (Get-Content $paths.PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($pidText) {
            $proc = Get-Process -Id ([int]$pidText) -ErrorAction SilentlyContinue
            if ($proc) { Write-Info "Python RUNNING PID=$pidText RAM=$([math]::Round($proc.WorkingSet64/1MB,1))MB CPU=$([math]::Round($proc.CPU,1))s" }
            else { Write-Info "Python NOT RUNNING. Last PID=$pidText" }
        }
    } else { Write-Info 'No python pid file.' }
    if (Test-Path $paths.StatusFile) { Get-Content $paths.StatusFile -ErrorAction SilentlyContinue }
    Show-Tail -Path $paths.RunLog -N 40
    Show-Tail -Path $paths.Stderr -N 20
    exit 0
}

if ($Action -eq 'monitor') {
    Write-Info "Monitoring run: $($paths.RunRoot). Press Ctrl+C to exit monitor only."
    while ($true) {
        Clear-Host
        Write-Info "RunRoot: $($paths.RunRoot)"
        if (Test-Path $paths.PidFile) {
            $pidText = (Get-Content $paths.PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
            if ($pidText) {
                $proc = Get-Process -Id ([int]$pidText) -ErrorAction SilentlyContinue
                if ($proc) { Write-Info "Python RUNNING PID=$pidText RAM=$([math]::Round($proc.WorkingSet64/1MB,1))MB" }
                else { Write-Info "Python NOT RUNNING. Last PID=$pidText" }
            }
        }
        if (Test-Path $paths.StatusFile) { Get-Content $paths.StatusFile -ErrorAction SilentlyContinue }
        Show-Tail -Path $paths.RunLog -N 40
        Show-Tail -Path $paths.Stderr -N 12
        Start-Sleep -Seconds 10
    }
}

if ($Action -eq 'stop') {
    New-Item -ItemType Directory -Path $paths.Status -Force | Out-Null
    Set-Content -Path $paths.StopFlag -Value "stop requested at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding UTF8
    Write-Info "Stop flag written: $($paths.StopFlag)"
    exit 0
}

# start/resume
$PythonExe = Resolve-Python -Given $PythonExe
$ScriptPath = Resolve-Script -Given $ScriptPath -ProjectDir $ProjectDir
foreach ($p in @($paths.Outputs, $paths.Checkpoints, $paths.Logs, $paths.Status)) { New-Item -ItemType Directory -Path $p -Force | Out-Null }
if (Test-Path $paths.StopFlag) { Remove-Item $paths.StopFlag -Force -ErrorAction SilentlyContinue }

# Runtime safety and reproducibility environment.
$env:RUN_ROOT = $paths.RunRoot
$env:OUT_DIR = $paths.Outputs
$env:CHECKPOINT_DIR = $paths.Checkpoints
$env:LOG_DIR = $paths.Logs
$env:STATUS_DIR = $paths.Status
$env:STOP_FLAG_PATH = $paths.StopFlag
$env:RESUME = $ResumeFlag

$env:EPOCHS = "$Epochs"
$env:BLOCK_SIZE = "$BlockSize"
$env:CHECKPOINT_EVERY = "$BlockSize"
$env:TRAIN_CHUNKS_PER_EPOCH = "$TrainChunksPerEpoch"
$env:LOCAL_WARMUP_DAYS = "$LocalWarmupDays"
$env:EVAL_WARMUP_DAYS = "$EvalWarmupDays"
$env:MIN_VALID_OBS_PER_CHUNK = "$MinValidObsPerChunk"
$env:LSTM_HIDDEN_SIZE = "$LSTMHiddenSize"
$env:TOKEN_DIM = "$TokenDim"
$env:PROTOTYPE_COUNT = "$PrototypeCount"
$env:STATIC_ENCODER_HIDDEN = "$StaticEncoderHidden"
$env:LEARNING_RATE = "$LearningRate"
$env:MIN_LR = "$MinLR"
$env:WEIGHT_DECAY = "$WeightDecay"
$env:GRAD_CLIP = "$GradClip"
$env:W_GATE_PRIOR = "$GatePriorWeight"
$env:BASIN_SCORE_STD_PENALTY = "$BasinScoreStdPenalty"
$env:MAX_GPU_MEMORY_FRACTION = "$MaxGpuMemoryFraction"
$env:DEVICE_MODE = "$DeviceMode"
$env:PLOT_OUTPUTS = $(if ($EnablePlots) { '1' } else { '0' })

$env:USE_DYNAMIC_LUCC = $(if ($DisableDynamicLucc) { '0' } else { '1' })
$env:DYNAMIC_LUCC_REQUIRED = $(if ($AllowMissingDynamicLucc) { '0' } else { '1' })
$env:DYNAMIC_LUCC_MODE = "$DynamicLuccMode"
$env:DYNAMIC_LUCC_PATH = $DynamicLuccPath
$env:DYN_VEG_CMAX_COEF = "$DynVegCmaxCoef"
$env:DYN_FOREST_CMAX_COEF = "$DynForestCmaxCoef"
$env:DYN_IMPERV_CMAX_COEF = "$DynImpervCmaxCoef"
$env:DYN_IMPERV_DIRECT_COEF = "$DynImpervDirectCoef"
$env:DYN_BARREN_DIRECT_COEF = "$DynBarrenDirectCoef"
$env:DYN_FOREST_DIRECT_COEF = "$DynForestDirectCoef"
$env:DYN_WATER_ET_COEF = "$DynWaterEtCoef"

$env:USE_GDW_RESERVOIR = $(if ($DisableGdwReservoir) { '0' } else { '1' })
$gdwRequired = $(if ($AllowZeroGdw) { '0' } else { '1' })
if ($RequireGdwReservoir) { $gdwRequired = '1' }
$env:GDW_RESERVOIR_REQUIRED = $gdwRequired
$env:GDW_FAIL_IF_ZERO = $gdwRequired
$env:GDW_ALLOW_ZERO_CACHE = $(if ($AllowZeroGdwCache) { '1' } else { '0' })
$env:GDW_REFRESH_CACHE = $(if ($RefreshGdwCache -or $Action -eq 'gdwcheck') { '1' } else { '0' })
$env:GDW_PREFLIGHT_ONLY = $(if ($Action -eq 'gdwcheck') { '1' } else { '0' })
$env:GDW_ROOT_DIR = $GdwRootDir
if (-not $GdwBarriersShpPath) { $GdwBarriersShpPath = Join-Path $GdwRootDir 'GDW_barriers_v1_0.shp' }
if (-not $GdwBarriersTxtPath) { $GdwBarriersTxtPath = Join-Path $GdwRootDir 'GDW_barriers_v1_0.txt' }
if (-not $GdwReservoirsShpPath) { $GdwReservoirsShpPath = Join-Path $GdwRootDir 'GDW_reservoirs_v1_0.shp' }
$env:GDW_BARRIERS_SHP_PATH = $GdwBarriersShpPath
$env:GDW_BARRIERS_TXT_PATH = $GdwBarriersTxtPath
$env:GDW_RESERVOIRS_SHP_PATH = $GdwReservoirsShpPath
$env:GDW_CACHE_DIR = $GdwCacheDir
$env:GDW_QUALITY_MAX = "$GdwQualityMax"
$env:GDW_POINT_TOLERANCE_M = "$GdwPointToleranceM"
$env:GDW_BBOX_PAD_DEG = "$GdwBBoxPadDeg"
$env:GDW_DISTANCE_CRS = $GdwDistanceCrs
$env:GDW_SUBBASIN_CRS_OVERRIDE = $SubbasinCrsOverride
$env:JINSHA_SUBBASIN_CRS_OVERRIDE = $JinshaSubbasinCrsOverride
$env:JIALING_SUBBASIN_CRS_OVERRIDE = $JialingSubbasinCrsOverride
$env:XIANGJIANG_SUBBASIN_CRS_OVERRIDE = $XiangSubbasinCrsOverride
$env:GDW_USE_LONG_RIV_XY = '1'
$env:GDW_USE_YEAR_DYNAMIC_SIGNAL = $(if ($DisableGdwYearDynamicSignal) { '0' } else { '1' })
$env:GDW_UNKNOWN_YEAR_ACTIVE = $(if ($GdwUnknownYearInactive) { '0' } else { '1' })
$env:GDW_INCLUDE_POINT_ONLY_BARRIERS = $(if ($DisableGdwPointOnlyBarriers) { '0' } else { '1' })
$env:GDW_RES_CAPTURE_COEF = "$GdwCaptureCoef"
$env:GDW_RES_MAX_CAPTURE_FRAC = "$GdwMaxCaptureFrac"
$env:GDW_RES_RELEASE_RATE = "$GdwReleaseRate"
$env:GDW_RES_RELEASE_ANOM_COEF = "$GdwReleaseAnomCoef"
$env:GDW_RES_MAX_RELEASE_RATE = "$GdwMaxReleaseRate"
$env:GDW_RES_EVAP_COEF = "$GdwEvapCoef"
$env:GDW_RES_ROUTE_TAU_BOOST = "$GdwRouteTauBoost"
$env:GDW_RES_ROUTE_X_BOOST = "$GdwRouteXBoost"
$env:JINSHA_SUBBASIN_SHP_PATH = $JinshaSubbasinShpPath
$env:JIALING_SUBBASIN_SHP_PATH = $JialingSubbasinShpPath
$env:XIANG_SUBBASIN_SHP_PATH = $XiangSubbasinShpPath

$env:EARLY_STOPPING = $(if ($DisableEarlyStopping) { '0' } else { '1' })
$env:EARLY_STOP_PATIENCE = "$EarlyStopPatienceBlocks"
$env:EARLY_STOP_MIN_DELTA = "$EarlyStopMinDelta"
$env:EARLY_STOP_START_EPOCH = "$EarlyStopStartEpoch"

$env:JINSHA_OUTLET_GRIDCODE = "$JinshaOutletGridcode"
$env:JIALING_OUTLET_GRIDCODE = "$JialingOutletGridcode"
$env:XIANG_OUTLET_GRIDCODE = "$XiangOutletGridcode"
$env:JINSHA_QOBS_PATH = $JinshaQobsPath
$env:JIALING_QOBS_PATH = $JialingQobsPath
$env:XIANG_QOBS_PATH = $XiangQobsPath

$env:TORCH_NUM_THREADS = "$TorchThreads"
$env:OMP_NUM_THREADS = "$OmpThreads"
$env:MKL_NUM_THREADS = "$MklThreads"
$env:NUMEXPR_NUM_THREADS = "$OmpThreads"
$env:NUMEXPR_MAX_THREADS = "$OmpThreads"
$env:OMP_WAIT_POLICY = 'PASSIVE'
$env:KMP_BLOCKTIME = '0'
$env:KMP_WARNINGS = '0'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
if ($OpenMPSafeMode -in @('fallback','force')) { $env:ALLOW_KMP_DUPLICATE_RUNTIME = '1' } else { $env:ALLOW_KMP_DUPLICATE_RUNTIME = '0' }
if ($OpenMPSafeMode -eq 'force') { $env:KMP_DUPLICATE_LIB_OK = 'TRUE' }

# Fail before a multi-hour training run if the GDW environment is not usable.
if ($env:USE_GDW_RESERVOIR -eq '1') {
    if (-not (Test-Path $GdwBarriersShpPath) -and -not (Test-Path $GdwBarriersTxtPath)) {
        throw "Neither GDW barrier source exists: $GdwBarriersShpPath ; $GdwBarriersTxtPath"
    }
    if (-not (Test-Path $GdwReservoirsShpPath)) {
        Write-Warning "GDW reservoir polygon layer is missing: $GdwReservoirsShpPath. Point-based matching can still run, but polygon-overlap fallback will be unavailable."
    }
    foreach ($subPath in @($JinshaSubbasinShpPath, $JialingSubbasinShpPath, $XiangSubbasinShpPath)) {
        if (-not (Test-Path $subPath)) { throw "Subbasin shapefile not found: $subPath" }
    }
    if (-not $SkipGdwDependencyCheck) {
        $depOut = Join-Path $paths.Logs 'gdw_dependency_stdout.txt'
        $depErr = Join-Path $paths.Logs 'gdw_dependency_stderr.txt'
        $depCode = "import geopandas, shapely, pyproj; print('GDW GIS dependencies:', geopandas.__version__, shapely.__version__, pyproj.__version__)"
        $depExit = Invoke-NativeLogged -FilePath $PythonExe `
            -ArgumentList @('-c', "`"$depCode`"") `
            -WorkingDirectory $ProjectDir -StdoutPath $depOut -StderrPath $depErr -EchoOutput
        if ($depExit -ne 0) {
            throw "The selected training Python lacks geopandas/shapely/pyproj. See $depErr"
        }
    }
}

Write-Info "Python: $PythonExe"
Write-Info "Script: $ScriptPath"
Write-Info "RunRoot: $($paths.RunRoot)"
Write-Info "Dynamic LUCC: path=$DynamicLuccPath mode=$DynamicLuccMode use=$($env:USE_DYNAMIC_LUCC) required=$($env:DYNAMIC_LUCC_REQUIRED)"
Write-Info "Global Dam Watch: barriers=$GdwBarriersShpPath txt=$GdwBarriersTxtPath cache=$GdwCacheDir use=$($env:USE_GDW_RESERVOIR) required=$($env:GDW_RESERVOIR_REQUIRED) tolerance=$GdwPointToleranceM m bboxPad=$GdwBBoxPadDeg degree preflight=$($env:GDW_PREFLIGHT_ONLY)"

$argList = @('-u', "`"$ScriptPath`"")
if ($Action -eq 'gdwcheck') {
    Write-Info 'Running GDW mapping preflight in the foreground; no model training will start.'
    $exitCode = Invoke-NativeLogged -FilePath $PythonExe -ArgumentList $argList `
        -WorkingDirectory $ProjectDir -StdoutPath $paths.Stdout -StderrPath $paths.Stderr -EchoOutput
    if ($exitCode -ne 0) {
        Show-Tail -Path $paths.RunLog -N 100
        Show-Tail -Path $paths.Stdout -N 100
        Show-Tail -Path $paths.Stderr -N 100
        throw "GDW preflight failed with exit code $exitCode. Inspect $($paths.Outputs) and $GdwCacheDir."
    }
    Write-Info "GDW preflight succeeded. Summary: $(Join-Path $paths.Outputs 'gdw_preflight_summary.csv')"
    Show-Tail -Path $paths.RunLog -N 80
    exit 0
}

$proc = Start-Process -FilePath $PythonExe -ArgumentList $argList -WorkingDirectory $ProjectDir -RedirectStandardOutput $paths.Stdout -RedirectStandardError $paths.Stderr -PassThru -WindowStyle Hidden
Set-Content -Path $paths.PidFile -Value $proc.Id -Encoding ASCII
Write-Info "Started PID=$($proc.Id). Logs: $($paths.RunLog), stdout: $($paths.Stdout), stderr: $($paths.Stderr)"
Write-Info "Use: powershell -ExecutionPolicy Bypass -File .\run_yangtze_tribasin_trg_dhbv_dag_lucc_gdw_reservoir_albers_v8.ps1 -Action monitor -RunRoot `"$RunRoot`""
