param(
    [Parameter(Mandatory = $false)]
    [string]$Path = '.env'
)

$ErrorActionPreference = 'Stop'
$resolved = Resolve-Path -LiteralPath $Path -ErrorAction Stop
$count = 0

foreach ($rawLine in Get-Content -LiteralPath $resolved.Path) {
    $line = $rawLine.Trim()
    if (-not $line -or $line.StartsWith('#')) { continue }
    $parts = $line.Split('=', 2)
    if ($parts.Count -ne 2) {
        throw "Invalid environment line: $rawLine"
    }
    $name = $parts[0].Trim()
    $value = $parts[1].Trim().Trim('"').Trim("'")
    if ($name -notmatch '^[A-Za-z_][A-Za-z0-9_]*$') {
        throw "Invalid environment variable name: $name"
    }
    [Environment]::SetEnvironmentVariable($name, $value, 'Process')
    $count += 1
}

Write-Host "Loaded $count variables from $($resolved.Path) into the current process."
