# Run with PowerShell 7. The Colab CLI runs inside the default WSL distribution.
[CmdletBinding()]
param(
    [ValidatePattern('^[a-zA-Z0-9_-]+$')]
    [string]$Clip = 'galil_elion_offense_30s',
    [ValidatePattern('^[a-zA-Z0-9]+$')]
    [string]$Gpu = 'L4',
    [ValidateSet('oauth2', 'adc')]
    [string]$Auth = 'oauth2',
    [string]$Python = '',
    [switch]$BackboardCalibration,
    [switch]$PrepareOnly,
    [switch]$SaveHfToken
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Python) {
    $Python = Join-Path $root '.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $Python)) { $Python = 'python' }
}

function Invoke-WslChecked {
    & wsl.exe --exec @args
    if ($LASTEXITCODE -ne 0) {
        throw "WSL command failed (exit $LASTEXITCODE): $($args[0]) $($args[1])"
    }
}

function Convert-ToWslPath([string]$Path) {
    $linuxPath = Invoke-WslChecked wslpath -a $Path
    return $linuxPath.Trim()
}

function Invoke-Colab {
    Invoke-WslChecked bash -lc 'exec colab "$@"' colab --auth $Auth @args
}

if (-not $PrepareOnly) {
    & wsl.exe --exec true *> $null
    if ($LASTEXITCODE -ne 0) {
        throw 'A working default WSL distribution is required. Run wsl --install from administrator PowerShell and restart Windows.'
    }
    & wsl.exe --exec bash -lc 'command -v colab' *> $null
    if ($LASTEXITCODE -ne 0) {
        throw 'Colab CLI was not found in WSL. Install google-colab-cli in the default Ubuntu distribution and check its PATH.'
    }
}

$runId = "cli-$([guid]::NewGuid().ToString('N').Substring(0, 12))"
$output = Join-Path $root "outputs/colab-cli/$runId"
New-Item -ItemType Directory -Path $output | Out-Null
$archiveName = "tacticalai-source-$runId.zip"
$archive = Join-Path $root $archiveName
$driver = Join-Path $output 'driver.py'
$bundle = Join-Path $output 'results.zip'
$log = Join-Path $output 'run.log'

try {
    & (Join-Path $PSScriptRoot 'prepare_colab.ps1') -SourceOnly -ArchiveName $archiveName
    $hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    $driverArgs = @('--cli-driver', $driver, '--clip', $Clip, '--run-id', $runId, '--source-sha256', $hash)
    if ($BackboardCalibration) { $driverArgs += '--backboard-calibration' }
    & $Python (Join-Path $PSScriptRoot 'build_full_pipeline_notebook.py') @driverArgs
    if ($LASTEXITCODE -ne 0) { throw 'Could not generate the Colab driver' }
    if ($PrepareOnly) {
        Move-Item -LiteralPath $archive -Destination $output
        Write-Output "Prepared $output"
        return
    }

    $tokenDirectory = Join-Path $env:LOCALAPPDATA 'TacticalAI'
    $savedTokenPath = Join-Path $tokenDirectory 'hf-token.dpapi'
    $token = $env:HF_TOKEN
    if (-not $token -and -not $SaveHfToken -and (Test-Path -LiteralPath $savedTokenPath -PathType Leaf)) {
        $secureToken = Get-Content -LiteralPath $savedTokenPath -Raw | ConvertTo-SecureString
        $token = ConvertFrom-SecureString -SecureString $secureToken -AsPlainText
    }
    if (-not $token) {
        $secureToken = Read-Host 'Hugging Face read token for facebook/sam3' -AsSecureString
        $token = ConvertFrom-SecureString -SecureString $secureToken -AsPlainText
    }
    if (-not $token.Trim()) { throw 'A Hugging Face read token is required' }
    if ($SaveHfToken) {
        New-Item -ItemType Directory -Path $tokenDirectory -Force | Out-Null
        $secureToken = ConvertTo-SecureString -String $token.Trim() -AsPlainText -Force
        ConvertFrom-SecureString -SecureString $secureToken |
            Set-Content -LiteralPath $savedTokenPath -NoNewline
        Write-Output 'Hugging Face token saved for this Windows account.'
    }
    $archiveWsl = Convert-ToWslPath $archive
    $driverWsl = Convert-ToWslPath $driver
    $bundleWsl = Convert-ToWslPath $bundle
    $tokenFile = [System.IO.Path]::GetTempFileName()
    $tokenWsl = Convert-ToWslPath $tokenFile
    Invoke-Colab new -s $runId --gpu $Gpu
    Invoke-Colab drivemount -s $runId
    Invoke-Colab upload -s $runId $archiveWsl /content/tacticalai-source.zip
    [System.IO.File]::WriteAllText($tokenFile, $token.Trim())
    Invoke-Colab upload -s $runId $tokenWsl /content/tacticalai-hf-token
    Remove-Item -LiteralPath $tokenFile
    Invoke-Colab exec -s $runId -f $driverWsl 2>&1 |
        Tee-Object -FilePath $log
    Invoke-Colab download -s $runId /content/tacticalai-results.zip $bundleWsl
    $results = Join-Path $output 'results'
    Expand-Archive -LiteralPath $bundle -DestinationPath $results
    $inputs = Get-Content -LiteralPath (Join-Path $results 'run-inputs.json') -Raw | ConvertFrom-Json
    if ($inputs.source_sha256 -ne $hash -or $inputs.clip -ne $Clip) {
        throw 'Downloaded results do not match the requested clip and source archive'
    }
    Write-Output "Verified results: $output"
} finally {
    if ($tokenFile -and (Test-Path -LiteralPath $tokenFile)) {
        Remove-Item -LiteralPath $tokenFile
    }
    if ($tokenWsl) {
        # Also attempt cleanup if allocation or a later CLI call reported an error.
        try { Invoke-Colab stop -s $runId }
        catch { Write-Warning "Could not confirm release for $runId. Check colab sessions." }
    }
    if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive }
}
