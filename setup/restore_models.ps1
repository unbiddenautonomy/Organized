<#
Restores model files after the pull that stopped tracking them in Git.

Run once on each machine, after `git pull`:  setup\restore_models.bat

Only missing models are written. An existing model is never overwritten, even
if it differs from the committed version. Safe to run any number of times.
#>
# Windows PowerShell treats Git's stderr as an error under 'Stop', so every
# Git call below checks its exit code instead.
$ErrorActionPreference = 'Continue'

# The untracking commit, and the last commit that still contained the models.
$UntrackCommit = (& git -C $PSScriptRoot rev-parse --verify --quiet '0a4604b^{commit}')
if (-not $UntrackCommit) { $UntrackCommit = '0a4604b' }
$ModelsCommit = 'd1733fd0d9c44a5800b856387290b28e83197e29'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $Root

function Stop-Restore([string]$Message) {
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

& git rev-parse --is-inside-work-tree *> $null
if ($LASTEXITCODE -ne 0) { Stop-Restore "$Root is not a Git checkout." }

& git cat-file -e "$ModelsCommit^{commit}" 2> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Fetching the commit that holds the models...'
    & git fetch origin $ModelsCommit
    & git cat-file -e "$ModelsCommit^{commit}" 2> $null
    if ($LASTEXITCODE -ne 0) { Stop-Restore 'Could not get the commit that holds the models.' }
}

& git cat-file -e "$UntrackCommit^{commit}" 2> $null
$hasUntrack = $LASTEXITCODE -eq 0
if ($hasUntrack) {
    & git merge-base --is-ancestor $UntrackCommit HEAD
    $hasUntrack = $LASTEXITCODE -eq 0
}
if (-not $hasUntrack) { Stop-Restore 'This checkout is not updated yet. Run git pull first, then run this again.' }

$expected = [ordered]@{}
foreach ($line in (& git -c core.quotepath=off ls-tree -r --full-tree $ModelsCommit)) {
    $meta, $path = $line -split "`t", 2
    if ($path -like '*.joblib') { $expected[$path] = ($meta -split ' ')[2] }
}
if ($expected.Count -eq 0) { Stop-Restore 'No model files found in the source commit.' }

# Git's blob hash, computed directly: piping paths to git from Windows
# PowerShell can prepend a byte-order mark and corrupt the first path.
function Get-BlobHash([string]$Path) {
    $full = Join-Path $Root ($Path -replace '/', '\')
    $stream = [IO.File]::OpenRead($full)
    $sha = [Security.Cryptography.SHA1]::Create()
    try {
        $header = [Text.Encoding]::ASCII.GetBytes("blob $($stream.Length)`0")
        [void]$sha.TransformBlock($header, 0, $header.Length, $null, 0)
        $buffer = New-Object byte[] 1048576
        while (($read = $stream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            [void]$sha.TransformBlock($buffer, 0, $read, $null, 0)
        }
        [void]$sha.TransformFinalBlock($buffer, 0, 0)
        return ([BitConverter]::ToString($sha.Hash) -replace '-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
        $stream.Dispose()
    }
}

$present = @($expected.Keys | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
$missing = @($expected.Keys | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })

$different = @()
foreach ($path in $present) {
    try { $hash = Get-BlobHash $path } catch { Stop-Restore "Could not read $path : $_" }
    if ($hash -ne $expected[$path]) { $different += $path }
}

if ($missing.Count -gt 0) {
    $list = [IO.Path]::GetTempFileName()
    try {
        [IO.File]::WriteAllText($list, (($missing -join "`0") + "`0"), (New-Object Text.UTF8Encoding($false)))
        & git --literal-pathspecs restore --source=$ModelsCommit --worktree --pathspec-from-file=$list --pathspec-file-nul
        if ($LASTEXITCODE -ne 0) { Stop-Restore 'git restore failed. No existing model was changed.' }
    } finally {
        Remove-Item -LiteralPath $list -Force -ErrorAction SilentlyContinue
    }
    foreach ($path in $missing) {
        try { $hash = Get-BlobHash $path } catch { Stop-Restore "Could not read restored file $path : $_" }
        if ($hash -ne $expected[$path]) { Stop-Restore "Restored file failed its check: $path" }
        Write-Host "Restored $path"
    }
}

foreach ($path in $different) {
    Write-Host "Kept local version (differs from Git): $path" -ForegroundColor Yellow
}
$unchanged = $present.Count - $different.Count
Write-Host ''
Write-Host "Done. $($expected.Count) models: $($missing.Count) restored, $unchanged already present, $($different.Count) local versions kept." -ForegroundColor Green
exit 0
