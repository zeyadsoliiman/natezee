<#
.SYNOPSIS
    Packs a release: checks every file, writes the zip and its SHA256SUMS.txt.
.PARAMETER RuntimeDir
    Folder holding the redistributable runtime files (D3D12\D3D12Core.dll, SDL3.dll, the VC++ runtime).
.PARAMETER Extra
    Optional folder copied over the package last (a start guide, starting settings).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Engine,
    [Parameter(Mandatory)][string]$Launcher,
    [Parameter(Mandatory)][string]$RuntimeDir,
    [Parameter(Mandatory)][string]$OutDir,
    [Parameter(Mandatory)][string]$Name,
    [string]$Extra = ""
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

$files = [ordered]@{
    "NateZee.exe"                = $Launcher
    "bin\natezee.exe"            = $Engine
    "bin\D3D12\D3D12Core.dll"    = Join-Path $RuntimeDir "D3D12\D3D12Core.dll"
    "bin\SDL3.dll"               = Join-Path $RuntimeDir "SDL3.dll"
    "bin\msvcp140.dll"           = Join-Path $RuntimeDir "msvcp140.dll"
    "bin\vcruntime140.dll"       = Join-Path $RuntimeDir "vcruntime140.dll"
    "bin\vcruntime140_1.dll"     = Join-Path $RuntimeDir "vcruntime140_1.dll"
    "README.md"                  = Join-Path $root "README.md"
    "CREDITS.md"                 = Join-Path $root "CREDITS.md"
    "LICENSE.txt"                = Join-Path $root "LICENSE"
    "controls.example.ini"       = Join-Path $root "docs\controls.example.ini"
}
$stage = Join-Path $OutDir $Name
if (Test-Path -LiteralPath $stage) { throw "Already there, choose another name or remove it first: $stage" }
foreach ($to in $files.Keys) {
    $from = $files[$to]
    if (-not (Test-Path -LiteralPath $from)) { throw "Missing: $from" }
    $dest = Join-Path $stage $to
    [void](New-Item -ItemType Directory -Force (Split-Path -Parent $dest))
    Copy-Item -LiteralPath $from $dest
}
Copy-Item -Recurse -LiteralPath (Join-Path $RuntimeDir "shader-replace") (Join-Path $stage "bin\shader-replace")
# Every compiled shader ships with its source in this repository.
foreach ($f in Get-ChildItem -Recurse -File -Filter *.dxil (Join-Path $stage "bin\shader-replace")) {
    if (-not (Test-Path -LiteralPath (Join-Path $root "shaders\replace\$($f.BaseName).hlsl"))) { throw "No source for $($f.FullName)" }
}
if ($Extra) { Copy-Item -Recurse -Path (Join-Path $Extra "*") $stage }

# Nothing of the machine it was built on may leave with it.
$needle = [regex]::Escape($env:USERNAME)
foreach ($f in Get-ChildItem -Recurse -File $stage) {
    $bytes = [IO.File]::ReadAllBytes($f.FullName)
    foreach ($enc in [Text.Encoding]::GetEncoding(28591), [Text.Encoding]::Unicode) {
        if ([regex]::IsMatch($enc.GetString($bytes), "(?i)\\Users\\$needle|/Users/$needle")) { throw "Holds a path of this PC: $($f.FullName)" }
    }
}

$zip = Join-Path $OutDir "$Name.zip"
if (Test-Path -LiteralPath $zip) { throw "Already there: $zip" }
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
# Entry names with '/', which .NET Framework's own folder zip does not write on every version.
$out = [IO.Compression.ZipFile]::Open($zip, "Create")
try {
    foreach ($f in Get-ChildItem -Recurse -File $stage) {
        $entry = $f.FullName.Substring($stage.Length + 1).Replace("\", "/")
        [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($out, $f.FullName, $entry, "Optimal")
    }
} finally { $out.Dispose() }
$sum = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
[IO.File]::WriteAllText((Join-Path $OutDir "SHA256SUMS.txt"), "$sum  $Name.zip`n")
Write-Host "Packed $zip"
Write-Host "SHA-256 $sum"
