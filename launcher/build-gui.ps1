<#
.SYNOPSIS
    Compiles the Nate Zee launcher (NateZee.exe)
    using built-in Windows .NET Framework 4.8 csc.exe (zero external SDK/runtime needed).
#>
[CmdletBinding()]
param(
    [string]$OutputPath = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptDir = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutputPath)) { $OutputPath = Join-Path (Split-Path -Parent $scriptDir) "NateZee.exe" }
$srcFile   = Join-Path $scriptDir "NateZeeLauncher.cs"
$icoFile   = Join-Path $scriptDir "natezee.ico"
$cscPath   = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"

if (-not (Test-Path -LiteralPath $srcFile)) {
    throw "Source not found: $srcFile"
}
if (-not (Test-Path -LiteralPath $cscPath)) {
    throw "Compiler csc.exe (.NET 4.8) not found: $cscPath"
}

# 1. Generate multi-resolution Nate Zee PNG-in-ICO icon (16, 32, 48, 256 px)
Add-Type -AssemblyName System.Drawing

function New-NateZeePngBytes {
    param([int]$Size)
    $bmp = New-Object System.Drawing.Bitmap($Size, $Size, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    try {
        $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
        $g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
        $g.Clear([System.Drawing.Color]::Transparent)

        # The N mark (nate-zee-logo.svg), as in the launcher's DrawEmblem
        $xy = @(0.0000, 0.0300, 0.0000, 0.0134, 0.0134, 0.0000, 0.0300, 0.0000, 0.2700, 0.0000, 0.2866, 0.0000, 0.3090, 0.0100, 0.3201, 0.0223, 0.6600, 0.4000, 0.6600, 0.0300, 0.6600, 0.0134, 0.6734, 0.0000, 0.6900, 0.0000, 0.9700, 0.0000, 0.9866, 0.0000, 1.0000, 0.0134, 1.0000, 0.0300, 1.0000, 0.8500, 1.0000, 0.8666, 0.9866, 0.8800, 0.9700, 0.8800, 0.7300, 0.8800, 0.7134, 0.8800, 0.6910, 0.8700, 0.6799, 0.8577, 0.3400, 0.4800, 0.3400, 0.8500, 0.3400, 0.8666, 0.3266, 0.8800, 0.3100, 0.8800, 0.0300, 0.8800, 0.0134, 0.8800, 0.0000, 0.8666, 0.0000, 0.8500)
        $x0 = $Size * 0.02; $w = $Size * 0.96; $h = $w * 0.88; $y0 = ($Size - $h) / 2
        $path = New-Object System.Drawing.Drawing2D.GraphicsPath
        $at = 0; $last = $null
        foreach ($n in @(4, 4, 1, 4, 4, 4, 4, 1, 4, 4)) {
            $c = New-Object 'System.Drawing.PointF[]' $n
            for ($k = 0; $k -lt $n; $k++) { $c[$k] = New-Object System.Drawing.PointF([single]($x0 + $xy[$at] * $w), [single]($y0 + $xy[$at + 1] * $w)); $at += 2 }
            if ($null -ne $last) { $path.AddLine($last, $c[0]) }
            if ($n -eq 4) { $path.AddBezier($c[0], $c[1], $c[2], $c[3]) }
            $last = $c[$n - 1]
        }
        $path.CloseFigure()
        $fill = New-Object System.Drawing.Drawing2D.LinearGradientBrush(
            (New-Object System.Drawing.PointF([single]($x0 - 1), [single]($y0 - 1))), (New-Object System.Drawing.PointF([single]($x0 + $w + 1), [single]($y0 + $h + 1))),
            [System.Drawing.Color]::Black, [System.Drawing.Color]::White)
        $blend = New-Object System.Drawing.Drawing2D.ColorBlend(3)
        $blend.Positions = [single[]]@(0.0, 0.5, 1.0)
        $blend.Colors = [System.Drawing.Color[]]@([System.Drawing.Color]::FromArgb(43, 123, 255), [System.Drawing.Color]::FromArgb(154, 92, 255), [System.Drawing.Color]::FromArgb(255, 79, 168))
        $fill.InterpolationColors = $blend
        $g.FillPath($fill, $path)
        $fill.Dispose()
        $path.Dispose()

        $ms = New-Object System.IO.MemoryStream
        $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
        $bytes = $ms.ToArray()
        $ms.Dispose()
        return ,$bytes
    } finally {
        $g.Dispose()
        $bmp.Dispose()
    }
}

$sizes = @(16, 32, 48, 256)
$pngList = New-Object System.Collections.ArrayList
foreach ($sz in $sizes) {
    $b = New-NateZeePngBytes -Size $sz
    [void]$pngList.Add($b)
}

$icoMs = New-Object System.IO.MemoryStream
$bw = New-Object System.IO.BinaryWriter($icoMs)
$bw.Write([UInt16]0)                 # Reserved
$bw.Write([UInt16]1)                 # Type: ICO
$bw.Write([UInt16]$sizes.Count)      # Image count

$offset = 6 + (16 * $sizes.Count)
for ($i = 0; $i -lt $sizes.Count; $i++) {
    $sz = $sizes[$i]
    $data = [byte[]]$pngList[$i]
    $dimByte = if ($sz -ge 256) { [byte]0 } else { [byte]$sz }
    $bw.Write($dimByte)              # Width
    $bw.Write($dimByte)              # Height
    $bw.Write([byte]0)               # ColorCount
    $bw.Write([byte]0)               # Reserved
    $bw.Write([UInt16]1)             # Planes
    $bw.Write([UInt16]32)            # BitCount
    $bw.Write([UInt32]$data.Length)  # BytesInRes
    $bw.Write([UInt32]$offset)       # ImageOffset
    $offset += $data.Length
}
for ($i = 0; $i -lt $sizes.Count; $i++) {
    $bw.Write([byte[]]$pngList[$i])
}
$bw.Flush()
[System.IO.File]::WriteAllBytes($icoFile, $icoMs.ToArray())
$bw.Dispose()
$icoMs.Dispose()
Write-Host ("Icon created            : {0} ({1:N0} bytes)" -f $icoFile, (Get-Item -LiteralPath $icoFile).Length) -ForegroundColor Cyan

# 2. Ensure output directory exists
$outDir = Split-Path -Parent $OutputPath
if ($outDir -and (-not (Test-Path -LiteralPath $outDir))) {
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
}

# 3. Compile with csc.exe (.NET 4.8)
$cscArgs = @(
    "/nologo",
    "/target:winexe",
    "/platform:x64",
    "/optimize+",
    "/warn:4",
    "/win32icon:$icoFile",
    "/out:$OutputPath",
    "/r:System.dll",
    "/r:System.Core.dll",
    "/r:System.Drawing.dll",
    "/r:System.IO.Compression.dll",
    "/r:System.IO.Compression.FileSystem.dll",
    "/r:System.Windows.Forms.dll",
    $srcFile
)

$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$compileOut = & $cscPath @cscArgs 2>&1
$exitCode = $LASTEXITCODE
$ErrorActionPreference = $prevEap

if ($compileOut) {
    $compileOut | ForEach-Object { Write-Host "$_" }
}
if ($exitCode -ne 0) {
    throw "csc.exe failed with exit code $exitCode"
}

$fi = Get-Item -LiteralPath $OutputPath
$sha = (Get-FileHash -LiteralPath $OutputPath -Algorithm SHA256).Hash
Write-Host ("Build OK            : {0}" -f $fi.FullName) -ForegroundColor Green
Write-Host ("Size                    : {0:N0} bytes ({1:N1} KB)" -f $fi.Length, ($fi.Length / 1024.0)) -ForegroundColor Green
Write-Host ("SHA-256                 : {0}" -f $sha) -ForegroundColor DarkCyan
