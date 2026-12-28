# Build the native parts of the SC-GS baseline into its own environment (external\sc-gs-venv):
#   1. diff_gaussian_rasterization (the fork pinned by SC-GS)
#   2. simple_knn (source copied from the Triangle Splatting+ checkout; the Inria GitLab remote refuses clones)
#   3. pytorch3d (from source; SC-GS uses its nearest-neighbour search)
# Usage: build_scgs.ps1 [raster] [knn] [p3d]     (default: all three)

$ErrorActionPreference = "Stop"
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$venv = "$root\external\sc-gs-venv"
$scgs = "$root\external\sc-gs"
$what = if ($args.Count) { $args } else { @("raster", "knn", "p3d") }

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -latest -property installationPath
if (-not $vsPath) { throw "MSVC not found" }
cmd /c "`"$vsPath\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set" | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") { Set-Item -Path "env:$($Matches[1])" -Value $Matches[2] }
}
$cudaHome = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
$env:CUDA_HOME = $cudaHome
$env:CUDA_PATH = $cudaHome
$env:PATH = "$cudaHome\bin;$env:PATH"
$env:TORCH_CUDA_ARCH_LIST = "12.0"
$env:DISTUTILS_USE_SDK = "1"
$pip = "$venv\Scripts\pip.exe"
$python = "$venv\Scripts\python.exe"

if ($what -contains "raster") {
    Write-Host "== diff_gaussian_rasterization =="
    Push-Location "$scgs\submodules\diff-gaussian-rasterization"
    Remove-Item -Recurse -Force build, dist, diff_gaussian_rasterization.egg-info -ErrorAction SilentlyContinue
    & $pip install . --no-build-isolation
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "rasterizer build failed" }
    Pop-Location
}
if ($what -contains "knn") {
    Write-Host "== simple_knn =="
    $src = "$root\external\triangle-splatting-plus\submodules\simple-knn"
    $dst = "$scgs\submodules\simple-knn"
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item "$src\*" $dst -Recurse -Force -Exclude build, dist, "simple_knn.egg-info"
    Push-Location $dst
    & $pip install . --no-build-isolation
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "simple_knn build failed" }
    Pop-Location
}
if ($what -contains "p3d") {
    Write-Host "== pytorch3d =="
    $env:FORCE_CUDA = "1"
    & $pip install iopath
    # external\pytorch3d: tag stable (75ebeea) with pulsar/global.h macros turned into typedefs
    # Built from a short drive path: under the full path the compiler's generated file names pass the
    # Windows path limit ("C1083: Cannot open compiler generated file").
    $drive = "P:"
    if (Test-Path "$drive\") { throw "$drive is in use; pick another free drive letter" }
    Remove-Item -Recurse -Force "$root\external\pytorch3d\build" -ErrorAction SilentlyContinue
    subst $drive "$root\external\pytorch3d"
    try {
        Push-Location "$drive\"
        & $pip install . --no-build-isolation
        $code = $LASTEXITCODE
        Pop-Location
    } finally { subst $drive /D }
    if ($code -ne 0) { throw "pytorch3d build failed" }
}
Write-Host "== verify =="
& $python -c "import diff_gaussian_rasterization, simple_knn._C, pytorch3d.ops; print('extensions import OK')"
