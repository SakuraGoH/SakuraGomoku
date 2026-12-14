# 编译 C++ 搜索内核为 Python 扩展（Windows / MSVC）。
# 用法：pwsh -File scripts/build_cpp.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Py = if ($env:PYTHON) { $env:PYTHON } else { "python" }

& $Py -c "import pybind11" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[build] installing pybind11 ..."
    & $Py -m pip install -q pybind11
}

$Inc = (& $Py -m pybind11 --includes) -split ' '
$Ext = & $Py -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
$Out = Join-Path $Root "python\gomoku\_gomoku_cpp$Ext"

$VcVars = "D:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $VcVars)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $VcVars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
}
if (-not (Test-Path $VcVars)) { throw "找不到 vcvars64.bat" }

$Srcs = @(
    (Join-Path $Root "cpp\src\board.cpp"),
    (Join-Path $Root "cpp\src\forbidden_finder.cpp"),
    (Join-Path $Root "cpp\src\bindings.cpp"),
    (Join-Path $Root "cpp\src\main_check.cpp")
) | Where-Object { Test-Path $_ }

$objDir = Join-Path $Root "build\win"
New-Item -ItemType Directory -Force -Path $objDir | Out-Null

$incArgs = ($Inc | Where-Object { $_ -like '-I*' }) -join ' '
$cmds = @()
foreach ($s in $Srcs) {
    $obj = Join-Path $objDir ((Split-Path $s -Leaf) -replace '\.cpp$', '.obj')
    $cmds += "cl /nologo /utf-8 /std:c++17 /O2 /EHsc /MD /DNDEBUG /D_CRT_SECURE_NO_WARNINGS $incArgs /c `"$s`" /Fo`"$obj`""
}
$PyLibs = & $Py -c "import sys, os; print(os.path.join(sys.base_prefix, 'libs'))"
$objs = ($Srcs | ForEach-Object { "`"$(Join-Path $objDir ((Split-Path $_ -Leaf) -replace '\.cpp$', '.obj'))`"" }) -join ' '
$cmds += "link /nologo /DLL /LTCG $objs /LIBPATH:`"$PyLibs`" /OUT:`"$Out`""
$bat = Join-Path $objDir "build.bat"
Set-Content -Path $bat -Value (@("call `"$VcVars`" >nul") + $cmds) -Encoding ASCII
Write-Host "[build] compiling -> $Out"
cmd /c "`"$bat`""
if ($LASTEXITCODE -ne 0) { throw "编译失败" }

& $Py -c "import sys; sys.path.insert(0, r'$Root\python'); import gomoku._gomoku_cpp as c; print('[build] ok, NCELLS =', c.NCELLS if hasattr(c,'NCELLS') else 225)"
