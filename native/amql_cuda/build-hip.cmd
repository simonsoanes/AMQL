@echo off
rem build-hip.cmd — build the optional GPU backend for AMD GPUs with HIP (ROCm).
rem Requires: AMD HIP SDK for Windows (hipcc, hipBLAS, hipSOLVER) and the MSVC
rem x64 host toolchain with a Windows SDK (Visual Studio "Desktop development
rem with C++").
rem Produces: native\amql_cuda\bin\amql_cuda.dll — the same library, ABI and
rem name as the CUDA build (build-cuda.cmd), so the managed side loads either;
rem a checkout holds one or the other.
rem
rem The build is conditional on its prerequisites: when the HIP SDK, MSVC, the
rem Windows SDK or an AMD GPU to target is missing, it says which and exits 0
rem without building, so a machine without them builds the rest of AMQL as
rem before. Exit code 1 on a compile failure, or on a missing prerequisite
rem when AMQL_HIP_REQUIRED=1.
rem
rem The kernels assume 32-lane warps: wave32 GPUs only (RDNA, gfx10xx and later).
rem
rem Environment overrides:
rem   HIP_PATH          — the HIP SDK (default: the installer's HIP_PATH, else the
rem                       newest C:\Program Files\AMD\ROCm\*)
rem   HIP_ARCH          — offload target(s), e.g. gfx1032 or gfx1030;gfx1100
rem                       (default: the installed GPU's, from amdgpu-arch / hipInfo;
rem                       set it to build on a machine without an AMD GPU)
rem   VCVARS            — path to vcvars64.bat (default: found with vswhere)
rem   AMQL_HIP_REQUIRED — 1: a missing prerequisite fails the build
rem   CLI_OUT           — optional deployment directory (default: the Release
rem                       build, bin\win-x64\Release); the HIP runtime goes with it

setlocal EnableDelayedExpansion
cd /d "%~dp0"

rem ── HIP SDK ──────────────────────────────────────────────────────────
if defined HIP_PATH if not exist "%HIP_PATH%" set HIP_PATH=
if not defined HIP_PATH (
    for /d %%d in ("C:\Program Files\AMD\ROCm\*") do (
        if exist "%%~fd\bin\hipcc.exe" set "HIP_PATH=%%~fd\"
        if exist "%%~fd\bin\hipcc.bat" set "HIP_PATH=%%~fd\"
    )
)
if not defined HIP_PATH goto no_sdk
if not "%HIP_PATH:~-1%"=="\" set "HIP_PATH=%HIP_PATH%\"
set "HIPCC=%HIP_PATH%bin\hipcc.exe"
if not exist "%HIPCC%" set "HIPCC=%HIP_PATH%bin\hipcc.bat"
if not exist "%HIPCC%" goto no_hipcc
set MISSING=
for %%f in (hip\hip_runtime.h hipblas\hipblas.h hipsolver\hipsolver.h) do (
    if not exist "%HIP_PATH%include\%%f" set "MISSING=%%f"
)
if defined MISSING goto no_lib
for %%f in (amdhip64.lib hipblas.lib hipsolver.lib) do (
    if not exist "%HIP_PATH%lib\%%f" set "MISSING=%%f"
)
if defined MISSING goto no_lib

rem ── MSVC toolchain and Windows SDK ───────────────────────────────────
if not defined VCVARS (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
        for /f "usebackq delims=" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
            set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
        )
    )
)
if not defined VCVARS goto no_msvc
if not exist "%VCVARS%" goto no_msvc
call "%VCVARS%" >nul 2>&1
if errorlevel 1 goto no_msvc
rem HIP's clang compiles against MSVC's C++ library and the Windows SDK's UCRT.
if not defined VCToolsInstallDir goto no_msvc
if not exist "%VCToolsInstallDir%include\vector" goto no_msvc
if not defined UniversalCRTSdkDir goto no_winsdk
if not exist "%UniversalCRTSdkDir%Include\%UCRTVersion%\ucrt\stdio.h" goto no_winsdk

rem ── Architecture ─────────────────────────────────────────────────────
if not defined HIP_ARCH (
    if exist "%HIP_PATH%bin\amdgpu-arch.exe" (
        for /f "usebackq delims=" %%a in (`"%HIP_PATH%bin\amdgpu-arch.exe" 2^>nul`) do (
            if not defined HIP_ARCH set "HIP_ARCH=%%a"
        )
    )
)
if not defined HIP_ARCH (
    if exist "%HIP_PATH%bin\hipInfo.exe" (
        for /f "tokens=2 delims=:" %%a in ('"%HIP_PATH%bin\hipInfo.exe" 2^>nul ^| findstr /b /c:"gcnArchName"') do (
            if not defined HIP_ARCH for /f "tokens=1 delims=: " %%b in ("%%a") do set "HIP_ARCH=%%b"
        )
    )
)
if not defined HIP_ARCH goto no_arch
set OFFLOAD=
for %%a in (%HIP_ARCH:;= %) do set OFFLOAD=!OFFLOAD! --offload-arch=%%a

rem ── Build ────────────────────────────────────────────────────────────
if not exist "bin" mkdir bin
echo [amql-hip] HIP SDK: %HIP_PATH%
echo [amql-hip] compiling for %HIP_ARCH% (amql_engine.cu takes several minutes) ...

"%HIPCC%" %OFFLOAD% -O3 -std=c++17 -DAMQL_HIP=1 -x hip ^
    -Wno-unused-result -Wno-ignored-attributes -Wno-unused-value ^
    -shared -o bin\amql_cuda.dll ^
    amql_cuda.cu amql_engine.cu amql_moe.cu amql_vision.cu amql_graph.cu amql_depth.cu amql_train.cu amql_sparse.cu ^
    -L"%HIP_PATH%lib" -lhipblas -lhipsolver -lamdhip64
if errorlevel 1 (
    echo [amql-hip] hipcc build FAILED for %HIP_ARCH%.
    exit /b 1
)
echo [amql-hip] built bin\amql_cuda.dll (HIP, %HIP_ARCH%)

rem ── Stage next to the CLI ────────────────────────────────────────────
rem The HIP SDK's bin folder is not on PATH by default: its libraries (and
rem rocBLAS's kernel library folder) go next to the CLI with amql_cuda.dll.
if not defined CLI_OUT set "CLI_OUT=%~dp0..\..\bin\win-x64\Release"
if exist "%CLI_OUT%" (
    copy /y bin\amql_cuda.dll "%CLI_OUT%\" >nul
    call :stage_runtime "%CLI_OUT%"
    echo [amql-hip] staged amql_cuda.dll and the HIP runtime into %CLI_OUT%
)
exit /b 0

:stage_runtime
for %%f in (hipblas hipsolver rocblas rocsolver hipblaslt) do (
    if exist "%HIP_PATH%bin\%%f.dll" copy /y "%HIP_PATH%bin\%%f.dll" "%~1\" >nul
)
for %%f in ("%HIP_PATH%bin\amdhip64*.dll" "%HIP_PATH%bin\amd_comgr*.dll" "%HIP_PATH%bin\hiprtc*.dll") do (
    if exist "%%~f" copy /y "%%~f" "%~1\" >nul
)
if exist "%HIP_PATH%bin\rocblas\library" (
    robocopy "%HIP_PATH%bin\rocblas\library" "%~1\rocblas\library" /e /njh /njs /nfl /ndl /np >nul
)
exit /b 0

rem ── Missing prerequisites ────────────────────────────────────────────
:no_sdk
echo [amql-hip] HIP SDK not found: install the AMD HIP SDK for Windows, or set HIP_PATH.
goto skip
:no_hipcc
echo [amql-hip] hipcc not found under %HIP_PATH%bin: the HIP SDK install is incomplete.
goto skip
:no_lib
echo [amql-hip] %MISSING% not found in the HIP SDK at %HIP_PATH%: hipBLAS and hipSOLVER are needed.
goto skip
:no_msvc
echo [amql-hip] MSVC x64 toolchain not found: install Visual Studio's "Desktop development
echo [amql-hip] with C++" workload, or set VCVARS to vcvars64.bat.
goto skip
:no_winsdk
echo [amql-hip] Windows SDK not found: add a Windows SDK to Visual Studio's C++ workload.
goto skip
:no_arch
echo [amql-hip] no AMD GPU detected to build for: set HIP_ARCH, e.g. gfx1030 or gfx1030;gfx1100.
goto skip

:skip
if "%AMQL_HIP_REQUIRED%"=="1" (
    echo [amql-hip] AMQL_HIP_REQUIRED=1: failing.
    exit /b 1
)
echo [amql-hip] skipped: the HIP backend was not built.
exit /b 0
