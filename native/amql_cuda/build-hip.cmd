@echo off
rem build-hip.cmd — build the optional GPU backend for AMD GPUs with HIP (ROCm).
rem Requires: AMD HIP SDK for Windows (hipcc, hipBLAS, hipSOLVER) and the MSVC
rem x64 host toolchain with a Windows SDK (Visual Studio "Desktop development
rem with C++").
rem Produces: native\amql_cuda\bin\amql_hip.dll — the AMD library, with the same
rem exports as the NVIDIA one (amql_cuda.dll, build-cuda.cmd). Both can sit side
rem by side: AMQL loads the one for the GPU it runs on (docs/hip.md).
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
rem                       build, bin\win-x64\Release)

setlocal EnableDelayedExpansion
cd /d "%~dp0"

rem ── HIP SDK ──────────────────────────────────────────────────────────
if defined HIP_PATH if not exist "%HIP_PATH%" set HIP_PATH=
if not defined HIP_PATH (
    for /d %%d in ("C:\Program Files\AMD\ROCm\*") do (
        if exist "%%~fd\bin\clang.exe" set "HIP_PATH=%%~fd\"
    )
)
if not defined HIP_PATH goto no_sdk
if not "%HIP_PATH:~-1%"=="\" set "HIP_PATH=%HIP_PATH%\"
if not exist "%HIP_PATH%bin\clang.exe" goto no_hipcc
if not exist "%HIP_PATH%bin\lld-link.exe" goto no_hipcc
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
rem Every distinct GPU in the machine (an APU's integrated GPU and a discrete
rem one, say), so the library runs on whichever device is chosen.
if not defined HIP_ARCH (
    if exist "%HIP_PATH%bin\amdgpu-arch.exe" (
        for /f "usebackq delims=" %%a in (`"%HIP_PATH%bin\amdgpu-arch.exe" 2^>nul`) do (
            if not defined FOUND (
                set "FOUND=;%%a;"
            ) else (
                echo !FOUND! | findstr /c:";%%a;" >nul || set "FOUND=!FOUND!%%a;"
            )
        )
    )
    if defined FOUND set "HIP_ARCH=!FOUND:~1,-1!"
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

rem MSVC 14.5x's STL asks for a newer clang than the HIP SDK ships, and its
rem constexpr <cmath> classifiers (isgreater and the like) would become
rem host+device and clash with the SDK's device declarations of the same.
rem AMQL's kernels never call a constexpr standard function on the device.
set HIP_HOST_FLAGS=-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -D_CRT_SECURE_NO_WARNINGS -Xclang -fno-cuda-host-device-constexpr
rem ── Build ────────────────────────────────────────────────────────────
if not exist "bin" mkdir bin
echo [amql-hip] HIP SDK: %HIP_PATH%
rem Prebuilt binary first (binary-cache.ps1; AMQL_CACHE=0 always builds).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0binary-cache.ps1" -Action fetch -Backend hip -Arch "%HIP_ARCH%"
if not errorlevel 1 goto stage
rem The files and architectures compile in parallel (-parallel-jobs): up to 8 at
rem once, fewer on a smaller machine; AMQL_HIP_JOBS overrides (1 to compile one at a time).
if not defined AMQL_HIP_JOBS (
    set /a AMQL_HIP_JOBS=%NUMBER_OF_PROCESSORS%
    if !AMQL_HIP_JOBS! GTR 8 set AMQL_HIP_JOBS=8
)
echo [amql-hip] compiling for %HIP_ARCH%, %AMQL_HIP_JOBS% jobs at once (amql_engine.cu takes several minutes) ...
echo [amql-hip] tip: set HIP_ARCH to the one GPU you run on (e.g. gfx1032) to build faster

rem The SDK's clang directly, with the flags hipcc would pass: hipcc.exe drops
rem the quotes from paths with spaces (C:\Program Files\...).
"%HIP_PATH%bin\clang.exe" --driver-mode=g++ %OFFLOAD% -fuse-ld=lld ^
    "--ld-path=%HIP_PATH%bin\lld-link.exe" --hip-link ^
    -O3 -std=c++17 -DAMQL_HIP=1 -x hip %HIP_HOST_FLAGS% -parallel-jobs=%AMQL_HIP_JOBS% ^
    -Wno-unused-result -Wno-ignored-attributes -Wno-unused-value ^
    -shared -o bin\amql_hip.dll ^
    amql_cuda.cu amql_engine.cu amql_moe.cu amql_vision.cu amql_audio.cu amql_speech.cu amql_graph.cu amql_depth.cu amql_train.cu amql_sparse.cu amql_hyper.cu amql_memory.cu amql_block_draft.cu amql_lora_train.cu amql_gdn.cu amql_ffn.cu amql_teacher.cu ^
    "-L%HIP_PATH%lib" -lhipblas -lhipsolver -lamdhip64
if errorlevel 1 (
    echo [amql-hip] hipcc build FAILED for %HIP_ARCH%.
    exit /b 1
)
echo [amql-hip] built bin\amql_hip.dll (HIP, %HIP_ARCH%)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0binary-cache.ps1" -Action upload -Backend hip -Arch "%HIP_ARCH%"
:stage

rem ── Stage next to the CLI ────────────────────────────────────────────
rem Only amql_hip.dll: AMQL finds the HIP runtime (hipBLAS, rocBLAS and its
rem kernel library) in the HIP SDK through HIP_PATH when it loads it.
if not defined CLI_OUT set "CLI_OUT=%~dp0..\..\bin\win-x64\Release"
if exist "%CLI_OUT%" (
    copy /y bin\amql_hip.dll "%CLI_OUT%\" >nul
    echo [amql-hip] staged amql_hip.dll into %CLI_OUT%
)
exit /b 0

rem ── Missing prerequisites ────────────────────────────────────────────
:no_sdk
echo [amql-hip] HIP SDK not found: install the AMD HIP SDK for Windows, or set HIP_PATH.
goto skip
:no_hipcc
echo [amql-hip] clang/lld-link not found under %HIP_PATH%bin: the HIP SDK install is incomplete.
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
