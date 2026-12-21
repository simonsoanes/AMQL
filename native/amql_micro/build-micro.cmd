@echo off
rem build-micro.cmd - build the micromodel GPU library (amql_micro.dll), apart from amql_cuda.
rem Requires: CUDA Toolkit (nvcc), MSVC x64 host toolchain.
rem Produces: native\amql_micro\bin\amql_micro.dll (CUDA runtime linked statically; no cuBLAS, no amql_cuda)
rem One small source: a build takes seconds per architecture, so there is no binary cache.
rem
rem Environment overrides (as build-cuda.cmd):
rem   CUDA_ROOT  - the CUDA Toolkit (default: auto-detect v13.x)
rem   CUDA_ARCH  - one SM architecture, e.g. sm_120 (default: a fat binary for sm_75 ... sm_121 plus PTX)
rem   VCVARS     - path to vcvars64.bat (default: VS 18, any edition)
rem   VCVARS_VER - MSVC toolset, e.g. 14.44 (nvcc 13.3's cudafe++ crashes on 14.52's headers)
rem   CLI_OUT    - deployment directory (default: bin\win-x64\Release when it exists)

setlocal
cd /d "%~dp0"

if not defined CUDA_ROOT (
    for /d %%d in ("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.*") do set CUDA_ROOT=%%~fd
)
if not exist "%CUDA_ROOT%\bin\nvcc.exe" (
    echo [amql-micro] nvcc not found at "%CUDA_ROOT%\bin\nvcc.exe": set CUDA_ROOT.
    exit /b 1
)
if not defined VCVARS (
    for %%v in (Enterprise Professional Community BuildTools) do (
        if exist "C:\Program Files\Microsoft Visual Studio\18\%%v\VC\Auxiliary\Build\vcvars64.bat" (
            if not defined VCVARS set VCVARS=C:\Program Files\Microsoft Visual Studio\18\%%v\VC\Auxiliary\Build\vcvars64.bat
        )
    )
)
if not exist "%VCVARS%" (
    echo [amql-micro] vcvars64.bat not found: set VCVARS.
    exit /b 1
)
if defined VCVARS_VER (
    call "%VCVARS%" -vcvars_ver=%VCVARS_VER% >nul 2>&1
) else (
    call "%VCVARS%" >nul 2>&1
)
if errorlevel 1 (
    echo [amql-micro] vcvars64.bat failed.
    exit /b 1
)

if defined CUDA_ARCH (
    set GENCODE=-arch=%CUDA_ARCH%
) else (
    set GENCODE=-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_121,code=sm_121 -gencode arch=compute_120,code=compute_120
)

if not exist "bin" mkdir bin
echo [amql-micro] compiling amql_micro.cu (%GENCODE%) ...
"%CUDA_ROOT%\bin\nvcc.exe" %GENCODE% -O3 -std=c++17 -Xcompiler /MT --shared -o bin\amql_micro.dll amql_micro.cu --cudart static
if errorlevel 1 (
    echo [amql-micro] nvcc build FAILED.
    exit /b 1
)
echo [amql-micro] built bin\amql_micro.dll

if not defined CLI_OUT set CLI_OUT=%~dp0..\..\bin\win-x64\Release
if exist "%CLI_OUT%" (
    copy /y bin\amql_micro.dll "%CLI_OUT%\" >nul
    echo [amql-micro] staged amql_micro.dll into %CLI_OUT%
)
exit /b 0
