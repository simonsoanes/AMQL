@echo off
rem build-cuda.cmd — build the optional amql_cuda native backend.
rem Requires: CUDA Toolkit (nvcc), MSVC x64 host toolchain (VS Build Tools).
rem Produces: native\amql_cuda\bin\amql_cuda.dll
rem Exit code 0 on success, 1 on any failure (missing toolchain, nvcc error).
rem
rem Environment overrides:
rem   CUDA_ROOT  — path to the CUDA Toolkit (default: auto-detect v13.x)
rem   CUDA_ARCH  — target SM architecture (default: sm_120, built as sm_120a; e.g. sm_121)
rem   VCVARS     — path to vcvars64.bat (default: VS 2022 Enterprise)
rem   VCVARS_VER — MSVC toolset for vcvars64.bat, e.g. 14.44 (nvcc 13.3's cudafe++ crashes on 14.52's headers)
rem   CLI_OUT    — optional deployment directory (default: the Release build, bin\win-x64\Release)
rem   AMQL_NATIVE_JOBS  — files compiled at once (default 2)
rem   AMQL_NVCC_THREADS — nvcc --threads per file (default 2): a file's two device passes
rem                       (the compute_120 PTX and the sm_120a code) run side by side;
rem                       the same output, one more core busy; 1 turns it off.
rem                       ptxas also splits its optimisation over 2 threads
rem                       (-Xptxas --split-compile=2: identical SASS)
rem   AMQL_NATIVE_CLEAN — 1: clean build (same as "build-cuda.cmd clean"): drop the cached
rem                       objects, skip the prebuilt binary and compile every file
rem
rem Usage: build-cuda.cmd [clean]

setlocal
cd /d "%~dp0"

rem ── CUDA Toolkit detection ───────────────────────────────────────────
if not defined CUDA_ROOT (
    for /d %%d in ("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.*") do (
        set CUDA_ROOT=%%~fd
    )
)
if not defined CUDA_ROOT (
    set CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3
)
if not exist "%CUDA_ROOT%\bin\nvcc.exe" (
    echo [amql-cuda] nvcc not found at "%CUDA_ROOT%\bin\nvcc.exe"
    echo [amql-cuda] set CUDA_ROOT to the CUDA Toolkit install and retry.
    exit /b 1
)

rem ── MSVC toolchain ───────────────────────────────────────────────────
if not defined VCVARS (
    set VCVARS=C:\Program Files\Microsoft Visual Studio\18\Enterprise\VC\Auxiliary\Build\vcvars64.bat
)
if not exist "%VCVARS%" (
    for %%v in (Enterprise Professional Community BuildTools) do (
        if exist "C:\Program Files\Microsoft Visual Studio\18\%%v\VC\Auxiliary\Build\vcvars64.bat" (
            set VCVARS=C:\Program Files\Microsoft Visual Studio\18\%%v\VC\Auxiliary\Build\vcvars64.bat
        )
    )
)
if not exist "%VCVARS%" (
    echo [amql-cuda] vcvars64.bat not found — MSVC x64 toolchain required.
    echo [amql-cuda] set VCVARS to the full path of vcvars64.bat and retry.
    exit /b 1
)

rem ── Architecture ─────────────────────────────────────────────────────
if not defined CUDA_ARCH (
    set CUDA_ARCH=sm_120
)
rem sm_120 and sm_121 build as their architecture-specific targets (sm_120a,
rem sm_121a): the FP4 tensor-core products of amql_moe.cu (W4A4 experts) need
rem them. Set AMQL_ARCH_GENERIC=1 to keep the portable target.
if not "%AMQL_ARCH_GENERIC%"=="1" (
    if "%CUDA_ARCH%"=="sm_120" set CUDA_ARCH=sm_120a
    if "%CUDA_ARCH%"=="sm_121" set CUDA_ARCH=sm_121a
)

rem ── Output ───────────────────────────────────────────────────────────
if not exist "bin" mkdir bin

rem The library's sources (keep in step with $Sources in binary-cache.ps1/.sh).
set AMQL_CUDA_SOURCES=amql_cuda.cu amql_engine.cu amql_moe.cu amql_vision.cu amql_audio.cu amql_speech.cu amql_graph.cu amql_depth.cu amql_train.cu amql_sparse.cu amql_hyper.cu amql_memory.cu amql_block_draft.cu amql_lora_train.cu amql_gdn.cu amql_streams.cu amql_branch.cu amql_window_memory.cu amql_ffn.cu amql_passes.cu amql_block_attention.cu amql_teacher.cu

rem ── Prebuilt binary (binary-cache.ps1; AMQL_CACHE=0 always builds) ───
rem A clean build compiles every file from source: no prebuilt library, no cached objects.
if /i "%~1"=="clean" set AMQL_NATIVE_CLEAN=1
if "%AMQL_NATIVE_CLEAN%"=="1" goto compile
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0binary-cache.ps1" -Action fetch -Backend cuda -Arch %CUDA_ARCH%
if not errorlevel 1 goto stage

:compile
if defined VCVARS_VER (
    call "%VCVARS%" -vcvars_ver=%VCVARS_VER% >nul 2>&1
) else (
    call "%VCVARS%" >nul 2>&1
)
if errorlevel 1 (
    echo [amql-cuda] vcvars64.bat failed.
    exit /b 1
)

echo [amql-cuda] nvcc:
"%CUDA_ROOT%\bin\nvcc.exe" --version | findstr /i release
echo [amql-cuda] compiling -arch=%CUDA_ARCH% (amql_engine.cu takes several minutes) ...

rem Each file compiles to its own object in obj\amql_cuda\<arch>\ and is reused
rem while its source, the headers it includes, the flags and the toolchain are
rem unchanged (build-objects.ps1); changed files compile AMQL_NATIVE_JOBS at once
rem (default 2), then all objects link into the library. The build is
rem whole-program (no -rdc): every .cu is its own translation unit, so the
rem device code is the same as one nvcc invocation over all the files.
if not defined AMQL_NVCC_THREADS set AMQL_NVCC_THREADS=2
set NVCC_UNKEYED=
echo %AMQL_NVCC_THREADS%| findstr /r /x "[0-9][0-9]*" >nul
if errorlevel 1 (
    echo [amql-cuda] AMQL_NVCC_THREADS must be a number, not "%AMQL_NVCC_THREADS%"
    exit /b 1
)
set NVCC_UNKEYED=--threads %AMQL_NVCC_THREADS%
:threads_done
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-objects.ps1" -Tag amql-cuda ^
    -Compiler "%CUDA_ROOT%\bin\nvcc.exe" ^
    -Sources "%AMQL_CUDA_SOURCES%" ^
    -CompileArgs "-arch=%CUDA_ARCH% -O3 -std=c++17 -Xcompiler /MT -Xptxas --split-compile=2" -UnkeyedArgs "%NVCC_UNKEYED%" ^
    -LinkArgs "-arch=%CUDA_ARCH% -O3 -std=c++17 -Xcompiler /MT --shared" ^
    -Libs "-lcublasLt -lcublas -lcusolver -lcudart" ^
    -Output bin\amql_cuda.dll -ObjDir obj\amql_cuda\%CUDA_ARCH% ^
    -CacheBackend cuda -CacheArch %CUDA_ARCH%
if errorlevel 1 (
    echo [amql-cuda] nvcc build FAILED for -arch=%CUDA_ARCH%.
    exit /b 1
)

echo [amql-cuda] built bin\amql_cuda.dll

rem ── Share it on the binary cache when the server is reachable ────────
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0binary-cache.ps1" -Action upload -Backend cuda -Arch %CUDA_ARCH%

rem ── Stage next to the CLI ────────────────────────────────────────────
:stage
if not defined CLI_OUT (
    set CLI_OUT=%~dp0..\..\bin\win-x64\Release
)
if exist "%CLI_OUT%" (
    copy /y bin\amql_cuda.dll "%CLI_OUT%\" >nul
    echo [amql-cuda] staged amql_cuda.dll into %CLI_OUT%
)
exit /b 0