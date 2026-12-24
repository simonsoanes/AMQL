# Building the native GPU library

`native/amql_cuda/build-cuda.cmd` (Windows) and `build-cuda.sh` (Linux, the DGX nodes) build
`amql_cuda.dll` / `libamql_cuda.so` from the `.cu` files in `native/amql_cuda`.

## What a build does

1. **Prebuilt library.** `binary-cache.ps1` / `binary-cache.sh` look for the whole library
   under `<root>/<target>/<sha256 of the sources>/` (`AMQL_CACHE_SOURCE`) and stop there on a
   hit. `AMQL_CACHE=0` turns that off.
2. **Objects.** Otherwise `build-objects.ps1` / `build-objects.sh` compile each `.cu` to its own
   object in `native/amql_cuda/obj/amql_cuda/<arch>/` and keep it. An object is reused while its
   key matches: a sha256 over the compile flags, the arch, `nvcc --version`, the host compiler
   (cl.exe's banner; `g++ --version` and `gcc --version`), the environment variables nvcc and cl
   read (`NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS`, `NVCC_CCBIN`, `CL`, `_CL_`), and the contents of the source and of every header it
   included (the compiler's own dependency list, `-MD -MF`, system headers too). Changed files
   compile `AMQL_NATIVE_JOBS` at a time (default 2: the CPU is shared); `AMQL_NVCC_THREADS`
   (default 2; 1 turns it off) is passed to each nvcc as `--threads`, and ptxas gets
   `--split-compile=2` (part of the key). Each nvcc can then keep up to about four threads busy.
3. **Shared objects.** A stale object is first looked for in the same cache as the libraries,
   one zip per object: `<root>/<target>/obj/<file>.cu/<key>.zip`. Each object compiled is
   uploaded there (`AMQL_CACHE_DEST`), so a change to one file uploads and downloads one object.
   The key names no machine path, so any checkout with the same sources and toolchain hits it.
4. **Link** all objects into the library with the same libraries as before (cuBLASLt, cuBLAS,
   cuSOLVER, cudart), then the whole library is uploaded to the cache and staged (`CLI_OUT`).

Changing one small file recompiles that file and relinks: ~13 s for the whole script on an RTX
5090 workstation (amql_graph.cu: 3 s to compile, 1 s to link). Changing `amql_engine.cu`
recompiles that file alone, which is most of a full build: ~32 minutes on its own (cicc and ptxas
are single-threaded on it). The key is over contents, not timestamps: touching a file without
changing it compiles nothing. With an empty object folder and every object in the shared cache, a
build takes ~25 s (a preprocessor pass per file to learn its key, then the downloads).

Per-file compile times (sm_120a, nvcc 13.3, MSVC 14.44): amql_engine 1917 s, amql_moe 107 s,
amql_hyper 81 s, amql_depth 19 s, amql_sparse 12 s, amql_cuda 8 s, amql_train 9 s, the other
seven 3-5 s each. A full build is therefore as long as `amql_engine.cu`: one nvcc over all the
files (the old way) ran them one after another (~34 min); objects compile two at a time, so the
other thirteen finish while the engine compiles (~32 min). Splitting `amql_engine.cu` itself
into several files is the only way to make a full build, or an engine change, much faster.

Why `amql_engine.cu` is slow (nvcc `--time`, alone on the machine, ~23 min in all): `-arch=sm_120a`
runs the device compiler twice, once for the embedded portable `compute_120` PTX (cicc 437 s, then a
ptxas check 59 s) and once for the sm_120a code (cicc 421 s, ptxas 444 s). 95% of the PTX is
`gemv_kernel`: 1,104 instantiations (6 weight types x 4 splits x RMS on/off x 23 row/rows-per-warp
pairs), spread evenly, none pathological. `AMQL_NVCC_THREADS=2` runs the two passes side by side
(`nvcc --threads`; not part of the object key): the same SASS and PTX (checked on amql_moe.cu,
72 -> 57 s), and for the engine about 23 -> 15 min by the phase times above (not measured), at
the cost of a second busy core. `-Xptxas --split-compile=2` splits ptxas's optimisation over two
threads: identical SASS on the whole engine, its sm_120a ptxas 444 -> 335 s. Both are on by
default. (nvcc's own `--split-compile` is not used: it changed the PTX of 1313 of 1320 kernels.)
Two further cuts were measured or estimated and not taken: dropping the embedded compute_120 PTX
(~36% faster, but newer GPUs could no longer JIT the library) and instantiating only the gemv
variants the default dispatch reaches (~half, but it limits the `AMQE_GEMV_*` tuning overrides).

**Short of memory (Linux).** ptxas's split-compile is what costs memory: on `amql_engine.cu`
(sm_121a, arm64, nvcc 13.3) ptxas peaks at 10.4 GB without it and 18.9 GB with it, for 46 s saved
(913 -> 867 s); with `--threads 2` as well the compile passes 20 GB. A 16 GB machine (a GitHub
hosted runner) cannot hold that, and the kernel kills the compiler. So `build-objects.sh` reads
the memory available when it starts (`MemAvailable`, or what is left under a container's or
systemd unit's limit when that is less) and, under `AMQL_NATIVE_LEAN_MB` (default 32000; 0 turns
it off), builds with `--threads 1` and no split-compile, and one file at a time under a quarter
of that. A compile that is killed for memory anyway (exit 137, nvcc's `Killed` / `died due to
signal 9`, a failed allocation) is compiled again after the other files, alone and with those
settings; only a second failure fails the build. The object's key stays the one over the normal
flags, since split-compile gives identical SASS: a low-memory build reuses and shares the same
objects. The Windows scripts do not do this.

**Safe under edits, kills and a second build.** A file whose source or headers change while it
compiles (an edit, a `git pull`) gets no key and is not shared: the next build compiles it again,
and the library linked from it is not recorded as up to date. Compilers write to temporary names
and move the result into place. A killed build stops its compilers (a job object on Windows, a
trap on Linux) and leaves no key for what it did not finish. Two builds in one checkout take turns:
the second waits on a lock in the object folder (`flock` on Linux).

`build-cuda.cmd clean` / `build-cuda.sh clean` (or `AMQL_NATIVE_CLEAN=1`) is a clean build: it
removes the objects, skips both caches' fetches and compiles every file.

## Why per-file objects give the same library

The build is whole-program: no `-rdc` / relocatable device code, no `extern __device__`
symbols, and the shared headers' device functions are `__forceinline__` or `static`. Each `.cu`
is its own translation unit whose device code never links against another's, which is also
what one `nvcc` invocation over all the files did (it compiles them one after another and links
the host objects). The exports and imports are the same either way, and `cuobjdump -sass`
matches kernel for kernel, with one caveat: nvcc 13.3's device compiler does not always give the
same PTX for the same file and command. A handful of kernels (1 of 1,913 in the comparison)
come out with registers allocated differently on some runs (the same number of instructions):
`amql_depth.cu`, compiled again and again with one unchanged command and environment, gave two
different PTX texts, and the old one-invocation build's matched one of them.
If a file ever needs `-rdc`, the files that share device symbols must be built and device-linked
together, and that would change the device code.

## Adding a .cu file

1. Add it to the source list in `build-cuda.cmd` (`AMQL_CUDA_SOURCES`), `build-cuda.sh`
   (`AMQL_CUDA_SOURCES`) and the HIP scripts if it should build for AMD.
2. Add it (and any new header) to `$Sources` in `binary-cache.ps1` and `sources` in
   `binary-cache.sh`, so the prebuilt library's hash covers it.
3. A new header needs nothing for the objects: the dependency lists pick it up.

A separate library can reuse the same mechanism: call `build-objects.ps1` / `build-objects.sh`
with its own `-Sources`, `-Output` and `-ObjDir` (see the usage at the top of each script).
