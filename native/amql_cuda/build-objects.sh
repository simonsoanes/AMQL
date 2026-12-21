#!/usr/bin/env bash
# build-objects.sh — incremental per-file build of a native GPU library (Linux).
# The Linux twin of build-objects.ps1 (read that for the details): each source
# compiles to its own object in an object cache, an object is reused while its
# key matches, changed files compile in parallel, then all objects link into one
# library. Used by build-cuda.sh; any other build script can call it the same way.
#
# The build is whole-program (no -rdc): every .cu is its own translation unit, so
# per-file objects give the same device code as one nvcc invocation over all files.
#
# An object's key is a sha256 over the compile arguments, the source's name, the
# compiler's --version text, the host compiler's (g++ --version, or -ccbin's), and
# the contents of the source and every file it included last time it compiled
# (-MD -MF): files beside the sources by relative name, the rest by contents only,
# so the key names no machine path and another checkout can share the object.
#
# Usage:
#   build-objects.sh --compiler <nvcc> --sources "a.cu b.cu" --compile-args "..." \
#       --link-args "..." --libs "..." --output bin/libx.so --objdir obj/x/sm_121a \
#       [--unkeyed-args "--threads 2"] [--obj-ext .o] [--tag amql-cuda] [--jobs N] [--clean] \
#       [--cache-backend cuda --cache-arch sm_121a]
#   Lists are space-separated (no argument may contain a space).
#
# Environment:
#   AMQL_NATIVE_JOBS   compilers run at once (default 2: the CPU is shared)
#   AMQL_NATIVE_CLEAN  1: drop the cached objects and compile everything (--clean)
#   Shared object cache (with --cache-backend/--cache-arch), beside binary-cache.sh's
#   libraries: <root>/<target>/obj/<source>/<key>.zip
#   AMQL_CACHE_SOURCE  fetch root: http(s) URL, file:// URL or path (default https://static.nullify.net/AMQL)
#   AMQL_CACHE_DEST    upload root: a writable path (unset or "none": no upload)
#   AMQL_CACHE=0       no shared objects
#
# Exit code 0 on success, 1 on a compile or link failure.

set -uo pipefail

compiler=""; sources=""; cargs=""; uargs=""; largs=""; libs=""; output=""; objdir=""; objext=".o"
tag="amql-native"; jobs="${AMQL_NATIVE_JOBS:-2}"; clean="${AMQL_NATIVE_CLEAN:-0}"; cbackend=""; carch=""
while [ $# -gt 0 ]; do
    case "$1" in
    --compiler) compiler="$2"; shift 2 ;;
    --sources) sources="$2"; shift 2 ;;
    --compile-args) cargs="$2"; shift 2 ;;
    --unkeyed-args) uargs="$2"; shift 2 ;;
    --link-args) largs="$2"; shift 2 ;;
    --libs) libs="$2"; shift 2 ;;
    --output) output="$2"; shift 2 ;;
    --objdir) objdir="$2"; shift 2 ;;
    --obj-ext) objext="$2"; shift 2 ;;
    --tag) tag="$2"; shift 2 ;;
    --jobs) jobs="$2"; shift 2 ;;
    --clean) clean=1; shift ;;
    --cache-backend) cbackend="$2"; shift 2 ;;
    --cache-arch) carch="$2"; shift 2 ;;
    *) echo "build-objects.sh: unknown argument $1" >&2; exit 1 ;;
    esac
done
tag="[$tag]"
[ -n "$compiler" ] && [ -n "$sources" ] && [ -n "$output" ] && [ -n "$objdir" ] || { echo "$tag build-objects.sh: --compiler, --sources, --output and --objdir are required" >&2; exit 1; }
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || jobs=2
# Bump when the way objects are compiled changes, so old objects are not reused.
schema="build-objects v1"

here="$(realpath "$(pwd)")"
mkdir -p "$(dirname "$output")"
if [ "$clean" = 1 ] && [ -d "$objdir" ]; then echo "$tag clean build: removing $objdir"; rm -rf "$objdir"; fi
mkdir -p "$objdir"

# One build at a time per object folder: a second build in this checkout waits.
if command -v flock >/dev/null; then
    exec 9> "$objdir/.lock"
    flock -n 9 || { echo "$tag another build is using $objdir: waiting"; flock 9; }
    # Holding the lock, what a killed build left half-written can go.
    rm -f "$objdir"/*.tmp.* "$objdir"/*.start.*
fi
# A killed or interrupted build stops its compilers (their objects go to temporary
# names, so nothing half-written is ever taken for an object).
kill_tree() {   # <pid>: the process and everything under it (/proc: no procps needed)
    local c s
    for s in /proc/[0-9]*/stat; do
        read -r c _ < "$s" 2>/dev/null || continue
        [ "$(awk '{print $4}' "$s" 2>/dev/null)" = "$1" ] && kill_tree "$c"
    done
    kill -TERM "$1" 2>/dev/null
}
stop_jobs() {
    local p
    for p in $(jobs -p); do kill_tree "$p"; done
}
trap 'stop_jobs' EXIT
trap 'stop_jobs; exit 130' INT
trap 'stop_jobs; exit 143' TERM

# ── toolchain identity ────────────────────────────────────────────────
compiler_id="$("$compiler" --version 2>&1)" || { echo "$tag cannot run $compiler --version" >&2; exit 1; }
host_cxx="g++"
read -r -a carr <<< "$cargs"
for ((i = 0; i < ${#carr[@]}; i++)); do
    case "${carr[$i]}" in -ccbin|--compiler-bindir) host_cxx="${carr[$((i + 1))]:-g++}" ;; -ccbin=*|--compiler-bindir=*) host_cxx="${carr[$i]#*=}" ;; esac
done
[ -d "$host_cxx" ] && host_cxx="$host_cxx/g++"   # -ccbin may name a folder
host_id="$("$host_cxx" --version 2>/dev/null | head -n1 || true)"
# nvcc also runs the C compiler beside it (g++-13 -> gcc-13).
host_cc="$(sed 's/g++\([^/]*\)$/gcc\1/' <<< "$host_cxx")"; [ "$host_cc" = "$host_cxx" ] && host_cc=gcc
cc_id="$("$host_cc" --version 2>/dev/null | head -n1 || true)"
# Settings nvcc reads from the environment change what it compiles: they go in the key.
env_id="NVCC_PREPEND_FLAGS=${NVCC_PREPEND_FLAGS:-} NVCC_APPEND_FLAGS=${NVCC_APPEND_FLAGS:-} NVCC_CCBIN=${NVCC_CCBIN:-}"
toolfile="$objdir/.toolchain"
printf '%s\n%s\n%s\n%s\n%s\n' "$schema" "$compiler_id" "$host_id" "$cc_id" "$env_id" > "$toolfile"

# deps_of <depfile>: the files a dependency file (one make rule, "obj: src dep \")
# lists, one absolute path a line.
deps_of() {
    local d
    while IFS= read -r d; do
        [ -n "$d" ] || continue
        d="${d//$'\x01'/ }"
        case "$d" in /*|[A-Za-z]:/*) echo "$d" ;; *) echo "$here/$d" ;; esac   # (C:/ when tried under Git Bash)
    done < <(sed -e ':a' -e '/\\$/N; s/\\\n/ /; ta' "$1" | tr '\n' ' ' | sed -e 's/\\ /\x01/g' -e 's/^[^:]*:[[:space:]]//' | tr -s ' \t' '\n\n')
}

# key <source> <depfile>: the object's key. Plain shell (sed, sha256sum): the build
# image may have no python3.
key() {
    local src="$1" dep="$2" d sum f
    local -a paths=()
    mapfile -t paths < <(deps_of "$dep")
    {
        cat "$toolfile"
        printf 'args:%s\nsource:%s %s\n' "$cargs" "$src" "$(sha256sum < "$src" | cut -d' ' -f1)"
        # One realpath and one sha256sum over all the files (a file gone since: "missing").
        [ ${#paths[@]} -gt 0 ] && realpath -m "${paths[@]}" | LC_ALL=C sort -u | while IFS= read -r f; do
            if [ -f "$f" ]; then printf '%s\0' "$f"; else printf 'missing %s\n' "$f" >&2; fi
        done | xargs -0 -r sha256sum 2>/dev/null | while IFS= read -r line; do
            sum="${line%% *}"; f="${line#* }"; f="${f# }"; f="${f#\*}"
            case "$f" in "$here"/*) echo "$sum  ${f#"$here"/}" ;; *) echo "$sum  <system>" ;; esac
        done | LC_ALL=C sort
    } 2>&1 | sha256sum | cut -d' ' -f1
}

# ── which objects are up to date ──────────────────────────────────────
todo=()
for src in $sources; do
    [ -f "$src" ] || { echo "$tag source not found: $src" >&2; exit 1; }
    n="${src%.*}"; n="${n##*/}"
    o="$objdir/$n$objext"; d="$objdir/$n.d"; k="$objdir/$n.key"
    if [ -f "$o" ] && [ -f "$d" ] && [ -f "$k" ] && [ "$(cat "$k")" = "$(key "$src" "$d" 2>/dev/null)" ]; then continue; fi
    todo+=("$src")
done

# ── shared object cache ───────────────────────────────────────────────
remote=0
if [ -n "$cbackend" ] && [ -n "$carch" ] && [ "${AMQL_CACHE:-1}" != 0 ] && command -v python3 >/dev/null; then
    ver="$(grep -o 'release [0-9]*\.[0-9]*' <<< "$compiler_id" | head -n1 | cut -d' ' -f2)"
    [ -n "$ver" ] || ver="$(grep -o '[0-9][0-9]*\.[0-9][0-9]*' <<< "$compiler_id" | head -n1)"
    if [ -n "$ver" ]; then
        case "$(uname -m)" in aarch64|arm64) cpu=arm64 ;; *) cpu=x64 ;; esac
        arch_key="$(printf '%s\n' ${carch//[;,]/ } | LC_ALL=C sort -u | paste -sd+ -)"
        target="$(echo "linux-$cpu-$cbackend$ver-$arch_key" | tr 'A-Z' 'a-z')"
        src_root="${AMQL_CACHE_SOURCE:-https://static.nullify.net/AMQL}"; src_root="${src_root%/}"
        case "$src_root" in file://*) src_root="${src_root#file://}" ;; esac
        share="${AMQL_CACHE_DEST:-}"; share="${share%/}"
        remote=1
    fi
fi

# receive <source> <key> <object>: fetch one object; 0 on a hit.
receive() {
    local rel="$target/obj/$1/$2.zip" tmp rc=1
    tmp="$(mktemp -d)"
    case "$src_root" in
    http://*|https://*) curl -fsSL --max-time 120 -o "$tmp/o.zip" "$src_root/$rel" 2>/dev/null ;;
    *) cp "$src_root/$rel" "$tmp/o.zip" 2>/dev/null ;;
    esac && python3 -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$tmp/o.zip" "$tmp/x" 2>/dev/null \
        && [ -f "$tmp/x/$(basename "$3")" ] && cp "$tmp/x/$(basename "$3")" "$3.tmp.$$" && mv -f "$3.tmp.$$" "$3" && rc=0
    rm -f "$3.tmp.$$"
    rm -rf "$tmp"
    return $rc
}

# send <source> <key> <object>: share one compiled object; never fails the build.
send() {
    { [ -n "$share" ] && [ "$share" != none ] && [ -d "$share" ]; } || return 0
    local dest="$share/$target/obj/$1/$2.zip" tmp
    [ -f "$dest" ] && return 0
    tmp="$(mktemp -d)"
    if python3 -c 'import sys,zipfile,os; z=zipfile.ZipFile(sys.argv[1],"w",zipfile.ZIP_DEFLATED); z.write(sys.argv[2],os.path.basename(sys.argv[2])); z.close()' "$tmp/o.zip" "$3" \
        && mkdir -p "$(dirname "$dest")" && cp "$tmp/o.zip" "$dest.partial.$$.$(hostname)" && mv -f "$dest.partial.$$.$(hostname)" "$dest"; then
        echo "$tag shared $1"
    else
        rm -f "$dest.partial.$$.$(hostname)"
        echo "$tag sharing $1 failed"
    fi
    rm -rf "$tmp"
}

# A clean build compiles everything: it never fetches (it still shares what it compiles).
if [ "$remote" = 1 ] && [ "$clean" != 1 ] && [ ${#todo[@]} -gt 0 ]; then
    left=()
    for src in "${todo[@]}"; do
        n="${src%.*}"; n="${n##*/}"
        o="$objdir/$n$objext"; d="$objdir/$n.d"; k="$objdir/$n.key"
        # The key needs the dependencies: from the last compile, else the preprocessor's (-M).
        if [ -f "$d" ]; then
            kk="$(key "$src" "$d" 2>/dev/null)"
        elif "$compiler" $cargs -M "$src" > "$objdir/$n.m.d" 2>/dev/null; then
            kk="$(key "$src" "$objdir/$n.m.d" 2>/dev/null)"
        else
            kk=""
        fi
        rm -f "$k"   # the object is about to be replaced: no key until it is whole
        if [ -n "$kk" ] && receive "$src" "$kk" "$o"; then
            [ -f "$d" ] || mv -f "$objdir/$n.m.d" "$d"
            printf '%s' "$kk" > "$k"
            echo "$tag fetched $src from the object cache"
        else
            left+=("$src")
        fi
        rm -f "$objdir/$n.m.d"
    done
    todo=("${left[@]+"${left[@]}"}")
fi

total=$(wc -w <<< "$sources")
if [ ${#todo[@]} -eq 0 ]; then
    echo "$tag all $total objects up to date in $objdir"
else
    echo "$tag compiling ${#todo[@]} of $total files ($((total - ${#todo[@]})) reused), $jobs at once: ${todo[*]}"
fi

# ── compile the stale ones, $jobs at a time ───────────────────────────
# compile_one <source>: compile, then write the key over the dependencies it read.
compile_one() {
    local src="$1" n o d k start rc to td mark changed
    n="${src%.*}"; n="${n##*/}"
    o="$objdir/$n$objext"; d="$objdir/$n.d"; k="$objdir/$n.key"
    to="$o.tmp.$BASHPID"; td="$d.tmp.$BASHPID"; mark="$objdir/$n.start.$BASHPID"
    rm -f "$k"
    # Inputs changed after this mark (an edit or a pull during the compile) leave the
    # object without a key: the next build compiles it again.
    : > "$mark"
    start=$SECONDS
    "$compiler" $cargs $uargs -c "$src" -o "$to" -MD -MF "$td" > "$objdir/$n.log" 2>&1
    rc=$?
    # (the host compiler echoes the file name: drop that line)
    grep -v -x -e "$src" -e "$(basename "$src")" -e "tmpxft_[^ ]*\.cpp" "$objdir/$n.log" || true
    rm -f "$objdir/$n.log"
    if [ $rc -ne 0 ]; then
        echo "$tag FAILED $src (exit $rc, $((SECONDS - start))s)"
        rm -f "$to" "$td" "$mark" "$o" "$d"
        return 1
    fi
    mv -f "$to" "$o" && mv -f "$td" "$d" || { rm -f "$to" "$td" "$mark"; return 1; }
    changed="$(deps_of "$d" | while IFS= read -r f; do [ "$f" -nt "$mark" ] && echo "$f"; done)"
    [ "$src" -nt "$mark" ] && changed="$src $changed"
    rm -f "$mark"
    if [ -n "$changed" ]; then
        echo "$tag compiled $src ($((SECONDS - start))s), but $(basename "$(printf '%s\n' $changed | head -n1)") changed meanwhile: not keyed, it compiles again next build"
        return 0
    fi
    local kk; kk="$(key "$src" "$d")" || return 1
    printf '%s' "$kk" > "$k"
    echo "$tag compiled $src ($((SECONDS - start))s)"
    [ "$remote" = 1 ] && send "$src" "$kk" "$o"
    return 0
}

started=$SECONDS
failed=0
running=0
for src in "${todo[@]+"${todo[@]}"}"; do
    if [ $running -ge "$jobs" ]; then
        wait -n || failed=1
        running=$((running - 1))
    fi
    [ $failed = 1 ] && break
    compile_one "$src" &
    running=$((running + 1))
done
while [ $running -gt 0 ]; do
    wait -n || failed=1
    running=$((running - 1))
done
if [ $failed = 1 ]; then echo "$tag compile FAILED" >&2; exit 1; fi
[ ${#todo[@]} -gt 0 ] && echo "$tag compiled ${#todo[@]} files in $((SECONDS - started))s"

# ── link ──────────────────────────────────────────────────────────────
objs=()
link_text="$(cat "$toolfile")
link:$largs
libs:$libs
out:$output"
unkeyed=0   # an object compiled while its inputs changed has no key: link, but not as up to date
for src in $sources; do
    n="${src%.*}"; n="${n##*/}"
    objs+=("$objdir/$n$objext")
    [ -f "$objdir/$n.key" ] || unkeyed=1
    link_text+="
$src $(cat "$objdir/$n.key" 2>/dev/null)"
done
link_key="$(printf '%s' "$link_text" | sha256sum | cut -d' ' -f1)"
stamp() { [ -f "$output" ] && stat -c '%s %Y' "$output"; }
if [ -f "$output" ] && [ -f "$objdir/link.key" ] && [ "$(cat "$objdir/link.key")" = "$link_key $(stamp)" ]; then
    echo "$tag $(basename "$output") up to date"
    exit 0
fi
rm -f "$objdir/link.key"
start=$SECONDS
# shellcheck disable=SC2086
"$compiler" $largs -o "$output" "${objs[@]}" $libs || { echo "$tag link FAILED" >&2; exit 1; }
[ $unkeyed = 1 ] || printf '%s' "$link_key $(stamp)" > "$objdir/link.key"
echo "$tag linked $(basename "$output") ($((SECONDS - start))s)"
exit 0
