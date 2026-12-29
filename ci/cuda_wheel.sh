#!/usr/bin/env bash
# Build and check a CUDA wheel: manylinux_2_34 x86_64, one CPython ABI, SASS for the given GPU architectures, version
# <version>+cu13. It runs inside the manylinux image of the CPU wheels (tool.cibuildwheel.linux in pyproject.toml):
#   1. GCC 16 and the dependency superbuild (ci/wheel_toolchain.sh) and the CUDA compiler components
#      (ci/install_cuda_redist.py with ci/cuda_redist.json) go into the toolchain prefix, which can be cached;
#   2. a copy of the source tree gets the version <version>+cu13, and the library of the device code,
#      libmymyr_cuda_kernels.so, is compiled from it into --kernels. It does not depend on Python: the wheels of every
#      CPython ABI of a release take the same one, and only this step takes hours;
#   3. the wheel is built from the copy with that library and jaxlib's XLA FFI headers
#      (ci/cuda_wheel_jaxlib_requirements.txt), so that it has the JAX targets of mymyr.rl.jax and
#      mymyr.encoding.jax, and with the pinned build requirements (ci/cuda_wheel_build_requirements.txt) without build
#      isolation; the benchmark drivers, which the wheel does not ship, are left out;
#   4. auditwheel repairs the wheel; the checks: the manylinux_2_34_x86_64 tag, the device code once, in
#      mymyr/lib/libmymyr_cuda_kernels.so, for exactly the requested architectures, binaries that need only glibc
#      (the CUDA runtime is linked statically and opens the driver, libcuda.so.1, at run time), and run paths that
#      stay inside the wheel ($ORIGIN);
#   5. the build tree is removed, and the wheel is installed into a fresh environment with the pinned test
#      requirements (ci/cuda_wheel_test_requirements.txt, torch 2.14 for CUDA 13.0 among them) and passes the CPU test
#      suite with no GPU visible, in a process that imports torch before mymyr.
#
# usage: ci/cuda_wheel.sh [--python ABI] [--archs LIST] [--out DIR] [--toolchain DIR] [--work DIR] [--kernels DIR]
#                         [--jobs N] [--cuda-jobs N] [--heavy-jobs N] [--nvcc-threads N] [--stage STAGE]
#                         [--minutes N | --deadline T]
#   --python     CPython ABI from /opt/python: cp314t (default), cp315t, cp314 or cp315
#   --archs      CMAKE_CUDA_ARCHITECTURES (default "80-real;90-real;100-real;120-real"); N-real is SASS, N-virtual PTX,
#                N both. SASS of compute capability X.y runs on the GPUs of capability X.z with z >= y
#   --out        receives the wheel (default: wheelhouse/ in the source tree)
#   --toolchain  GCC, the dependencies and CUDA (default /opt/mymyr-toolchain)
#   --work       the source copy, build trees, test environment, caches and temporary files
#                (default /tmp/mymyr-cuda-wheel); the build tree of the device code takes about 1.2 GB per
#                architecture, the test environment about 4.5 GB
#   --kernels    the directory of the device code's library, libmymyr_cuda_kernels.so with its id (default
#                --work/kernels). The stages that compile it write it there; all takes one that is there already, and
#                wheel requires it. A library of other sources is refused
#   --jobs       parallel build jobs (default: the number of CPUs)
#   --cuda-jobs  parallel nvcc compiles (default 2) besides those of the largest kernels; the compiler processes of
#                one architecture take about 1.3 GB on average, up to 5 GB
#   --heavy-jobs parallel nvcc compiles of the eight units of the largest kernels (default 1), up to 4.8 GB per
#                architecture, and up to 18 GB for sm_100 and sm_120
#   --nvcc-threads
#                architectures that one nvcc compile builds at once (default 1: one after another), each with the
#                memory above
#   --stage      all (default): steps 1 to 5, step 2 only if --kernels holds no library;
#                toolchain: step 1 only;
#                kernels: steps 1 and 2, the device code alone;
#                wheel: steps 1 and 3 to 5, with the device code of --kernels;
#                compile: the kernels stage, stopping the build cleanly at the time limit if it has not finished by
#                then;
#                resume: the build in --work that a compile or resume stage left (with the same --toolchain,
#                unchanged, and the same paths), stopping it at the time limit like compile. Ninja resumes it: what
#                compiled is not compiled again;
#                finish: the build that a compile or resume stage left, to its end, into --kernels; it fails if the
#                build has not finished at the time limit.
#                compile and resume write "finished" or "stopped" to --work/build-status; after "finished", resume
#                and finish have nothing left to do
#   --minutes    the time limit of the device code's build in minutes after the start of the script (default 270 for
#                compile and resume, none otherwise)
#   --deadline   the same limit as a Unix time in seconds, instead of --minutes (a CI job passes its own start plus its
#                budget, so that the time before the script, such as an image pull, counts too)
#
# In a container, with the source tree at /src (see "Building a CUDA wheel" in docs/cuda.md):
#   podman run --rm -v "$PWD":/src -v ~/.cache/mymyr-cuda-toolchain:/opt/mymyr-toolchain \
#       -v /scratch/mymyr-cuda-wheel:/work <image> bash /src/ci/cuda_wheel.sh --work /work
set -euo pipefail

python_abi=cp314t
archs="80-real;90-real;100-real;120-real"
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out=$repo/wheelhouse
toolchain=/opt/mymyr-toolchain
work=/tmp/mymyr-cuda-wheel
kernels=
jobs=$(nproc)
cuda_jobs=2
heavy_jobs=1
nvcc_threads=1
stage=all
minutes=
deadline=

usage() {
    sed -n '/^# usage:/,/^# In a container/p' "${BASH_SOURCE[0]}" | sed -e '$d' -e 's/^# \{0,1\}//' >&2
    exit 2
}
while [ $# -gt 0 ]; do
    case "$1" in
        --python) python_abi=$2 ;;
        --archs) archs=$2 ;;
        --out) out=$2 ;;
        --toolchain) toolchain=$2 ;;
        --work) work=$2 ;;
        --kernels) kernels=$2 ;;
        --jobs) jobs=$2 ;;
        --cuda-jobs) cuda_jobs=$2 ;;
        --heavy-jobs) heavy_jobs=$2 ;;
        --nvcc-threads) nvcc_threads=$2 ;;
        --stage) stage=$2 ;;
        --minutes) minutes=$2 ;;
        --deadline) deadline=$2 ;;
        *) usage ;;
    esac
    [ $# -ge 2 ] || usage
    shift 2
done
case "$python_abi" in
    cp3[0-9][0-9]t) python_dir=${python_abi%t}-$python_abi ;;
    cp3[0-9][0-9]) python_dir=$python_abi-$python_abi ;;
    *) echo "error: unknown CPython ABI '$python_abi'" >&2; exit 2 ;;
esac
case "$stage" in
    all | toolchain | kernels | wheel | compile | resume | finish) ;;
    *) echo "error: unknown stage '$stage'" >&2; exit 2 ;;
esac
python=/opt/python/$python_dir/bin/python
if [ ! -x "$python" ]; then
    echo "error: no $python: run this in the manylinux_2_34 image named in pyproject.toml" >&2
    exit 1
fi
[[ "$jobs" =~ ^[1-9][0-9]*$ && "$cuda_jobs" =~ ^[1-9][0-9]*$ && "$heavy_jobs" =~ ^[1-9][0-9]*$ &&
   "$nvcc_threads" =~ ^[1-9][0-9]*$ && "$minutes" =~ ^([1-9][0-9]*)?$ && "$deadline" =~ ^([1-9][0-9]*)?$ ]] || {
    echo "error: --jobs, --cuda-jobs, --heavy-jobs, --nvcc-threads, --minutes and --deadline must be positive" >&2
    exit 2
}
if [ -n "$minutes" ] && [ -n "$deadline" ]; then
    echo "error: pass --minutes or --deadline, not both" >&2
    exit 2
fi
if [ -z "$deadline" ]; then
    case "$stage" in compile | resume) minutes=${minutes:-270} ;; esac
    [ -z "$minutes" ] || deadline=$(($(date +%s) + minutes * 60))
fi

# the SASS and PTX that --archs asks for, named as cuobjdump lists them (sm_N), sorted and space-separated
sass=() ptx=()
IFS=';' read -r -a arch_list <<< "$archs"
for a in "${arch_list[@]}"; do
    case "$a" in
        *-real) sass+=("sm_${a%-real}") ;;
        *-virtual) ptx+=("sm_${a%-virtual}") ;;
        [0-9]*) sass+=("sm_$a"); ptx+=("sm_$a") ;;
        *) echo "error: --archs takes N, N-real or N-virtual entries, not '$a'" >&2; exit 2 ;;
    esac
done
[ ${#sass[@]} -gt 0 ] || { echo "error: --archs names no real architecture" >&2; exit 2; }
want_sass=$(printf '%s\n' "${sass[@]}" | sort -u | tr '\n' ' ')
want_ptx=$(printf '%s\n' ${ptx[@]+"${ptx[@]}"} | sed '/^$/d' | sort -u | tr '\n' ' ')

mkdir -p "$out" "$work"
out=$(cd "$out" && pwd)
work=$(cd "$work" && pwd)
kernels=${kernels:-$work/kernels}
mkdir -p "$kernels"
kernels=$(cd "$kernels" && pwd)
kernels_library=$kernels/libmymyr_cuda_kernels.so
# everything the build writes stays under --work: the container's own file system may be small
export TMPDIR=$work/tmp PIP_CACHE_DIR=$work/cache/pip XDG_CACHE_HOME=$work/cache
export PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
# the dependency superbuild and the wheel build both take --jobs (CMake builds and Ninja default to all CPUs)
export CMAKE_BUILD_PARALLEL_LEVEL=$jobs
mkdir -p "$TMPDIR"
start=$SECONDS
step() {
    printf '\n== %s (%d min, %s free in %s)\n' "$1" $(((SECONDS - start) / 60)) \
        "$(df -h --output=avail "$work" | tail -1 | tr -d ' ')" "$work"
}

src=$work/src
build_venv=$work/venv-build
kernel_build=$work/build-kernels
xla_include=$work/jaxlib/jaxlib/include
resuming=no
case "$stage" in resume | finish) resuming=yes ;; esac
# a compile or resume stage that finished has put the library into --kernels and removed its build tree
if [ $resuming = yes ] && [ "$(cat "$work/build-status" 2> /dev/null || true)" = finished ] &&
    [ -e "$kernels_library" ] && [ -e "$kernels/mymyr_cuda_kernels.id" ]; then
    step "done: the device code is built already, in $kernels"
    exit 0
fi
build_kernels=yes build_wheel=no
case "$stage" in
    all)
        build_wheel=yes
        if [ -e "$kernels_library" ]; then
            build_kernels=no
        fi
        ;;
    wheel)
        build_kernels=no build_wheel=yes
        [ -e "$kernels_library" ] || { echo "error: no $kernels_library: run the kernels stage first" >&2; exit 1; }
        ;;
esac
if [ $resuming = yes ]; then
    # the source copy keeps the modification times the build tree was made with; a fresh copy would rebuild it all
    for path in "$src/pyproject.toml" "$build_venv/bin/python" "$kernel_build/CMakeCache.txt"; do
        [ -e "$path" ] || { echo "error: no $path: run the compile stage with this --work first" >&2; exit 1; }
    done
fi

step "toolchain in $toolchain"
bash "$repo/ci/wheel_toolchain.sh" "$toolchain"
"$python" -I "$repo/ci/install_cuda_redist.py" "$repo/ci/cuda_redist.json" "$toolchain/cuda"
[ "$stage" != toolchain ] || { step "done: toolchain in $toolchain"; exit 0; }
export CC=$toolchain/gcc/bin/x86_64-conda-linux-gnu-gcc CXX=$toolchain/gcc/bin/x86_64-conda-linux-gnu-g++
export PATH=$toolchain/gcc/bin:$toolchain/cuda/bin:$PATH
readelf=$toolchain/gcc/bin/x86_64-conda-linux-gnu-readelf
strip=$toolchain/gcc/bin/x86_64-conda-linux-gnu-strip
nvcc=$toolchain/cuda/bin/nvcc
"$nvcc" --version | tail -2

if [ $resuming = no ]; then
    # the status of an earlier build says nothing about the one that starts here
    [ $build_kernels = no ] || rm -f "$work/build-status"
    step "source copy with the CUDA wheel version, the build requirements"
    rm -rf "$src" "$kernel_build" "$work/build" "$work/dist" "$work/repaired" "$work/jaxlib" "$build_venv"
    mkdir -p "$src"
    tar -C "$repo" -cf - --exclude=./.git --exclude=./build --exclude='./.venv*' --exclude=./.claude \
        --exclude=./.work --exclude=./wheelhouse --exclude=./dist --exclude='./.ci-*' --exclude=__pycache__ . |
        tar -C "$src" -xf -
    "$python" -I "$src/ci/set_rehearsal_version.py" --local cu13
    "$python" -m venv "$build_venv"
    "$build_venv/bin/python" -m pip install --quiet --require-hashes --only-binary=:all: \
        -r "$src/ci/cuda_wheel_build_requirements.txt"
fi
version=$("$python" -I -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["project"]["version"])' \
    "$src/pyproject.toml")

# nvcc's default compression mode leaves part of the device code uncompressed; "size" compresses all of it, the rest
# to about two thirds of the default's size, and the driver loads it as fast
cuda_flags="--compress-mode=size"
if [ "$nvcc_threads" -gt 1 ]; then
    cuda_flags+=" --threads=$nvcc_threads"
fi

if [ $build_kernels = yes ]; then
    step "build the device code of mymyr $version, CUDA architectures $archs"
    rm -f "$work/build-status" "$kernels_library" "$kernels/mymyr_cuda_kernels.id"
    # Ninja stops cleanly at the time limit (ci/run_until.py), and a resume or finish stage resumes it
    until=()
    if [ -n "$deadline" ]; then
        until=("$python" -I "$repo/ci/run_until.py" "$deadline" --)
    fi
    if [ $resuming = no ]; then
        # no line tables (MYMYR_CUDA_LINEINFO): they take room in the wheel, and only a profiler reads them
        "$build_venv/bin/cmake" -S "$src" -B "$kernel_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
            -DMYMYR_CUDA=ON -DMYMYR_CUDA_LINEINFO=OFF -DMYMYR_FRONTEND=OFF -DMYMYR_TESTS=OFF -DMYMYR_BENCH=OFF \
            -DMYMYR_INSTALL_SDK=OFF -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_CUDA_ARCHITECTURES="$archs" \
            -DCMAKE_JOB_POOLS="cuda_compile=$cuda_jobs;cuda_compile_heavy=$heavy_jobs" \
            -DCMAKE_CUDA_FLAGS="$cuda_flags"
    fi
    status=0
    ${until[@]+"${until[@]}"} "$build_venv/bin/cmake" --build "$kernel_build" --target mymyr_cuda_kernels \
        -j "$jobs" || status=$?
    if [ $status -eq 75 ]; then
        if [ "$stage" = compile ] || [ "$stage" = resume ]; then
            echo stopped > "$work/build-status"
            step "done: build stopped at the time limit, resume it with --stage resume or finish"
            exit 0
        fi
        echo "error: the build did not finish within the time limit; resume it with --stage finish," \
             "or build fewer architectures (--archs)" >&2
        exit 1
    fi
    [ $status -eq 0 ] || { echo "error: the build failed" >&2; exit $status; }
    # the symbols that other programs link to are the dynamic ones, which stripping keeps
    "$strip" --strip-unneeded -o "$kernels_library" "$kernel_build/cuda/libmymyr_cuda_kernels.so"
    cp "$kernel_build/cuda/mymyr_cuda_kernels.id" "$kernels/"
    rm -rf "$kernel_build"
    ls -l "$kernels_library"
fi
if [ "$stage" = compile ] || [ "$stage" = resume ]; then
    echo finished > "$work/build-status"
fi
if [ $build_wheel = no ]; then
    step "done: the device code is in $kernels, build the wheels with --stage wheel --kernels"
    exit 0
fi

step "build mymyr $version for $python_abi, with the device code of $kernels"
rm -rf "$work/dist" "$work/jaxlib" "$work/build"
"$python" -m pip install --quiet --no-deps --require-hashes --only-binary=:all: --target "$work/jaxlib" \
    -r "$src/ci/cuda_wheel_jaxlib_requirements.txt"
[ -f "$xla_include/xla/ffi/api/ffi.h" ] || { echo "error: no XLA FFI headers in $xla_include" >&2; exit 1; }
"$build_venv/bin/python" -m pip wheel -v --no-deps --no-build-isolation -w "$work/dist" \
    -C build-dir="$work/build/{wheel_tag}" \
    -C cmake.version=">=4.4" \
    -C cmake.define.MYMYR_DEPS_PREFIX="$toolchain/deps" \
    -C cmake.define.MYMYR_CUDA=ON \
    -C cmake.define.MYMYR_CUDA_KERNELS_DIR="$kernels" \
    -C cmake.define.MYMYR_ORIGIN_RUNPATHS_ONLY=ON \
    -C cmake.define.CMAKE_CUDA_COMPILER="$nvcc" \
    -C cmake.define.CMAKE_CUDA_ARCHITECTURES="$archs" \
    -C cmake.define.MYMYR_XLA_FFI_INCLUDE="$xla_include" \
    "$src" || { echo "error: the build failed" >&2; exit 1; }
raw=("$work"/dist/mymyr-*.whl)
[ ${#raw[@]} -eq 1 ] || { echo "error: expected one wheel in $work/dist" >&2; exit 1; }

step "repair and check the wheel"
rm -rf "$work/repaired"
# the device code's library stays where the extension looks for it, in mymyr/lib
auditwheel repair --plat manylinux_2_34_x86_64 --exclude libcuda.so.1 --exclude libcudart.so.13 \
    --exclude libmymyr_cuda_kernels.so -w "$work/repaired" "${raw[0]}"
repaired=("$work"/repaired/mymyr-"$version"-*.whl)
[ ${#repaired[@]} -eq 1 ] || { echo "error: expected one repaired wheel in $work/repaired" >&2; exit 1; }
wheel=${repaired[0]}
auditwheel show "$wheel"
case "$(basename "$wheel")" in
    mymyr-"$version"-*-"$python_abi"-manylinux_2_34_x86_64.whl) ;;
    *) echo "error: unexpected wheel name $(basename "$wheel")" >&2; exit 1 ;;
esac
check=$work/check
rm -rf "$check"
"$python" -I -m zipfile -e "$wheel" "$check"
status=0
while IFS= read -r -d '' so; do
    needed=$("$readelf" -d "$so" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | sort | tr '\n' ' ')
    echo "${so#"$check"/}: NEEDED $needed"
    for lib in $needed; do
        case "$lib" in
            libc.so.6 | libm.so.6 | ld-linux-x86-64.so.2 | libpthread.so.0 | libdl.so.2 | librt.so.1) ;;
            libmymyr_cuda_kernels.so) ;;
            *) echo "error: ${so#"$check"/} needs $lib" >&2; status=1 ;;
        esac
    done
    # the loader searches the run path before the system's directories: nothing of the build host, and no empty entry,
    # which is the current directory
    run_path=$("$readelf" -d "$so" | sed -nE 's/.*\((RPATH|RUNPATH)\).*\[(.*)\]/\2/p')
    entries=()
    # the ':' that is added keeps an empty entry at the end
    [ -z "$run_path" ] || IFS=: read -r -a entries <<< "$run_path:"
    for entry in ${entries[@]+"${entries[@]}"}; do
        case "$entry" in
            '$ORIGIN' | '$ORIGIN'/*) ;;
            *) echo "error: ${so#"$check"/} has the run path entry '$entry', outside the wheel" >&2; status=1 ;;
        esac
    done
done < <(find "$check" -name '*.so' -print0)
library=$check/mymyr/lib/libmymyr_cuda_kernels.so
copies=$(find "$check" -name 'libmymyr_cuda_kernels*' | wc -l)
if [ ! -f "$library" ] || [ "$copies" -ne 1 ]; then
    echo "error: expected mymyr/lib/libmymyr_cuda_kernels.so, once, in the wheel" >&2
    exit 1
fi
core=("$check"/mymyr/_core*.so)
if ! "$readelf" -d "${core[0]}" | grep -q 'R.*PATH.*\$ORIGIN/lib'; then
    echo "error: the extension does not look for the device code's library in \$ORIGIN/lib" >&2
    status=1
fi
# the compute capabilities of the GPU code of one kind (elf: SASS, ptx) in a binary, sorted and space-separated
gpu_code() {
    { cuobjdump "--list-$1" "$2" 2> /dev/null || true; } | { grep -o "sm_[0-9]*[a-z]*\.$3" || true; } |
        sed "s/\.$3\$//" | sort -u | tr '\n' ' '
}
have_sass=$(gpu_code elf "$library" cubin)
have_ptx=$(gpu_code ptx "$library" ptx)
echo "SASS: $have_sass PTX: ${have_ptx:-none}"
if [ "$have_sass" != "$want_sass" ] || [ "$have_ptx" != "$want_ptx" ]; then
    echo "error: the GPU code of libmymyr_cuda_kernels.so is SASS '$have_sass' and PTX '$have_ptx'," \
         "expected SASS '$want_sass' and PTX '$want_ptx'" >&2
    status=1
fi
if [ -n "$(gpu_code elf "${core[0]}" cubin)$(gpu_code ptx "${core[0]}" ptx)" ]; then
    echo "error: the extension holds GPU code, which belongs in libmymyr_cuda_kernels.so alone" >&2
    status=1
fi
[ $status -eq 0 ] || exit 1
ls -l "$wheel"
# the tests need none of the build, and its disk space goes to their environment
rm -rf "$check" "$work/build" "$work/dist" "$work/jaxlib" "$build_venv"

step "test the wheel with the CPU suite, no GPU visible, torch imported first"
venv=$work/venv-test
rm -rf "$venv" "$work/consumer-"*
"$python" -m venv "$venv"
"$venv/bin/python" -m pip install --quiet --no-cache-dir --require-hashes --no-deps --only-binary=:all: \
    -r "$src/ci/cuda_wheel_test_requirements.txt"
"$venv/bin/python" -m pip install --quiet --no-cache-dir --force-reinstall --no-deps "$wheel"
bash "$src/tests/parity/fetch_data.sh" "$work/test-data"
mkdir -p "$work/test-run"
(
    cd "$work/test-run"
    export MYMYR_PARITY_DATA=$work/test-data CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
    "$venv/bin/python" "$src/ci/check_cuda_install.py" --version "$version" --archs "${want_sass//sm_/}" \
        --wheel "$wheel" --torch 2.14 --task "$src/tests/data/tasks/blocks__probBLOCKS-8-0.txt"
    "$venv/bin/python" "$src/ci/run_pytest.py" --runtimes none --import-first torch -W error -q -rs \
        -p no:cacheprovider "$src/tests/python" "$src/tests/parity/python"
    PATH=$venv/bin:$PATH bash "$src/ci/check_cmake_consumer.sh" \
        "$("$venv/bin/python" -c 'import mymyr; print(mymyr.get_cmake_dir())')" "$work/consumer"
)

cp "$wheel" "$out/"
step "done: $out/$(basename "$wheel")"
