# CUDA

The optional CUDA backend needs an NVIDIA GPU at runtime. The wheels on PyPI contain the CPU backend; the GitHub
Releases after 0.1.0 carry CUDA wheels for Linux ([Installing a CUDA wheel](#installing-a-cuda-wheel)). For a source
build, set `MYMYR_CUDA=ON` and `CMAKE_CUDA_COMPILER` during the CMake configure or Python package build. The device
searches and generators take the options and return the result fields of the CPU ones
([API conventions](conventions.md)); a device result adds `counters`, a dict of device counts and times.

## Installing a CUDA wheel

The [GitHub Releases](https://github.com/maichmueller/mymyr/releases) after 0.1.0 carry CUDA wheels next to the CPU
wheels (v0.1.0 has CPU wheels only), with the local version `<version>+cu13`, e.g.
`mymyr-<version>+cu13-cp314-cp314t-manylinux_2_34_x86_64.whl`:

- Linux x86_64 with glibc 2.34 or newer, CPython 3.14 and 3.15, standard and free-threaded (`cp314`, `cp314t`,
  `cp315`, `cp315t`);
- GPUs of compute capability 8.x, 9.x, 10.x and 12.x ([Which GPUs a build runs on](#which-gpus-a-build-runs-on)):

  | Compute capability | GPUs, for example |
  |---|---|
  | 8.0, 8.6, 8.9 | A30, A100; A10, A40, RTX 30 series; L4, L40S, RTX 40 series |
  | 9.0 | H100, H200 |
  | 10.0, 10.3 | B100, B200, B300 |
  | 12.0 | RTX 50 series, RTX PRO Blackwell |

  Other GPUs, such as the T4 (7.5), need a wheel built for them ([Building a CUDA wheel](#building-a-cuda-wheel));
- an NVIDIA driver 580 or newer ([Driver](#driver)); the CUDA runtime is linked into the wheel, so no CUDA toolkit is
  needed;
- the XLA FFI targets of `mymyr.rl.jax` and `mymyr.encoding.jax`; JAX and torch are installed separately. The wheels
  are tested with torch 2.14 for CUDA 13.0 loaded first in the same process.

The device code is in `mymyr/lib/libmymyr_cuda_kernels.so`, once, which the Python extension and C++ programs built
against the package load ([C++ package](cpp-package.md)). The library belongs to the extension it was built with: an
import with another one says that the installation is mixed up and to reinstall.

PyPI has no `+cu13` files: ask for the version and add the release's assets as a source of packages, with
`<version>` the release's version,

```bash
uv venv .venv --python 3.14t
uv pip install --python .venv/bin/python "mymyr==<version>+cu13" \
    --find-links https://github.com/maichmueller/mymyr/releases/expanded_assets/v<version>
```

or install a wheel by its URL, with the `+` written as `%2B`:

```bash
uv pip install --python .venv/bin/python \
    https://github.com/maichmueller/mymyr/releases/download/v<version>/mymyr-<version>%2Bcu13-cp314-cp314t-manylinux_2_34_x86_64.whl
```

`pip install` takes the same arguments. `mymyr.build_info()` names the toolkit and the GPU code of the build, e.g.
`mymyr <version>+cu13 (Release, gcc 16.1.0, CUDA 13.4.92, sm_80 sm_90 sm_100 sm_120)`.

## Which GPUs a build runs on

A GPU runs the machine code (SASS, `sm_<n>`) of its own major compute capability that is not newer than it: code for
8.0 runs on every 8.x GPU, code for 8.9 not on an 8.6 one, and no 8.x code runs on a 9.0 GPU. PTX (`compute_<n>`) runs
on every GPU from its compute capability on; the driver compiles it for the GPU at the first use. A build with neither
for a GPU refuses to make a context on it, with an error that names the device and the build's GPU code.

## Building

The device code is C++23, compiled by nvcc with the project's GCC 16 as its host compiler (the host code stays C++26).
The configure step refuses an older setup with a message:

- CUDA Toolkit 13.4 or newer (nvcc 13.4 is the first to accept GCC 16 and `-std=c++23` in both compilation passes),
  with the CUDA runtime and CCCL headers;
- CMake 4.4 or newer (the first to map CUDA C++23 to nvcc's flag; `pip install "cmake>=4.4"` provides it).

nvcc's host compiler is the C++ compiler when that is GCC; `CMAKE_CUDA_HOST_COMPILER` or the `CUDAHOSTCXX` environment
variable choose another. Its standard library must be the one the C++ side uses, because both link into one binary.
`CMAKE_CUDA_ARCHITECTURES` defaults to `native` (SASS for the visible GPU). For a build that runs on several GPU
generations, list real architectures, and a virtual one only for the newest, e.g.
`-DCMAKE_CUDA_ARCHITECTURES="80-real;90-real;100-real;120"`: `120` adds SASS and PTX for sm_120.

The device code builds into the shared library `libmymyr_cuda_kernels.so` (the target `mymyr_cuda_kernels`), the host
code into the static `libmymyr_cuda.a` that links it. The library depends on neither Python nor the rest of mymyr, so
one build of it serves several others of the same sources: `-DMYMYR_CUDA_KERNELS_DIR=<dir>` links the library in
`<dir>` with its `mymyr_cuda_kernels.id` (both written by `ci/cuda_wheel.sh --stage kernels`) instead of compiling the
device code, and refuses one of other sources. The device code has line information for profilers;
`-DMYMYR_CUDA_LINEINFO=OFF` leaves it out, for smaller binaries.

The test that checks the device Philox generator against cuRAND's is built when the toolkit provides cuRAND's headers
(`libcurand-dev-13-4` on Debian and Ubuntu); without them it is not built, and the library does not need them.

## Building a CUDA wheel

`ci/cuda_wheel.sh` builds the release's CUDA wheels, and builds a wheel for other GPUs or Python ABIs the same way. It
runs in the manylinux image of the release wheels (`manylinux-x86_64-image` under `[tool.cibuildwheel.linux]` in
`pyproject.toml`): it installs GCC 16, the dependencies and the CUDA 13.4 compiler (checksums in `ci/cuda_redist.json`)
into a toolchain directory that later builds reuse, compiles the device code into `libmymyr_cuda_kernels.so` with the
version `<version>+cu13`, builds the wheel with that library and pinned build requirements, repairs it with auditwheel,
checks that it needs only glibc and holds exactly the requested GPU code, and runs the CPU test suite on it with torch
loaded first. It needs network access; its work directory takes about 1.2 GB per architecture for the build tree of
the device code, which it removes before the test environment (about 4.5 GB) is installed, and the toolchain directory
about 1.7 GB.

Nearly all of the compile time is the device code's, and per architecture (cicc and ptxas; the front end that the
architectures share is a few percent): `--archs` with the GPUs you run on alone is the fastest way to a wheel.
`--nvcc-threads` builds the architectures of a compile at once and `--heavy-jobs` runs several compiles of the largest
kernels side by side. The script compresses the device code with nvcc's `--compress-mode=size`, which makes the
library a third smaller than nvcc's default; the driver loads it as fast. The stages split the work:

- `--stage kernels` compiles the device code into `--kernels` (default `<work>/kernels`); `--stage wheel` builds the
  wheel of one ABI with the library there, in minutes. The default, `--stage all`, does both, and compiles nothing if
  `--kernels` holds a library already;
- `--stage compile --minutes N` compiles the device code and stops cleanly N minutes after the script started
  (`--deadline T` at the Unix time T instead), `--stage resume` on the same work directory and toolchain resumes it and
  stops it the same way, and `--stage finish` resumes it to its end. Once the build has finished, `resume` and `finish`
  have nothing left to do. The CUDA wheel workflow splits the device code across up to four jobs this way.

From the repository root, with podman (`docker run` takes the same arguments):

```bash
image=$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["tool"]["cibuildwheel"]["linux"]["manylinux-x86_64-image"])')
mkdir -p ~/.cache/mymyr-cuda-toolchain /scratch/mymyr-cuda-wheel
podman run --rm -v "$PWD":/src -v ~/.cache/mymyr-cuda-toolchain:/opt/mymyr-toolchain \
    -v /scratch/mymyr-cuda-wheel:/work "$image" \
    bash /src/ci/cuda_wheel.sh --python cp314t --archs "80-real" --work /work --out /work/wheelhouse
```

With apptainer, convert the image once (set `APPTAINER_TMPDIR` to a local disk if unpacking fails on a network file
system), then run the script in it:

```bash
apptainer build manylinux_2_34.sif "docker://$image"
apptainer exec --containall --bind "$PWD":/src --bind ~/.cache/mymyr-cuda-toolchain:/opt/mymyr-toolchain \
    --bind /scratch/mymyr-cuda-wheel:/work manylinux_2_34.sif \
    bash /src/ci/cuda_wheel.sh --python cp314t --archs "80-real" --work /work --out /work/wheelhouse
```

`--archs` takes `CMAKE_CUDA_ARCHITECTURES` (SASS for the GPUs you run on: `80-real` for every 8.x GPU, `90-real` for
H100 and H200, `100-real` for B200; `75-real` for a T4), `--python` a CPython ABI of the image (`cp314`, `cp314t`,
`cp315`, `cp315t`), and `--jobs`, `--cuda-jobs` and `--heavy-jobs` bound the parallel compiles (nvcc needs about
1.3 GB per architecture of a compile on average and up to 5 GB; the eight units of the largest kernels need up to
4.8 GB up to `90-real` and up to 18 GB with `100-real` or `120-real`, so give such a build 24 GB or more);
`ci/cuda_wheel.sh --help` lists the options. The wheel lands in `--out`. To
test it on the GPU, run
`ci/attach_cuda_wheels.sh --dry-run --dir /scratch/mymyr-cuda-wheel/wheelhouse --python <python3.14t> --abis cp314t --archs 80 v<version>`
from a checkout of the same version on a GPU node: it installs the pinned test requirements (torch 2.14 for CUDA 13.0
among them) and the wheel into a fresh environment that also sees the interpreter's JAX, checks that the
environment's mymyr is the wheel's and exchanges arrays with torch on GPU 0, and runs the CUDA tests on GPU 0.

### The CUDA wheels of a release

A release gets its CUDA wheels from one large Linux host. From a checkout of the tag, `ci/local_cuda_wheels.sh`
compiles the device code once for the release's architectures (`--archs`, default
`80-real;90-real;100-real;120-real`) and builds the wheels of every ABI (`--python`, default
`cp314 cp314t cp315 cp315t`) with it, with `ci/cuda_wheel.sh` in the same image, the device code and each ABI in a
container of its own:

```bash
ci/local_cuda_wheels.sh --toolchain ~/.cache/mymyr-cuda-toolchain --work /scratch/mymyr-cuda-wheels \
    --out /scratch/mymyr-cuda-wheels/wheelhouse --cpus 64 --memory-gb 120
```

It runs podman, docker or apptainer (`--engine`; the first installed by default). `--cpus` and `--memory-gb` are what
all builds may use together (default: the online cores and the available memory). The device code gets as many jobs
as the cores and the memory allow: 1.5 GB per architecture of a compile, and for the largest kernels, of which up
to three compile at a time, 5 GB, or 19 GB with `100-real` or `120-real` (ptxas takes up to 18 GB for them). The
release's architectures thus need 21 GB or more. Then the wheels, host code and tests only, build side by side.
podman and docker limit each container's memory.
`--parallel`, `--jobs`, `--cuda-jobs`, `--heavy-jobs` and `--nvcc-threads` set these numbers instead, and `--dry-run`
prints them with the container commands. `--kernels <dir>` takes the device code of an earlier run
(`<work>/device-code/kernels`) instead of compiling it. The toolchain directory is filled by the first run and reused;
the work directory holds a work directory and a log per build. Then, from the same checkout on a machine with a GPU,

```bash
ci/attach_cuda_wheels.sh --dry-run --dir /scratch/mymyr-cuda-wheels/wheelhouse \
    --python <python3.14> --python <python3.14t> --python <python3.15> --python <python3.15t> v<version>
```

tests every wheel on GPU 0, and the same command without `--dry-run` attaches them to the GitHub Release of the tag.
Without such a host, a manual run of the CUDA wheel workflow (`cuda-wheels.yml`, with the tag as its input) builds
the same wheels on GitHub's runners in a chain of jobs, which compiles the device code once over up to 18 hours, and
`ci/attach_cuda_wheels.sh --run <run id>` takes the wheels from the run's artifacts.

## Driver

Device code built with a CUDA 13.x toolkit runs on NVIDIA drivers 580 or newer through CUDA minor-version
compatibility, as SASS for the GPU's own architecture. PTX is compiled by the driver at load time and needs a driver
that knows the toolkit's PTX version (newer than the minimum for SASS), so build SASS for every GPU generation you
run on and keep PTX only as the forward-compatible fallback for GPUs newer than the build
([Which GPUs a build runs on](#which-gpus-a-build-runs-on)).

Device operations include task upload and smoke kernels, BrFS, multi-IW, LIW and rollouts; batched grounded
h-max, h-add, h-FF, h² and set-additive; A*, weighted A*, GBFS, the anytime search and enforced hill-climbing;
state-space generation; and the device path for
`mymyr.rl.expand`. Device arrays can exchange data with JAX and torch through DLPack. `mymyr.cuda.Context` owns a stream-ordered memory pool; set `max_bytes=` to
cap it. Arrays and device tasks keep their context alive.

Collecting an array while its allocation stream or a recorded DLPack consumer stream is capturing retains its
storage until that graph, its executable clones and their outstanding launches are released. This also applies
to warm-up outputs collected during capture on a torch side stream. Reclamation runs on a host worker, so a live
graph can keep the context's `usage()["used"]` elevated even after `synchronize()`. Release the graph and its
executables to return that storage to the pool; subsequent context calls observe completed reclamation.

The encoding helpers `literal_slots`, `literal_keys` and `literal_masks` resolve CUDA torch arrays of table predicate
ids and instance-local object ids into slots, literal keys and goal or subgoal masks. They support both frozen atom
layouts and CUDA graph capture after warming the encoder on the capture stream; invalid inputs report value 4 in a
device status scalar. `goal_of_target` and `goal_masks_of` make the goal target that a policy picked the goal of
another encoding, without a host wait. See [Encoding on the device](encoding.md#encoding-on-the-device) for shapes and
the torch custom ops.

`rl.match_first` matches lifted goal templates using the same canonical binding order as the host. Upload the packed
templates and sorted literal index once with `templates.to("cuda:0")` (or `upload(stream)`). The result's flags,
bindings, global template ids, counts and status stay on the device. `first=True` stops at the first matched template;
a fixed capacity pads outputs and reports truncation through status. Negative and static literals are supported;
derived literals require supplied derived words. Device templates support up to 64 variables. Each row and template
is searched by one warp within the step budget `max_steps`; status bit 3 (value 8) reports an exhausted search, which
leaves that template unmatched. Warm on the capture stream and keep templates and graph buffers alive through replay. The launcher `cuda::launch_match_first` uses
caller-owned buffers without allocation or synchronization; `mymyr::match_first` has a torch fake. See
[Lifted hindsight relabelling](rl.md#lifted-hindsight-relabelling) for shapes, status bits and examples.

`rl.her_relabel_lifted` extracts hindsight segments from reached and starting state windows using uploaded goal
templates. It hashes full rows, matches canonical first bindings, scans backwards within each episode and applies
a global generation cap in environment order. Padded metadata, fluent/derived goals, per-transition rewards and
status remain on the device. The matcher budget flag propagates as status bit 3; segment overflow uses bit 0.
Warm on the capture stream before capture. `cuda::launch_her_relabel_lifted` uses caller-owned fixed scratch and
outputs without allocation or synchronization; the torch op has fixed output shapes for compilation. See
[the lifted hindsight examples](rl.md#lifted-hindsight-relabelling).

CUDA upload, expansion, BrFS, multi-IW, LIW, rollouts, state spaces, RL environments and A*/GBFS support numeric fluent
values, preconditions, effects, goals and metric costs. Public state rows preserve CPU I32/F64 encoding; internal
numeric rows hold one canonical double per fluent slot. An expansion (`rl.expand` of device rows, and the searches,
lookaheads and observations built on it) takes a table of several numeric instances in one batch, mixed widths
included, as it takes a classical table: each row is read and written by the slots of its instance. Classical tasks
retain their atom-only layout and device kernels.

The device heuristic kinds are `"max"`, `"add"`, `"ff"`, `"h2"`, `"set_additive"` and `"lmcut"`; `"blind"` is also
accepted by device A* and GBFS.
Relaxation ignores numeric values and constraints as on the CPU, and the heuristic costs are the CPU heuristics'
(`costs="auto"` by default: the task's objective); real costs must stay below 2^31 units of their cost scale. Numeric
searches support fractional and state-dependent action costs. Cost-only classical searches require integral,
state-independent costs. Numeric A*/GBFS use
a host double-priority heap for CPU eager ordering, with device successor, cost and heuristic evaluation: a step expands
up to `batch` (at most 64) of the next open nodes together, and the plan, states and counts are the CPU search's whatever
the batch. The [device searches](#device-searches) below take weights and cost bounds.

Multi-IW, batched IW(1) and rollouts accept `(positive_slots, negative_slots)` tuples or `GroundCondition` goals with
fluent and derived literals and numeric constraints. Multi-IW/batched IW lists select one conjunction per start;
rollouts take one conjunction shared by their seeds. Derived goals use the device axiom closure or the CPU axiom
fallback. Numeric goal expressions use at most 64 stack values. Callable goals and any-of alternatives within one
search require CPU search; device A*/GBFS use the task goal. See [Formula values](formulas.md) for goal construction.
The bindings reject goals simplified as impossible because of static literals or unreachable positive atoms.

Exact device IW reproduces each CPU search's status, plan, goal state and per-pass counts with matching options,
including `max_states`, `max_expanded`, `max_expanded_local` and `max_depth`, unless a pass's novelty table exceeds `table_bytes` (see
below). Python `multi_iw` and `batched_iw1` have no next-layer limit and equal `search.iw` with the default `"queue"`
order. The C++ `MultiIwOptions::max_next_layer_states` corresponds to
CPU `IwOptions::layers` with `Kind::InOrder` and the same limit (in Python `search.iw(layer_order="in_order",
max_next_layer_states=...)`); for rollouts it corresponds to `Kind::Randomized` with the same seed, and `rollouts`
and `search.find_rollouts_parallel` take the same `max_next_layer_states=`. Filling the next layer stops generation
and discards the rest of the current layer; it can change the tree even when `max_states` is identical. An unlimited
CPU queue is therefore a different search from a device search with a finite next-layer limit. Positive
`max_seconds` limits depend on elapsed wall time and do not guarantee equal trees or counts between backends or launch
configurations.

`cuda.liw(task_or_table, starts, landmarks=graph, ...)` runs the width-0 pass, then LIW(1) and, with `max_width=2`,
LIW(2) from every start (the default is `max_width=1`): search i has the status, plan, goal state and per-pass counts
of `search.liw(task, start=starts[i], max_width=max_width, ...)` whatever the group and chunk sizes. `landmarks` is one
`search.FactLandmarkGraph` shared by every search or a sequence with one graph per start (`None`: every state has the
BOT coordinate); `disjunctive`, `all_private` and `unshared_atoms` group the landmarks into ranks as in `search.liw`.
Over a TaskTable or TaskSuite, `task_ids` selects each search's instance (a shared graph belongs to one instance, so
several instances take one graph per start, or `None`). `cuda.rollouts(..., landmarks=...)` runs randomized LIW with
one graph for every seed or one per seed; rollout k equals
`search.liw(..., max_width=max_width, layer_order="randomized", seed=k)`. Numeric tasks run as in `multi_iw`: novelty
counts the atoms only.

A search's novelty table holds, per landmark rank (BOT included), one bit per atom slot and one word for the empty
tuple at width 1, and at width 2 one bit per pair of atom slots, laid out as `multi_iw`'s IW(2) table: about
`ranks * slots * slots / 8` bytes for tasks of up to 4096 atom slots and half of that for wider ones. Groups shrink to
`table_bytes` as for IW; a search whose table cannot fit ends with status `FAILED` at that pass, and the batch's
`message` names the option to raise. When no search's width-1 table fits `table_bytes`, the call raises `ValueError`
(with `unfit_tables="fail"`, every search fails there).

At width 2 a successor that reaches a landmark new to its path marks every pair of its atoms, on one device
thread. Where states hold thousands of atoms and paths often gain landmarks, the host's `search.liw` is much
faster.

```python skip-if-no-cuda
from pathlib import Path
import mymyr
from mymyr import cuda, search

pddl = Path("tests/data/pddl/blocks")
liw_task = mymyr.Task.from_pddl(pddl / "domain.pddl", pddl / "probBLOCKS-8-0.pddl")
graph = search.approximate_fact_landmarks(liw_task)
starts = [liw_task.initial_state] * 2
batch = cuda.liw(liw_task, starts, landmarks=graph, max_states=100)
reference = search.liw(liw_task, landmarks=graph, max_width=1, max_states=100)
assert batch.status[0] == reference.status
assert batch.plan(0) == reference.plan
assert batch.expanded[0] == sum(p.expanded for p in reference.passes)
wider = cuda.liw(liw_task, starts, landmarks=graph, max_width=2, max_states=2000)
assert wider.plan(1) == search.liw(liw_task, landmarks=graph, max_width=2, max_states=2000).plan
```

Environments over numeric tables take the fast path as classical ones do: a step counts the applicable actions,
selects, applies, tests the goals with their numeric conditions and resets without a wait, and it captures into CUDA
graphs. So do expansion with `status=`, the [searches of a batch](search.md#searches-of-a-batch-with-torch) and
[lookaheads](search.md#lookaheads-with-iw1) over them. The general path, which synchronizes, is left for tables with a
schema on the CPU fallback, axioms beyond the device's evaluator (numeric comparisons among them), numeric rows of more
than 64 words, numeric instances of more than 512 objects, an instance without a numeric value beside instances that
have values, canonical-order keys wider than 64 bits, and suites of several domains with a numeric domain;
`fast_unsupported(table)` names the reason. On the fast path a successor value that is not an int32 (i32 storage) is a
sticky error that `check_errors()` raises as `OverflowError`; the CPU environments raise it in the step.
Environments with `costs=True` stay on the path of their tables. Costs that depend on the state come from numeric
fluents and conditional effects: the step over a numeric table computes them on the device, and the general path copies
the rows to the host, which evaluates them.
Expansion and environments run states of any width on the device, and tasks of up to 2048 objects (object bitsets of
up to 32 words), numeric ones of up to 512. Classical BrFS, IW, LIW, rollouts, A*/GBFS and state spaces accept rows
of any width that fits memory. Arenas keep power-of-two widths through 64 words and round wider rows to 64-word chunks;
successors are built one chunk at a time. Numeric kernels hold whole rows and take states of at most 64 words; a numeric
search raises `ValueError` when its states reach more (also when a lazy task's rows grow there during the search).
When a state's successors exceed what the context can still allocate, the device BrFS deduplicates and stores them
a window at a time (the `windows` counter), with the ids, counts and plans of the CPU BrFS; device IW, rollouts and
A*/GBFS expand a state's successors at once and raise `ValueError` naming the successor count, the bytes they need and
what the context has left (raise the Context's `max_bytes`, or use the CPU search). The searches size their buffers by
what the context can still allocate: the BrFS starts its arenas and state table within it, reserves the arenas for a
windowed state's new states once and sizes each window by every buffer it allocates, and a chunk whose buffers do not
fit runs with fewer parents. When the search's own buffers leave too little, or an allocation fails all the same, the
`ValueError` names what holds the context's memory.
IW(1) uses one novelty bit per slot per search. Wide IW(2) tables pack the symmetric slot pairs and diagonal
into roughly `slots * (slots + 1) / 16` bytes per search. Groups shrink to `table_bytes` (an option of `multi_iw`,
`batched_iw1`, `liw` and `rollouts`). When the width-1 table of one search exceeds it, the call raises `ValueError`
before it runs a search (every search that width 0 does not solve reaches width 1), or, with `unfit_tables="fail"`,
ends those searches at width 1 with status `FAILED`. A wider pass whose table cannot fit even one search ends the
searches that reach it with status `FAILED`, and the batch's `message` gives its required byte size and the budget; the
searches solved at a lower width keep their results and an empty `message` in C++ `MultiIwBatch::result`. Over a
`TaskSuite` the table sizes differ by domain: a domain whose width-1 table exceeds `table_bytes` fails its searches
the same way (its part's `message` carries the refusal), and the call raises `ValueError`, before it runs any domain,
only when no domain fits; `SuiteIwBatch.message` joins the domains' messages. Groups also shrink to the memory the
context can still allocate; a single search's table beyond it ends that search the same way, the `message` naming
what holds the context's memory. Wide exact novelty uses full 32-bit atom slots and stable radix sorting, preserving
CPU candidate order. A `DeviceExpander` expands an instance the
kernels cannot run (more than 2048 objects, or 512 with numeric values; numeric rows wider than 64 words) on the host:
its rows are copied to the host, expanded on the host's threads and the successors copied back, which synchronizes. In a
table or suite only those instances take the host and the others stay on the device, so the environments' general path
serves every table and suite; the fast path and CUDA graph capture need every instance on the device. Unsupported
schema/axiom plans use the documented CPU fallback.
Successor hashes, no-op flags and `drop_noops` (see [Successor hashes and no-op
actions](rl.md#successor-hashes-and-no-op-actions)) are computed on the device, bit for bit equal to the host:
`succ_hash` is `State::hash()` of the successor (numeric values in their public I32/F64 encoding), `noop` compares the
atom and numeric bits with the parent, and derived atoms enter neither. Every path that builds a successor digests it
there (device schemas, conditional effects, wide rows, successor windows, numeric tasks, Multi tables and suites); a
CPU-fallback schema or a numeric row beyond the device kernels digests on the host and uploads the result. Digests
need no `succ=` destination: the label-only `rl.expand_into(..., succ_hash=, noop=, index=)` builds each successor,
digests it and stores only the requested arrays. `drop_noops=True` expands into retained scratch of `capacity` rows
and compacts every requested array by a scan and a stable scatter, with `index` the kept row's position in its
parent's full order; the padded view (`DeviceExpansion.pad()`) carries those positions in `canonical` and the flat row
in `index`. Capacity bounds the successors before dropping (status bit 0, `generated > capacity`). On that overflow the
offsets and total are the counts before dropping, as on the host, so `offsets[N]` is the generated count also on the
asynchronous path below, and the rows are unspecified. `mymyr.hash_rows(rows, numeric_words=..., stream=...)` hashes CUDA rows (a thread
per row, a warp per wide row), with int64 bit patterns for torch and uint32 pairs for JAX, and captures in CUDA graphs.

With `status=` and `stream=`, device-complete Single and Multi tables keep counts, digests, compaction and every
requested output on the caller's stream, without a host wait. Warm up the same shapes and options on that stream
before capture; the graph retains its workspace across replays. Numeric tables take the same path: the conversion
between the CPU's row encoding and the device's doubles, the checks of the rows and the goal tests stay on the stream.
A successor value that is not an int32 (i32 storage), which raises `OverflowError` where a call waits, sets status
bits 1 and 2 (value 6) instead, and no successor or label of the batch is written. CPU-fallback schemas, axioms with
numeric comparisons and numeric rows wider than 64 words keep their host synchronization. The
[JAX expansions](rl.md#jax-expansions) with a `capacity` are the same bounded calls inside `jax.jit`, on XLA's stream
and with the same status word; `mymyr.rl.jax.expand_unsupported(table, rows)` names the reason where a table's
expansion reads the number of successors back.

The device's numeric kernels evaluate numeric conditions and effects only alongside numeric state values. An instance
that has such conditions or effects and no value (no ground fluent function has an initial value or an `assign` effect,
as in a problem without an object of the type that carries the function) is run on the host, and with it the whole table
is expanded instance by instance, with a wait, although its other instances have values.

The torch ops `mymyr::expand` and `mymyr::expand_flat` take `derived`, `rows`, `hashes`, `noops` and `drop_noops`
flags and return `(succ, parent, schema, binding, goal, offsets, derived, succ_hash, noop, index, status)`. Absent
outputs are empty tensors. `rows=False` is the label-only form; `capacity=` makes the device form capturable. The
padded op also takes `k`; its tenth result holds the canonical positions (-1 padding), parent -1 marks padding and
`offsets` stay CSR counts. All outputs have fake implementations for `torch.compile(fullgraph=True)`.

The helper predicates `@domain-<k>` and `@problem-<k>` compiled from quantified and disjunctive conditions (see
[Parsing and tasks](parsing-and-tasks.md#helper-predicates)) are axioms like any other: the device evaluates their rules, unless a rule
has a numeric comparison or more parameters than the device kernels take; then the task's axioms run on the CPU
(`counters["device_axioms"] == 0` of a device BrFS result) and the results are the same.
The device evaluates numeric conditions and effects only in tasks with numeric state values: a task whose numeric
conditions or effects read only static functions and functions that never get a value (no initial value, no `assign`
effect) is refused with `ValueError`; run it on the CPU.
An action whose `total-cost` effect has no value is [not applicable](parsing-and-tasks.md#semantics). For effects
over static functions this is part of the compiled preconditions, which every device kernel tests; an action whose
conditional `total-cost` effects may lack a value in some state takes the CPU fallback.

This BrFS example runs the repository's classical blocks fixture on device 0:

```python skip-if-no-cuda
from pathlib import Path

import mymyr
from mymyr import cuda

data = Path("tests/data/pddl/blocks")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "probBLOCKS-8-0.pddl")
result = cuda.brfs(task)
print(result.status, result.solved, len(result.plan), result.cost, result.stats)
print(result.counters)  # per-phase device times and counters
```

Set `CUDA_VISIBLE_DEVICES=0` to select the device exposed to the process. `cuda.available()` reports whether the build
can see a CUDA device. `mymyr.cuda` cannot be imported from a CPU-only build.

The searches' heuristics `"max"`, `"add"`, `"h2"`, `"ff"`, `"set_additive"` and `"lmcut"` equal the CPU heuristics
(`mymyr.search.Heuristic`), including dead ends. Heuristic values of state rows on the device are those of
`rl.RowHeuristic` on CUDA arrays, for one task or many at once; its [documentation](heuristics.md) says what the
heuristics compute and what scratch memory they take, `h2` in particular. The searches' `h2` uses at most 512 MiB of
global scratch (`DeviceBestFirstOptions::heuristic.max_scratch_bytes` in C++).

```python skip-if-no-cuda
from pathlib import Path

import torch

import mymyr
from mymyr import cuda, rl

data = Path("tests/data/pddl/blocks")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "probBLOCKS-8-0.pddl")
ctx = cuda.Context(0, max_bytes=1 << 30)
rows = torch.from_numpy(task.encode([task.initial_state]).view("int64")).cuda()
for kind in ("h2", "set_additive"):
    heuristic = rl.RowHeuristic(task, kind, max_scratch_bytes=64 << 20)
    value, status = heuristic(rows)
    assert value.item() == mymyr.search.Heuristic(task, kind)(task.initial_state) and status.item() == 0
result = cuda.astar(task, heuristic="h2", ctx=ctx, batch=64)
assert result.solved
state = task.initial_state
for action in result.plan:
    state = task.apply(state, action)
assert task.is_goal(state)
ctx.synchronize()
```

## Device searches

`cuda.astar`, `cuda.gbfs`, `cuda.anytime_astar` and `cuda.ehc` take the task's goal, a start state, budgets
(`max_states`, `max_expanded`, `max_depth`, `max_seconds`), a `cancel=` token, unit and integral state-independent
action costs, numeric tasks, conditional effects and axioms. Other goals, blocked states, observers,
a heuristic written by the caller and a memory budget (`max_bytes`) are searches of `mymyr.search`; the device searches
refuse them with a `ValueError` that names what they do not support.

**Weighted A* and cost bounds.** `cuda.astar(task, weight=w)` orders the open nodes as `mymyr.search.astar` does: by
f = g + w·h, then lower h, goal states first, then first in, first out. With `reopen=True` (the default) and an
admissible heuristic the plan costs at most w times the optimum with every batch, and at `batch=1` the search is the
CPU's, node for node. Integer weights up to 65536 keep the integer buckets of A*; other weights sort by the double
value of f, which costs a little more per step. `cost_bound=c` has the CPU's meaning: plans cost less than `c`, and
`EXHAUSTED` means that the search space holds none. One statistic can be lower than the CPU's: when one expansion
reaches a state several times, each time more cheaply and still beyond the bound, `stats.pruned` of the CPU counts
each time and the device counts the state once (numeric tasks count as the CPU).

**Anytime search.** `cuda.anytime_astar` runs the schedule of
[`search.anytime_astar`](search.md#anytime-search): weighted A* from the start state with the weights of `weights`,
each iteration bounded by the best plan so far. The budgets cover the whole search, `solutions`, `iterations` and
`optimal` are reported as on the CPU, and `counters` sums the iterations' device counters. The heuristic is grounded
once, and the iterations reuse the device memory of the ones before. `lazy=True` is refused: the device evaluates the
new states of a batch at once.

A state metric that is undefined in a reached state ends `cuda.anytime_astar` and `cuda.ehc` with status `FAILED` and a
`message`, as on the CPU; `cuda.astar` and `cuda.gbfs` raise a `ValueError`.

**Enforced hill-climbing.** `cuda.ehc` is [`search.ehc`](search.md#enforced-hill-climbing) with its lookaheads expanded
and evaluated in batches of up to `batch` states (fewer at the start of a lookahead, doubling). It takes the states of
the lookahead in the CPU's order, commits to the first better one and expands only those before it, so the committed
states, the plan, `ehc`, `stats`, `evaluations` and `dead_ends` of hill-climbing are the CPU search's whatever the
batch: they count what the search did, while `counters` says what the device evaluated and expanded ahead.
`helpful_actions` and `fallback` are the CPU's. With `"ff"` and `"set_additive"` the preferred operators are the actions
of the device heuristic's relaxed plan, with the CPU's tie-breaking, so they are the CPU heuristic's; a state outside
the grounding (possible only for a `start` that the initial state does not reach) is evaluated on the CPU and has none.
The fallback is `cuda.gbfs` with the same batch and what is left of the budgets; it needs non-negative action costs, and
its counts are those of the device search.

```python skip-if-no-cuda
from pathlib import Path

import mymyr
from mymyr import cuda, search

data = Path("tests/data/pddl/gripper")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p01.pddl")
weighted = cuda.astar(task, heuristic="ff", weight=2.5, batch=64)
anytime = cuda.anytime_astar(task, heuristic="ff", max_seconds=10, batch=64)
climbed = cuda.ehc(task, batch=64)
assert weighted.solved and anytime.solved and anytime.cost <= weighted.cost
reference = search.ehc(task)
assert [str(a) for a in climbed.plan] == [str(a) for a in reference.plan]
assert climbed.ehc.lookaheads == reference.ehc.lookaheads and climbed.evaluations == reference.evaluations
```

## Host waits

Every place where mymyr blocks the calling thread until a device gets somewhere goes through one guard. It counts the
wait and, before the wait begins, warns of it or refuses it in the calling thread's mode. `cuda.sync_debug_mode(mode)`
sets the mode for a `with` block, so a training loop can prove that its steps do not wait:

```python skip-if-no-cuda
from pathlib import Path

import mymyr
from mymyr import cuda, rl
from mymyr.rl.torch import BatchedEnv

data = Path("tests/data/pddl/gripper")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p01.pddl")
env = BatchedEnv(task, 64, device="cuda", max_steps=20)
before = cuda.sync_count()
with cuda.sync_debug_mode("error"):
    for _ in range(4):
        env.step()  # the fast path: enqueued, no wait
    try:
        env.check_errors()
    except RuntimeError as error:
        assert str(error) == "mymyr: Env.check_errors waits for the device (the errors of its calls)"
assert cuda.sync_count() == before
env.check_errors()  # the refused call can be repeated
assert cuda.sync_count() > before
```

| Mode | A wait |
|---|---|
| `"default"` | happens |
| `"warn"` | is reported first, by a `RuntimeWarning` at the line that called mymyr (Python shows it once per line) |
| `"error"` | raises `RuntimeError("mymyr: <call> waits for the device (<reason>)")` instead |

A warning is shown while the call runs: a `warnings.showwarning` of the program must not use the object that waits.

`cuda.sync_count()` is the number of waits that mymyr has made for the calling thread since its start, in every mode.
A call that leaves it unchanged has not waited, apart from the waits listed under "What is not seen" below. The numbers
of a waiting call are not part of its interface: a call may need more or fewer waits for another input or in another
version.

**Refused calls.** A refusal comes before the wait and leaves every object usable; the call can be repeated. Calls that
always wait are refused at their start and have done nothing. A call that finds out on the way whether it waits (an
expansion with `status=` over a table that needs the host, an allocation that fits only after finished calls gave their
memory back) is refused before it changes an object; device arrays that it was to write may hold a part of its output.
Work it had already launched completes in stream order, and its scratch and its imported arrays are released after that
work.

**Threads.** The mode and the count belong to the calling thread. The worker threads that a call starts take over its
mode, and their waits count for it. Other threads start in `"default"`; blocks nest and restore the mode before them.
mymyr's worker that frees the memory of captured graphs waits on its own thread, which no mode covers.

**What is seen.** Every wait of the CUDA backend, its bindings and mymyr's Python code:

- synchronizations of streams, events and contexts, and copies between device and pageable host memory;
- reads of pinned or managed arrays by host functions, which wait for their producer;
- the reads of torch and JAX arrays that mymyr makes for a call: `batch.sizes`, `batch.num_graphs` of a live batch,
  `as_dict("numpy")`, exact encodings and the exact expansions of their actions, `encoding.object_entities` and
  `encoding.action_entities`, `rl.decode` of device rows, `rl.jax.as_words`, a JAX array on a GPU given to a host
  operation or to a JAX call that runs in host memory (another of its arrays is committed there, or no array is
  committed and JAX's default device is the CPU), arrays on a GPU given to an environment on the CPU;
- `rl.is_goal` and `rl.num_unsatisfied_goals` of rows on a device under the goals of a table with a goal over axioms
  that the device cannot evaluate (the [RL guide](rl.md) says which);
- `rl.action_costs` of rows on a device over a table with costs that depend on the state, which the host evaluates
  (`rl.expand(..., costs=True)` of device rows waits for its counts in any case);
- `encoding.wl.hierarchy` and `encoding.wl.conflicts` of what is on a device, and `encoding.wl.refine` and
  `encoding.wl.stable` at the levels 2 and 3 of an exact batch that may have a graph above `max_entities`;
- host values given to a call on a torch device: `task_ids`, masks, actions, goals, instance weights and the `index` of
  a `restore` of a `BatchedEnv` or a `PlanningEnv` as lists, NumPy arrays or CPU tensors, the CPU tensors of a state
  that `load_state_dict` loads (which waits on the general path in any case), `Rollout.observed(rows)` and
  `StateRows.take(indices)` of a list, a seed array for `InstanceSampler.sample`. torch waits for the device when it
  copies them; give device tensors to a call that must not wait. A Python integer (a seed, a count) is no copy;
- `mymyr.rl.torch.BatchSearch`: `reset`, `running` (and so `run`), `result().plans()` and `result().check()`, and every
  step over a table whose expansion needs the host ([searches in a batch](search.md#searches-of-a-batch-with-torch));
- `mymyr.rl.jax.BatchSearch`: `init`, eager `running` and, with an observation encoder, eager `run`, `result().plans()`
  and `result().check()`, and every step over a table whose expansion needs the host
  ([searches in a batch](search.md#searches-of-a-batch-with-jax)). The first runs of a compiled function with a search
  step, as of an encoder, size a device engine for its command buffers and wait;
- `mymyr.rl.torch.TreeSearch`: `reset`, `running` (and so `run`), `result().check()`, and every step over a table whose
  expansion needs the host ([tree searches](search.md#tree-searches-with-torch));
- `mymyr.rl.jax.TreeSearch`: `init`, eager `running` and, with an observation encoder, eager `run`, `result().check()`,
  and every step over a table whose expansion needs the host ([tree searches](search.md#tree-searches-with-jax)). The
  first runs of a compiled function with a search step wait, as those of a `BatchSearch`;
- `mymyr.rl.torch.IwLookahead` and `mymyr.rl.jax.IwLookahead`: a call without `steps`, which reads whether trees still
  run, a call with host inputs or over a suite of several domains (torch), `IwTrees.check()`, and every step over a table
  whose expansion needs the host ([lookaheads](search.md#lookaheads-with-iw1));
- `BatchedEnv.capture`, `BatchSearch.capture`, `TreeSearch.capture`, `IwLookahead.capture` and the first step of a
  `PlanningEnv`: a CUDA graph capture of torch begins with an idle device.

A few cases are counted without being warned of or refused:

- the construction of a `Context`, a table, an encoder, device goal templates, a `BatchedEnv`, a `BatchSearch` or a
  `TreeSearch`, and the first use of a table, an encoder or a `rl.RowHeuristic` on a device or a stream, which uploads
  what it needs: the first `encode` of an encoder, the first runs of a jitted function that uses it (the first, and
  the one in which XLA records its command buffers, usually the second or the third; an eager JAX call is such a
  function for its shapes and options), the first `rl.initial_states`, `rl.goal_masks(table, task_ids)`,
  `rl.object_offsets`, `rl.task_domains`, `encoding.goal_masks_of(source, keys, task_ids)` or weighted
  `InstanceSampler.sample` with CUDA ids, the first `rl.numeric_values`, `rl.is_goal`, `rl.num_unsatisfied_goals` or
  `rl.row_status` of CUDA rows (one upload for the last three), the first `rl.action_costs` or `rl.expand(...,
  costs=True)` of CUDA rows, which uploads the table's costs, and the first `encoding.wl.refine` or
  `encoding.wl.stable` of a schema with an `ignore` and a `neighbors`. The later ones do not wait. Make the first one
  before a CUDA graph capture, which it cannot be part of;
- destruction, and the release of page-locked and managed host memory, which CUDA does not free while the device works;
- the cleanup of a call that failed.

What is built from arrays that are already on a device reads them, and is reported and refused like any other call:
`encoding.hgraph(batch)`, `datasets.StateSpaceSampler(space)`, `datasets.StateRows` with host labels for device rows, a
`DeviceCollator` over capacity batches with `device_graphs`.

**What is not seen.**

- The waits of your own torch calls: `tensor.item()`, `tensor.cpu()`, a copy from pageable host memory, boolean
  indexing. torch has its own mode for them, `torch.cuda.set_sync_debug_mode`, which is one mode for the whole process.
  `cuda.sync_debug_mode(mode, torch=True)` sets both for the block and restores both (without a visible device it sets
  mymyr's alone). torch's mode refuses the uploads of a first use, too: make the first calls before such a block. It
  does not see `torch.cuda.synchronize()`, nor the one with which `with torch.cuda.graph(...)` begins.
- The constants of a function compiled with `torch.compile`: host arrays that become part of the trace (host `task_ids`,
  the table of a weighted `InstanceSampler`) are copied to the device by the compiled code. Pass device tensors.
- JAX's own waits, such as `block_until_ready` and `np.asarray(array)`. JAX refuses the reads of its device arrays in a
  block `with jax.transfer_guard_device_to_host("disallow"):`. In a jitted call mymyr's handlers run with the
  mode of the thread that XLA runs them on. With one GPU that is the thread that makes the call; in other setups XLA may
  use threads of its own, whose mode is `"default"`. A wait refused inside a jitted call fails that call with XLA's
  error type and mymyr's message.
- Waits inside the CUDA driver that no call asks for. A launch blocks while the queue of its stream is full (about a
  thousand launches ahead of the device), and creating or growing a memory pool may take the driver's locks.
- Waits of the program's own CUDA calls and of other libraries.

C++ programs use the guard directly: `mymyr/cuda/waits.hpp` has the modes (`SyncModeScope`), `sync_count()`, the hook
for warnings (`set_sync_warning`) and the exception (`HostWaitError`). Code that calls the backend names its calls with
`CallScope`, announces a call that always waits with `WaitScope`, and waits through `HostWait`, `wait` and
`copy_to_host`. The blocking functions of the CUDA runtime are called in `cuda/src/waits.cpp` only, which a test checks.

## Action masks and label steps

The action masks `rl.applicable_schemas`, `rl.applicable_objects` and `rl.is_applicable` run on CUDA state arrays.
Each row of the batch runs the schema's mask matchers on its matcher view. The matchers are the existence matcher and
one matcher per parameter, with the parameters before it bound from the prefix. They search one witness for the
parameters after it. Schema masks take a thread per (row, schema) and stop at the first binding. Object masks take a
warp per row whose lanes split the candidates of the asked parameter. Label checks take a thread per row. The results
equal the host's bit for bit. The mask matchers are part of the device task layout, so the first call per table and
context uploads the table and later calls allocate nothing beyond their outputs and scratch.

Rows with numeric values have kernels of their own, one thread per row (schema masks: per (row, schema)), that convert
the row to one double per numeric slot and count a binding where its action applies: the numeric preconditions and the
rules of the numeric effects, run by the writer of the numeric expansion. They search the bindings in the host's
order, so they meet a successor value that is not an int32 (i32 storage) where the host functions raise, and report it
in the status (`OverflowError` from the calls that raise).

Tasks with axioms, schemas of more than 16 parameters, classical tasks with conditional `total-cost` effects that may
lack a value, and numeric tasks with states above 64 words, numeric instances of more than 512 objects or a schema on
the CPU fallback are computed on the host from copies of the rows.

`BatchedEnv(..., actions="label", device="cuda")` and the JAX `Env(..., actions="label", device="cuda")` (C++:
`DeviceEnv` with `rl::EnvConfig::actions = rl::ActionSpace::Label` and
`DeviceEnv::step(batch, outputs, rl::Labels{schema, binding, stride})`) apply each row's label where it is applicable.
They then test the moved rows for an applicable action with the existence matchers and finish like the fast path: goal
tests, rewards, truncation and same-step autoresets. A step does not synchronize and can be captured into a CUDA graph.
Label mode needs tasks the masks run: classical ones whose schemas have no conditional effects, or a numeric table with
a numeric value in every instance, whose moves apply the label with the writer of the numeric expansion (conditional
effects included) and compute the costs that depend on the state. A successor value that is not an int32 (i32 storage)
is a sticky error that `check_errors()` raises as `OverflowError`.

```python skip-if-no-cuda
from pathlib import Path

import mymyr
import torch
from mymyr import rl
from mymyr.rl.torch import is_applicable, register

data = Path("tests/data/pddl/gripper")
task = mymyr.Task.from_pddl(data / "domain.pddl", data / "p01.pddl")
states = torch.as_tensor(task.encode([task.initial_state]).view("int64")).cuda()
expansion = rl.expand(task, states.cpu())
schema = torch.as_tensor(expansion.schema[:1]).cuda()
binding = torch.as_tensor(expansion.binding[:1]).cuda()
mask, status = is_applicable(register(task), states, schema, binding)
assert bool(mask[0]) and int(status) == 0
binding[0, 0] = task.num_objects  # an object outside the instance: not applicable
assert not rl.is_applicable(task, states, schema, binding).any()
```

## Encoded observations and resident rows

[Device encoding](encoding.md#encoding-on-the-device) reads CUDA state rows directly and returns torch arrays:
relations, Simple graphs, numeric values, actions, horizons and shared static blocks, subject to the
[support table](encoding.md#what-the-device-encodes). Exact calls download output counts. Capacity calls retain
counts and status on the device and support CUDA graph capture after warm-up. `batch.nbytes` and
`batch.nbytes_by_array` report capacity payload bytes from host metadata without synchronizing. Whether a call waits can
be checked: see [Host waits](#host-waits).

Choose the path by where rows arrive:

- Already batched CUDA rows: `encoder.encode(rows, task_ids, capacities=...)` or the
  [torch custom op](encoding.md#the-torch-op) inside `torch.compile`.
- Rows accumulated over time: a [device row ring](encoding.md#device-row-streams-and-collation); prepare a
  `DeviceCollator` for repeated or captured collation.
- Several domains or resident training data: [`SuiteEncoder` and `EncodingCollate`](datasets.md#training-data-encoded-on-load)
  group global task ids on the device, returning a batch and local ids per domain. Capacity calls keep the grouping
  resident, including empty domains.
- Policy observations: [`BatchedEnv`](rl.md#encoded-observations) encodes states after autoreset and, on request,
  final states before reset. Capacity action observations can be captured with the step when expansion is asynchronous.
- A policy network in the loop: [`BatchedEnv.capture(steps, policy)`](rl.md#rollouts-with-a-policy) records the steps,
  the encodings and the network's forward passes into one CUDA graph; `BatchedEnv.rollout` runs the same eagerly.
- Scores of a policy network: the [policy helpers](rl.md#policy-helpers-over-action-sets) normalize, sample and pad the
  ragged action sets of a batch, and compute advantages, on the current stream without waiting.
- Jitted JAX code: the [XLA FFI encoder](encoding.md#encoding-inside-jax) uses XLA's stream and fixed capacity shapes,
  with the [actions](rl.md#jax-expansions) of the rows too and [horizons and
  transitions](encoding.md#horizons-and-transitions-inside-jax), tables with numeric functions, the Simple graph and
  shared statics.

Torch operations use the current stream. Order cross-stream producers and consumers with events or `wait_stream`.
Create rings, collators and encoder contexts before capture; keep the required owners through completion of the last
replay. See the [capture contract](encoding.md#streams-and-cuda-graphs) for lifetimes and operations allowed during
capture, and [encoded observations](rl.md#encoded-observations) for action expansion requirements.
