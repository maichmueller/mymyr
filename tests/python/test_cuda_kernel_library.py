"""The device code of a CUDA build is one shared library next to the extension, libmymyr_cuda_kernels.so: what it
exports, what happens when it does not belong to the extension, and that mymyr and torch work in one process whichever
is imported first (each with its own instance of the CUDA runtime).
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy
import pytest

import mymyr
from mymyr import _core

mc = pytest.importorskip("mymyr.cuda", reason="mymyr was built without the CUDA backend", exc_type=ImportError)

EXTENSION = Path(_core.__file__)
LIBRARY = EXTENSION.parent / "lib" / "libmymyr_cuda_kernels.so"
VERSION_NODE = re.compile(rb"MYMYR_CUDA_KERNELS_[0-9a-f]{16}")


def run(code, **environment):
    return subprocess.run(
        [sys.executable, *code], env=dict(os.environ, **environment), capture_output=True, text=True, timeout=600
    )


def test_the_device_code_is_in_the_library_next_to_the_extension():
    assert LIBRARY.is_file()
    # the fat binary section of the kernels' SASS
    assert b".nv_fatbin" in LIBRARY.read_bytes()
    assert b".nv_fatbin" not in EXTENSION.read_bytes()


def test_the_library_exports_its_versioned_interface_and_nothing_else():
    nm = shutil.which("nm")
    if nm is None:
        pytest.skip("no nm")
    listed = subprocess.run([nm, "-D", "--defined-only", str(LIBRARY)], capture_output=True, text=True, check=True)
    symbols = [line.split()[-1] for line in listed.stdout.splitlines()]
    nodes = [s for s in symbols if VERSION_NODE.fullmatch(s.encode())]
    assert len(nodes) == 1
    functions = [s for s in symbols if s not in nodes]
    assert len(functions) > 100
    # functions of mymyr::cuda, of this build's version: nothing of the CUDA runtime or the C++ library, which would
    # interpose with torch's or another copy's
    other = [s for s in functions if not (s.startswith("_ZN5mymyr4cuda") and s.endswith(f"@@{nodes[0]}"))]
    assert other == []


@pytest.fixture
def package(tmp_path):
    """A copy of the imported mymyr (its Python modules, extension and device code) as the package tmp_path / "mymyr",
    removed after the test: the device code takes hundreds of MB, and pytest keeps the directories of its last runs."""
    package = tmp_path / "mymyr"
    shutil.copytree(Path(mymyr.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__", "lib*", "*.so"))
    shutil.copy2(EXTENSION, package / EXTENSION.name)
    (package / "lib").mkdir(exist_ok=True)
    shutil.copy2(LIBRARY, package / "lib" / LIBRARY.name)
    yield package
    shutil.rmtree(package)


def with_copy(directory, code):
    """Runs `code` in an interpreter that imports the mymyr below `directory`."""
    # -S: without site packages, whose editable installs would take the import; NumPy's directory comes after the copy
    paths = [str(directory), str(Path(numpy.__file__).parent.parent)]
    return run(["-S", "-I", "-c", f"import sys; sys.path[:0] = {paths!r}\n{code}"])


def import_from(directory):
    return with_copy(directory, "import mymyr; print(mymyr.__file__)")


def test_a_missing_or_foreign_library_is_refused_on_import(tmp_path, package):
    library = package / "lib" / LIBRARY.name
    intact = import_from(tmp_path)
    assert intact.returncode == 0, intact.stderr
    assert intact.stdout.strip() == str(package / "__init__.py")

    # as a library of other sources: the version that the extension asks for is not there
    data = library.read_bytes()
    node = VERSION_NODE.search(data).group()
    other = node[:-16] + bytes(reversed(node[-16:]))
    if other == node:
        other = node[:-16] + b"0" * 16
    library.write_bytes(data.replace(node, other))
    foreign = import_from(tmp_path)
    library.unlink()
    missing = import_from(tmp_path)
    for refused in (foreign, missing):
        assert refused.returncode == 1, refused.stderr
        assert "ImportError: mymyr: the CUDA kernel library libmymyr_cuda_kernels.so is missing or belongs to "\
               "another build" in refused.stderr
        assert "reinstall mymyr" in refused.stderr
    assert node.decode() in foreign.stderr


def test_a_gpu_without_matching_code_is_refused(tmp_path, request):
    if not mc.available():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    package = request.getfixturevalue("package")
    make = "import mymyr.cuda; mymyr.cuda.Context(0, max_bytes=1 << 20); print(mymyr.__file__)"
    intact = with_copy(tmp_path, make)
    assert intact.returncode == 0 and intact.stdout.strip() == str(package / "__init__.py"), intact.stderr

    # the same library as if it had been built for no GPU there is: every architecture of its build info becomes 9s
    info = mymyr.build_info()
    built = info[info.index(", CUDA ") + 2 : -1]
    toolkit, code = built.split(", ")
    other = f"{toolkit}, " + re.sub(r"[0-9]+", lambda digits: "9" * len(digits[0]), code)
    library = package / "lib" / LIBRARY.name
    data = library.read_bytes()
    assert built.encode() in data
    library.write_bytes(data.replace(built.encode() + b"\0", other.encode() + b"\0"))
    refused = with_copy(tmp_path, make)
    assert refused.returncode == 1, refused.stderr
    for part in ("RuntimeError: mymyr: CUDA: device 0 (", "has no matching GPU code in this build of mymyr",
                 "build mymyr for it (CMAKE_CUDA_ARCHITECTURES)"):
        assert part in refused.stderr


EXCHANGE = """
import sys
{imports}
import numpy as np
import mymyr.cuda
from mymyr import rl
sys.path.insert(0, {tests!r})
from conftest import text_task

task = text_task("gripper__prob05", atoms="dense")
states = [task.initial_state, *task.successor_states(task.initial_state)]
words = np.zeros((len(states), task.words), dtype=np.uint64)
for i, state in enumerate(states):
    words[i, : state.num_words] = state.words
want = rl.expand(task, words)
got = rl.expand(task, torch.from_numpy(words.view(np.int64).copy()).cuda(), ctx=mymyr.cuda.Context(0, max_bytes=1 << 26))
# torch computes on mymyr's array and mymyr on torch's, each through its own CUDA runtime
assert got.succ.is_cuda and got.total == want.total
assert np.array_equal(got.succ.cpu().numpy().view(np.uint64), np.asarray(want.succ).view(np.uint64))
again = rl.expand(task, got.succ[: got.total], ctx=got.context)
assert again.total == rl.expand(task, np.asarray(want.succ)[: want.total]).total
torch.cuda.synchronize()
print("ok")
"""


@pytest.mark.parametrize("imports", ["import torch\nimport mymyr", "import mymyr\nimport torch"],
                         ids=["torch_first", "mymyr_first"])
def test_torch_and_mymyr_in_one_process_whichever_is_imported_first(imports):
    if not mc.available():
        pytest.skip("no visible CUDA device (set CUDA_VISIBLE_DEVICES)")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("torch has no CUDA device")
    done = run(["-c", EXCHANGE.format(imports=imports, tests=str(Path(__file__).parent))])
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr
