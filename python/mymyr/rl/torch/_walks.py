"""Random walks as generated problems (:mod:`mymyr.rl._walks`) on torch tensors, on the CPU and on CUDA."""

import operator
from typing import Any, Optional, Union

import torch
from torch import Tensor

from mymyr._waits import host_wait, passive_waits, to_device
from mymyr.rl._ops import her_relabel
from mymyr.rl._starts import Starts
from mymyr.rl._walks import (
    _instance_ids,
    check_atom_slots,
    part_repr,
    walk_among,
    walk_atoms,
    walk_moves,
    walk_part,
    walk_sizes,
    walker_table,
)

from ._batched import BatchedEnv

__all__ = ["CapturedWalks", "RandomWalks"]


class RandomWalks:
    """:class:`mymyr.rl.RandomWalks` on torch tensors, on ``device``: the same walks, bit for bit, as :class:`Starts`
    that :meth:`BatchedEnv.set_starts` takes::

        env = BatchedEnv(table, 4096, device="cuda", goals=True, starts=8192, max_steps=64)
        walks = mymyr.rl.torch.RandomWalks(table, 8192, max_prefix=32, max_length=16, seed=7, device="cuda")
        length = torch.full((8192,), 2, dtype=torch.int32, device="cuda")
        env.set_starts(walks(prefix=8, length=length, atoms=2))

    ``first_row`` and ``total_rows`` make it the walks of a part of a larger batch, as for
    :class:`mymyr.rl.RandomWalks`.

    A call takes the arguments of :meth:`mymyr.rl.RandomWalks.__call__`. ``prefix``, ``length``, ``among`` and
    ``task_ids`` may be tensors on the walks' device; their values are then not read on the host (a number of moves
    outside its range walks as the nearest number in it; a task id outside the table is reported by
    :meth:`check_errors`), and ``atoms`` and ``new`` are Python values. Host values of these arguments (arrays,
    sequences, CPU tensors) are checked and copied to the device by every call, which waits for it; ints are not. A
    table of one instance reads no task ids: every row walks in instance 0. The results are new tensors on the device:
    ``states`` [rows, row_words] int64, ``task_ids`` and ``length`` int32, ``goal_pos`` and ``goal_neg`` [rows, words]
    int64, ``valid`` bool.

    On a device's fast path (that of the environments' steps) a call waits for nothing and runs in stream order on
    torch's current stream, so it may be part of a graph that ``torch.cuda.graph`` captures, with ``set_starts``;
    :meth:`capture` makes one call into a graph of its own. It does not trace under ``torch.compile``. ``path``,
    ``threads`` and ``ctx`` are those of :class:`BatchedEnv`, which the walks step."""

    @torch.inference_mode(False)  # what is made here is written in place, inside inference mode and outside it
    def __init__(
        self,
        table: Any,
        rows: int,
        max_prefix: int,
        max_length: int,
        seed: int = 7,
        device: Union[str, torch.device, None] = "cuda",
        *,
        path: str = "auto",
        threads: int = 1,
        ctx: Any = None,
        first_row: Optional[int] = None,
        total_rows: Optional[int] = None,
    ) -> None:
        self.table = walker_table(table)
        self.rows, self.max_prefix, self.max_length = walk_sizes(rows, max_prefix, max_length)
        self.first_row, self.total_rows = walk_part(first_row, total_rows, self.rows)
        self.seed = operator.index(seed)
        check_atom_slots(self.table)
        # no episode of the walkers ends: no autoreset, a dead end is only a state without moves, and the goal (the same
        # bit set in both masks) holds nowhere
        self.env = BatchedEnv(self.table, self.rows, device=device, goals=True, seed=self.seed, autoreset=False,
                              dead_end="none", sampler=None, path=path, threads=threads, ctx=ctx,
                              first_env=self.first_row)
        d = self.env.device
        with passive_waits():
            instances = len(self.table)
            rows = torch.arange(self.first_row, self.first_row + self.rows, dtype=torch.int64, device=d)
            self._default_ids = (rows % instances).to(torch.int32)
            self._never = torch.zeros((self.rows, self.env.words), dtype=torch.int64, device=d)
            self._never[:, 0] = 1
        self._stay = torch.full((self.rows,), -1, dtype=torch.int64, device=d)
        self._done = torch.ones((1, self.rows), dtype=torch.bool, device=d)
        # the id of each row's draws of atoms in the next call, total_rows * calls + first_row + r as uint32 bits
        with passive_waits():
            self._row_ids = rows.to(torch.int32)
        self._row_stride = (self.total_rows + 2**31) % 2**32 - 2**31  # total_rows as int32 bits

    @property
    def device(self) -> torch.device:
        """The device of the walks and of their results."""
        return self.env.device

    def __call__(self, prefix: Any, length: Any, atoms: Optional[int] = None, among: Optional[Any] = None,
                 task_ids: Optional[Any] = None, new: bool = True) -> Starts:
        """One walk of every row; see the class."""
        if torch.compiler.is_compiling():
            raise ValueError("mymyr: RandomWalks does not trace under torch.compile; call it outside the compiled "
                             "function, or make it one CUDA graph with RandomWalks.capture()")
        with torch.no_grad():
            return self._walk(*self._arguments("RandomWalks", prefix, length, atoms, among, task_ids), bool(new))

    def capture(self, prefix: Any, length: Any, atoms: Optional[int] = None, among: Optional[Any] = None,
                task_ids: Optional[Any] = None, new: bool = True, *, pool: Any = None) -> "CapturedWalks":
        """The call with these arguments as one CUDA graph (:class:`CapturedWalks`), whose ``replay()`` walks again::

            length = torch.full((8192,), 2, dtype=torch.int32, device="cuda")
            captured = walks.capture(prefix=8, length=length, atoms=2)
            for _ in range(iterations):
                length.fill_(...)                   # the schedule, read by the replay
                env.set_starts(captured.replay())

        Tensors on the device given as ``prefix``, ``length``, ``among`` or ``task_ids`` are read at every replay, other
        values are those of the capture. The graph keeps the arrays it reads alive. ``pool`` shares a memory pool with
        other graphs (``torch.cuda.graph``). Making it waits for all work on the device and walks nothing; it needs a
        device walker whose steps can be captured."""
        env = self.env
        if env.device.type != "cuda":
            raise ValueError("mymyr: capture: CUDA graphs capture device walks and these run on the CPU; call the "
                             "walks instead")
        if not env.capturable:
            raise ValueError(f"mymyr: capture: these walks cannot be captured into a CUDA graph: "
                             f"{env.core.capture_unsupported or 'their steps take the general path'}")
        args = self._arguments("RandomWalks.capture", prefix, length, atoms, among, task_ids)
        return CapturedWalks(self, args, bool(new), pool)

    def check_errors(self) -> None:
        """Waits for the device and raises what the walks' steps on it only marked, a task id outside the table among
        it (:meth:`BatchedEnv.check_errors`)."""
        self.env.check_errors()

    def _arguments(self, call: str, prefix: Any, length: Any, atoms: Any, among: Any, task_ids: Any) -> tuple:
        """The arguments of a call: host values checked and on the device, tensors of the device as they are."""
        rows, words, d = self.rows, self.env.words, self.env.device

        def own(value: Any) -> bool:
            return d.type == "cuda" and isinstance(value, Tensor) and value.device == d

        def moves(name: str, value: Any, most: int) -> Any:
            if own(value):
                if value.dtype not in (torch.int32, torch.int64) or tuple(value.shape) not in ((), (rows,)):
                    raise ValueError(f"mymyr: {call}: {name} must be an int or int32 [{rows}], not {value.dtype} "
                                     f"{list(value.shape)}")
                return value
            checked = walk_moves(name, value, rows, most)
            return checked if isinstance(checked, int) else to_device(call, name, checked, d)

        prefix, length = moves("prefix", prefix, self.max_prefix), moves("length", length, self.max_length)
        atoms = walk_atoms(atoms)
        if own(among):
            if among.dtype != torch.int64 or tuple(among.shape) not in ((words,), (1, words), (rows, words)):
                raise ValueError(f"mymyr: {call}: among must be torch.int64 state words of shape [{words}] or "
                                 f"[{rows}, {words}], not {among.dtype} {list(among.shape)}")
        elif among is not None:
            among = to_device(call, "among", walk_among(among, rows, words).astype("int64"), d)
        ids = self._default_ids
        if own(task_ids):
            if task_ids.dtype != torch.int32 or tuple(task_ids.shape) != (rows,):
                raise ValueError(f"mymyr: {call}: task_ids must be int32 [{rows}], not {task_ids.dtype} "
                                 f"{list(task_ids.shape)}")
            ids = task_ids
        elif task_ids is not None:
            ids = to_device(call, "task_ids", _instance_ids(call, task_ids, len(self.table), rows), d, torch.int32)
        return ids, prefix, length, atoms, among

    def _walk(self, ids: Tensor, prefix: Any, length: Any, atoms: Optional[int], among: Optional[Tensor],
              new: bool) -> Starts:
        """One walk, of the arguments as :meth:`_arguments` gives them; in stream order."""
        env, rows, words = self.env, self.rows, self.env.words
        env.reset(task_ids=ids, goal_pos=self._never, goal_neg=self._never)
        made = torch.zeros(rows, dtype=torch.int32, device=env.device)
        for s in range(self.max_prefix + self.max_length):  # always all of them: every step takes one draw of every row
            if s == self.max_prefix:
                start = env.states.clone()
            walking = s >= self.max_prefix
            moving = (s - self.max_prefix < length) if walking else (s < prefix)
            actions = env.random_actions()
            if isinstance(moving, Tensor):
                actions = torch.where(moving, actions, self._stay)
            elif not moving:
                actions = self._stay
            out = env.step(actions, final=False, copy=False)
            if walking:
                made += (out.schema >= 0).to(torch.int32)
        goal_atoms = None if among is None else among.expand(rows, words)
        if new:
            goal_atoms = ~start[:, :words] if goal_atoms is None else goal_atoms & ~start[:, :words]
        elif goal_atoms is not None:
            goal_atoms = goal_atoms.contiguous()
        her = her_relabel(env.states[None], self._done, prev_states=start[None], strategy="final", k=1, subset=atoms,
                          seed=self.seed, goal_atoms=goal_atoms, env_ids=self._row_ids, words=words)
        self._row_ids += self._row_stride  # after the draws, in stream order
        goal = her.goal[0, :, 0]
        # a table of one reads no task ids, so a tensor of the caller's may hold any: the rows walked in instance 0
        made_in = env.task_ids.clone() if env.multi else torch.zeros_like(env.task_ids)
        return Starts(start, made_in, goal, torch.zeros_like(goal), made, her.valid[0, :, 0])

    def __repr__(self) -> str:
        return (f"RandomWalks(rows={self.rows}, max_prefix={self.max_prefix}, max_length={self.max_length}, "
                f"seed={self.seed}, device='{self.env.device}'"
                f"{part_repr(self.first_row, self.total_rows, self.rows)})")


class CapturedWalks:
    """One call of :class:`RandomWalks` captured into a CUDA graph; made by :meth:`RandomWalks.capture`. A replay walks
    as the next call of the walks would, waits for nothing and writes the tensors of :attr:`result`. Do not replay two
    graphs of one walker at once."""

    def __init__(self, walks: RandomWalks, args: tuple, new: bool, pool: Any) -> None:
        self.walks = walks
        # the graph reads these at every replay, the uploads of host arguments and the caller's tensors alike
        self._args = args
        device = walks.env.device
        host_wait("RandomWalks.capture", "a CUDA graph capture begins with an idle device")
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device)
        # thread_local: CUDA work of the process's other threads cannot invalidate the capture
        with torch.cuda.device(device), torch.no_grad():  # (torch.cuda.graph synchronizes the current device)
            with torch.cuda.graph(self.graph, pool=pool, stream=stream, capture_error_mode="thread_local"):
                self._result = walks._walk(*args, new)

    @property
    def result(self) -> Starts:
        """The outputs of the last replay (the capture itself walked nothing)."""
        return self._result

    def replay(self) -> Starts:
        """Walks once, on torch's current stream of the walks' device; returns :attr:`result` (the same tensors every
        time)."""
        torch.autograd.graph.increment_version(tuple(self._result))
        with torch.cuda.device(self.walks.env.device):
            self.graph.replay()
        return self._result

    def __repr__(self) -> str:
        return f"CapturedWalks({self.walks!r})"
