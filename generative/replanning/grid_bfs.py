"""Exact step distances between grid cells (Phase 1, T4).

Used offline by the BFS check (T7) to measure whether embedding distance counts steps. Not
used by the monitor at run time.

Movement matches ``SimpleGridEnv``: 4-neighbour moves (UP/DOWN/LEFT/RIGHT), a move is legal
iff the target cell is in bounds and free (``obstacles == 0``). Same rule as
``SimpleGridEnv.find_path``, so distances agree with ``get_path_length``.
"""

from __future__ import annotations

from collections import deque

import numpy as np

Cell = tuple[int, int]

_MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
_FREE = 0

_cache: dict[tuple, dict[tuple[Cell, Cell], int]] = {}


def bfs_from(obstacles: np.ndarray, source: Cell) -> dict[Cell, int]:
    """Steps from ``source`` to every reachable free cell (``source`` itself is 0)."""
    nrow, ncol = obstacles.shape
    dist = {source: 0}
    queue = deque([source])
    while queue:
        r, c = queue.popleft()
        for dr, dc in _MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < nrow and 0 <= nc < ncol and obstacles[nr, nc] == _FREE and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                queue.append((nr, nc))
    return dist


def all_pairs_steps(obstacles: np.ndarray) -> dict[tuple[Cell, Cell], int]:
    """BFS steps between every ordered pair of mutually reachable free cells.

    ``obstacles`` is the env's ``(nrow, ncol)`` 0/1 array (``env.unwrapped.obstacles``).
    Keys are ``((r1, c1), (r2, c2))``; a cell to itself is 0; unreachable pairs are absent.
    Computed once per map and cached (keyed on the array's contents).
    """
    obstacles = np.asarray(obstacles)
    key = (obstacles.shape, obstacles.tobytes())
    if key not in _cache:
        steps: dict[tuple[Cell, Cell], int] = {}
        free = zip(*np.nonzero(obstacles == _FREE))
        for src in ((int(r), int(c)) for r, c in free):
            for dst, d in bfs_from(obstacles, src).items():
                steps[(src, dst)] = d
        _cache[key] = steps
    return _cache[key]
