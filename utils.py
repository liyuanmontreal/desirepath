from __future__ import annotations
import numpy as np
from heapq import heappush, heappop

def in_bounds(grid, r, c):
    h, w = grid.shape
    return 0 <= r < h and 0 <= c < w

MOVES = [(1,0), (-1,0), (0,1), (0,-1)]

def astar(cost_map: np.ndarray, start: tuple[int,int], goal: tuple[int,int]):
    h, w = cost_map.shape
    sr, sc = start
    gr, gc = goal
    if not in_bounds(cost_map, sr, sc) or not in_bounds(cost_map, gr, gc):
        return []
    min_cost = max(1e-6, cost_map.min())
    def hfun(r, c):
        return (abs(r - gr) + abs(c - gc)) * min_cost

    g = np.full((h, w), np.inf, dtype=float)
    g[sr, sc] = 0.0
    parent = {(sr, sc): None}
    openq = []
    heappush(openq, (hfun(sr, sc), 0.0, (sr, sc)))

    while openq:
        f, gcur, (r, c) = heappop(openq)
        if (r, c) == (gr, gc):
            path = []
            cur = (r, c)
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if not in_bounds(cost_map, nr, nc):
                continue
            step_cost = cost_map[nr, nc]
            if step_cost <= 0 or np.isinf(step_cost):
                continue
            ng = gcur + step_cost
            if ng < g[nr, nc]:
                g[nr, nc] = ng
                parent[(nr, nc)] = (r, c)
                heappush(openq, (ng + hfun(nr, nc), ng, (nr, nc)))
    return []

def random_free_cell(mask):
    free = np.argwhere(mask)
    if len(free) == 0:
        return None
    idx = np.random.randint(0, len(free))
    return tuple(free[idx])