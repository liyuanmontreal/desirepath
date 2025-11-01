from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
from utils import astar, random_free_cell

@dataclass
class EnvConfig:
    grid_size: int = 60
    pavement_cost: float = 1.0
    grass_cost_init: float = 3.0
    grass_cost_min: float = 1.2
    wear_rate: float = 0.03
    epsilon: float = 0.05
    agents_per_round: int = 300
    n_rounds: int = 40
    seed: int = 42
    add_diagonal_pavement: bool = True

class DesirePathEnv:
    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.size = cfg.grid_size
        self.terrain = np.ones((self.size, self.size), dtype=np.int8)  # 0 pavement, 1 grass
        self.cost_map = np.zeros((self.size, self.size), dtype=float)
        self.traffic = np.zeros((self.size, self.size), dtype=float)
        self.reset_map()

    def reset_map(self):
        self.terrain.fill(1)  # all grass
        self.terrain[0, :] = 0
        self.terrain[-1, :] = 0
        self.terrain[:, 0] = 0
        self.terrain[:, -1] = 0
        if self.cfg.add_diagonal_pavement:
            for i in range(self.size):
                self.terrain[i, i] = 0
        self.cost_map = np.where(self.terrain == 0, self.cfg.pavement_cost, self.cfg.grass_cost_init)
        self.traffic.fill(0.0)

    def free_mask(self):
        return self.cost_map > 0

    def sample_start_goal(self) -> Optional[Tuple[Tuple[int,int], Tuple[int,int]]]:
        mask = self.free_mask()
        start = random_free_cell(mask)
        goal = random_free_cell(mask)
        if start is None or goal is None or start == goal:
            return None
        return start, goal

    def wear_path(self, path: List[Tuple[int,int]]):
        for (r, c) in path:
            self.traffic[r, c] += 1.0
            if self.terrain[r, c] == 1:
                new_cost = self.cost_map[r, c] * (1.0 - self.cfg.wear_rate)
                self.cost_map[r, c] = max(self.cfg.grass_cost_min, new_cost)

    def step_round(self, record_paths: bool = False):
        round_paths = [] if record_paths else None
        for _ in range(self.cfg.agents_per_round):
            sg = self.sample_start_goal()
            if sg is None: 
                continue
            start, goal = sg

            if self.rng.random() < self.cfg.epsilon:
                w = random_free_cell(self.free_mask())
                if w is not None and w != start and w != goal:
                    p1 = astar(self.cost_map, start, w)
                    p2 = astar(self.cost_map, w, goal)
                    path = (p1[:-1] + p2) if p1 and p2 else astar(self.cost_map, start, goal)
                else:
                    path = astar(self.cost_map, start, goal)
            else:
                path = astar(self.cost_map, start, goal)

            if path:
                if record_paths:
                    round_paths.append(path)
                self.wear_path(path)
        return round_paths if record_paths else None

    def run(self, n_rounds: Optional[int] = None):
        n = n_rounds if n_rounds is not None else self.cfg.n_rounds
        for _ in range(n):
            self.step_round()

    def run_recorded(self, n_rounds: int):
        frames = []
        for _ in range(n_rounds):
            paths = self.step_round(record_paths=True)
            frames.append({
                "paths": paths,
                "cost_map": self.cost_map.copy(),
                "traffic": self.traffic.copy(),
            })
        return frames

if __name__ == "__main__":
    cfg = EnvConfig()
    env = DesirePathEnv(cfg)
    env.run()
    print("Done. Traffic sum:", env.traffic.sum())
    print("Min/mean/max cost:", env.cost_map.min(), env.cost_map.mean(), env.cost_map.max())