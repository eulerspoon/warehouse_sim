"""
Warehouse Map and Grid representation for Lifelong MAPF.
Dimensions: 33 x 36
Obstacles (Shelves): 168 cells (7 rows x 3 blocks x 8 cells)
Endpoints: 336 cells (adjacent to shelves above and below)
Workstations: 22 cells (11 on left border col 0, 11 on right border col 35)
"""
from enum import IntEnum
from typing import List, Tuple, Set, Dict
from collections import deque
import numpy as np


class CellType(IntEnum):
    EMPTY = 0      # Проход / Aisle
    OBSTACLE = 1   # Стеллаж / Shelf (непроходимая клетка)
    ENDPOINT = 2   # Конечная точка стеллажа (где забирают товар)
    WORKSTATION = 3 # Рабочая станция комплектации


class WarehouseGrid:
    def __init__(self, height: int = 33, width: int = 36, precompute_distances: bool = True):
        self.height = height
        self.width = width
        self.grid = np.zeros((height, width), dtype=int)
        
        self.shelf_rows = [3, 7, 11, 15, 19, 23, 27]
        self.shelf_cols = [(3, 11), (14, 22), (25, 33)] # [start, end)
        self.workstation_rows = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31]
        
        self.obstacles: Set[Tuple[int, int]] = set()
        self.endpoints: List[Tuple[int, int]] = []
        self.workstations: List[Tuple[int, int]] = []
        self.traversable: List[Tuple[int, int]] = []
        
        self._build_layout()
        self.distance_maps: Dict[Tuple[int, int], np.ndarray] = {}
        if precompute_distances:
            self._precompute_distances()

    def _build_layout(self):
        # 1. Place shelves (obstacles) and endpoints
        for r in self.shelf_rows:
            for c_start, c_end in self.shelf_cols:
                for c in range(c_start, c_end):
                    self.grid[r, c] = CellType.OBSTACLE
                    self.obstacles.add((r, c))
                    
                    # Endpoints are top and bottom of each shelf
                    if r - 1 >= 0:
                        self.grid[r - 1, c] = CellType.ENDPOINT
                    if r + 1 < self.height:
                        self.grid[r + 1, c] = CellType.ENDPOINT

        # 2. Collect endpoints list
        for r in range(self.height):
            for c in range(self.width):
                if self.grid[r, c] == CellType.ENDPOINT:
                    self.endpoints.append((r, c))

        # 3. Place workstations
        for r in self.workstation_rows:
            # Left edge
            self.grid[r, 0] = CellType.WORKSTATION
            self.workstations.append((r, 0))
            # Right edge
            self.grid[r, self.width - 1] = CellType.WORKSTATION
            self.workstations.append((r, self.width - 1))

        # 4. Traversable cells (everything except OBSTACLE)
        for r in range(self.height):
            for c in range(self.width):
                if self.grid[r, c] != CellType.OBSTACLE:
                    self.traversable.append((r, c))

    def is_valid(self, r: int, c: int) -> bool:
        return 0 <= r < self.height and 0 <= c < self.width and self.grid[r, c] != CellType.OBSTACLE

    def get_neighbors(self, r: int, c: int) -> List[Tuple[int, int]]:
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if self.is_valid(nr, nc):
                neighbors.append((nr, nc))
        return neighbors

    def _precompute_distances(self):
        """Precompute shortest distance maps (all-pairs or BFS from goals)."""
        self.distance_maps: Dict[Tuple[int, int], np.ndarray] = {}
        # Precompute for all endpoints and workstations
        all_goals = self.endpoints + self.workstations
        for goal in all_goals:
            self.distance_maps[goal] = self._compute_bfs_distance(goal)

    def _compute_bfs_distance(self, target: Tuple[int, int]) -> np.ndarray:
        dist = np.full((self.height, self.width), np.inf)
        dist[target[0], target[1]] = 0
        queue = deque([target])
        
        while queue:
            curr = queue.popleft()
            curr_dist = dist[curr[0], curr[1]]
            
            for nxt in self.get_neighbors(curr[0], curr[1]):
                if dist[nxt[0], nxt[1]] == np.inf:
                    dist[nxt[0], nxt[1]] = curr_dist + 1
                    queue.append(nxt)
                    
        return dist

    def get_distance(self, start: Tuple[int, int], goal: Tuple[int, int]) -> float:
        if goal in self.distance_maps:
            return self.distance_maps[goal][start[0], start[1]]
        return abs(start[0] - goal[0]) + abs(start[1] - goal[1])

    def print_summary(self):
        print(f"Grid: {self.height}x{self.width}")
        print(f"Shelves (Obstacles): {len(self.obstacles)} cells")
        print(f"Endpoints: {len(self.endpoints)} cells")
        print(f"Workstations: {len(self.workstations)} cells")
        print(f"Total Traversable cells: {len(self.traversable)} cells")
