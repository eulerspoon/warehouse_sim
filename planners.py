"""
Path Planning Strategies for Lifelong MAPF in Warehouse Environments.
Strategies implemented:
- BasePlanner: Abstract planner interface
- GreedyPriorityPlanner (S1): Shortest path with priority-based conflict resolution and detour re-planning
- RollingHorizonPlanner (S2): Rolling-Horizon Collision Resolution (RHCR / Space-Time A*)
- DummyPathPlanner (S3): Dummy Path Planning with time-extended reservation
"""
from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Set, Optional
import heapq
import random
import numpy as np

from .grid import WarehouseGrid
from .robot import Robot, RobotState


class BasePlanner(ABC):
    def __init__(self, grid: WarehouseGrid):
        self.grid = grid

    @abstractmethod
    def plan_step(self, robots: List[Robot], current_time: int, rng: random.Random) -> Dict[int, Tuple[int, int]]:
        """
        Plans next target cell (q_i(t+1)) for each robot.
        Returns a mapping: robot_id -> proposed_next_position.
        """
        pass


class GreedyPriorityPlanner(BasePlanner):
    """
    S1 Strategy:
    - Priorities based on waiting time (robots waiting longer get higher priority)
    - Greedy move towards target using BFS distance map
    - If stuck for >= wait_threshold (k), tries detours / re-routing
    """
    def __init__(self, grid: WarehouseGrid, wait_threshold: int = 3, use_flow_guidance: bool = True):
        super().__init__(grid)
        self.wait_threshold = wait_threshold
        self.use_flow_guidance = use_flow_guidance

    def _flow_penalty(self, curr: Tuple[int, int], nxt: Tuple[int, int], wait_cnt: int) -> float:
        if not self.use_flow_guidance or wait_cnt >= self.wait_threshold:
            return 0.0
        r, c = curr
        nr, nc = nxt
        dr = nr - r
        dc = nc - c
        # Vertical cross-aisles
        if c in [0, 1, 2, 22, 23, 24] and dr > 0: # Northbound lane
            return 1.5
        if c in [11, 12, 13, 33, 34, 35] and dr < 0: # Southbound lane
            return 1.5
        # Horizontal cross-aisles
        if r % 4 == 0 and dc < 0: # Eastbound
            return 1.5
        if r % 4 == 2 and dc > 0: # Westbound
            return 1.5
        return 0.0

    def plan_step(self, robots: List[Robot], current_time: int, rng: random.Random) -> Dict[int, Tuple[int, int]]:
        curr_pos = {r.id: r.position for r in robots}
        pos_to_id = {r.position: r.id for r in robots}
        next_pos = {}
        occupied_next = set()

        # Failed robots must stay in place and reserve their cell
        for r in robots:
            if r.is_failed():
                next_pos[r.id] = r.position
                occupied_next.add(r.position)

        # Active robots sorted by priority (longest wait first)
        active_robots = [r for r in robots if not r.is_failed()]
        active_robots.sort(key=lambda r: (r.wait_counter + rng.random() * 0.5), reverse=True)

        for r in active_robots:
            c_pos = r.position
            target = r.target
            if target is None or c_pos == target:
                next_pos[r.id] = c_pos
                occupied_next.add(c_pos)
                continue

            dist_map = self.grid.distance_maps.get(target)
            curr_dist = dist_map[c_pos[0], c_pos[1]]
            neighbors = self.grid.get_neighbors(c_pos[0], c_pos[1])

            # Filter valid cells (no vertex conflict, no swap conflict)
            valid_cands = []
            for nxt in neighbors:
                if nxt in occupied_next:
                    continue
                # Swap check in O(1)
                occupant_id = pos_to_id.get(nxt)
                if occupant_id is not None and next_pos.get(occupant_id) == c_pos:
                    continue
                valid_cands.append(nxt)

            def score(p: Tuple[int, int]) -> float:
                d = dist_map[p[0], p[1]]
                pen = self._flow_penalty(c_pos, p, r.wait_counter)
                return d + pen

            valid_cands.sort(key=score)

            chosen = c_pos # Default is stay
            for cand in valid_cands:
                cand_d = dist_map[cand[0], cand[1]]
                if cand_d < curr_dist:
                    chosen = cand
                    break
                elif r.wait_counter >= self.wait_threshold and cand_d <= curr_dist + 1:
                    chosen = cand
                    r.total_replan_count += 1
                    r.state = RobotState.REPLANNING
                    break
                elif r.wait_counter >= self.wait_threshold * 2 and cand_d <= curr_dist + 2:
                    chosen = cand
                    r.total_replan_count += 1
                    r.state = RobotState.REPLANNING
                    break

            next_pos[r.id] = chosen
            occupied_next.add(chosen)

        return next_pos


class RollingHorizonPlanner(BasePlanner):
    """
    S2 Strategy: RHCR (Rolling-Horizon Collision Resolution / Space-Time A*)
    - Plans conflict-free window of depth w
    - Uses Space-Time A* with reservations
    - Recovers from collisions by local replanning
    """
    def __init__(self, grid: WarehouseGrid, window_size: int = 10, wait_threshold: int = 3):
        super().__init__(grid)
        self.window_size = window_size
        self.wait_threshold = wait_threshold
        self.reservations: Dict[Tuple[int, Tuple[int, int]], int] = {}
        self.edge_reservations: Dict[Tuple[int, Tuple[int, int], Tuple[int, int]], int] = {}

    def _space_time_astar(self, robot: Robot, start_time: int) -> List[Tuple[int, int]]:
        start_pos = robot.position
        target = robot.target
        if target is None:
            return [start_pos]

        dist_map = self.grid.distance_maps.get(target)
        
        def h(pos: Tuple[int, int]) -> float:
            return dist_map[pos[0], pos[1]]

        open_heap = []
        heapq.heappush(open_heap, (h(start_pos), 0, start_pos, [start_pos]))
        visited = set()

        best_path = None
        min_dist_reached = h(start_pos)
        fallback_path = [start_pos]

        while open_heap:
            f, g, curr, path = heapq.heappop(open_heap)
            t = start_time + g

            if curr == target or g >= self.window_size:
                return path

            state_key = (g, curr)
            if state_key in visited:
                continue
            visited.add(state_key)

            if h(curr) < min_dist_reached:
                min_dist_reached = h(curr)
                fallback_path = path

            actions = self.grid.get_neighbors(curr[0], curr[1]) + [curr]
            actions.sort(key=lambda p: (h(p), p == curr))

            for nxt in actions:
                next_t = t + 1
                # Vertex collision
                if (next_t, nxt) in self.reservations and self.reservations[(next_t, nxt)] != robot.id:
                    continue
                # Swap collision
                if (next_t, curr, nxt) in self.edge_reservations and self.edge_reservations[(next_t, curr, nxt)] != robot.id:
                    continue

                new_g = g + 1
                new_h = h(nxt)
                heapq.heappush(open_heap, (new_g + new_h, new_g, nxt, path + [nxt]))

        return fallback_path if len(fallback_path) > 1 else [start_pos, start_pos]

    def _reserve(self, robot_id: int, start_time: int, path: List[Tuple[int, int]]):
        for i, pos in enumerate(path):
            t = start_time + i
            self.reservations[(t, pos)] = robot_id
            if i > 0:
                self.edge_reservations[(t, pos, path[i - 1])] = robot_id

    def plan_step(self, robots: List[Robot], current_time: int, rng: random.Random) -> Dict[int, Tuple[int, int]]:
        # Cleanup old reservations
        self.reservations = {k: v for k, v in self.reservations.items() if k[0] >= current_time}
        self.edge_reservations = {k: v for k, v in self.edge_reservations.items() if k[0] >= current_time}

        for r in robots:
            if r.is_failed():
                for dt in range(self.window_size + 1):
                    self.reservations[(current_time + dt, r.position)] = r.id

        sorted_robots = sorted(
            robots,
            key=lambda r: (r.is_failed(), len(r.planned_path) == 0, r.wait_counter + rng.random()*0.5),
            reverse=True
        )

        planned_moves = {}

        for r in sorted_robots:
            if r.is_failed():
                planned_moves[r.id] = r.position
                continue

            if not r.planned_path or r.wait_counter >= self.wait_threshold:
                # Clear old reservations for this robot
                self.reservations = {k: v for k, v in self.reservations.items() if v != r.id}
                self.edge_reservations = {k: v for k, v in self.edge_reservations.items() if v != r.id}
                
                path = self._space_time_astar(r, current_time)
                self._reserve(r.id, current_time, path)
                r.planned_path = path[1:]
                r.total_replan_count += 1
                r.state = RobotState.REPLANNING

            next_pos = r.planned_path[0] if r.planned_path else r.position
            planned_moves[r.id] = next_pos

        return planned_moves


class DummyPathPlanner(BasePlanner):
    """
    S3 Strategy: Dummy Path Planning (DPP)
    - Full reservation depth with safety token release
    - Resets deadlock clusters by releasing dummy paths
    """
    def __init__(self, grid: WarehouseGrid, reservation_depth: int = 20, wait_threshold: int = 3):
        super().__init__(grid)
        self.reservation_depth = reservation_depth
        self.wait_threshold = wait_threshold
        self.reservations: Dict[Tuple[int, Tuple[int, int]], int] = {}
        self.edge_reservations: Dict[Tuple[int, Tuple[int, int], Tuple[int, int]], int] = {}

    def _reserve_path(self, robot_id: int, start_time: int, path: List[Tuple[int, int]]):
        for i, pos in enumerate(path):
            t = start_time + i
            self.reservations[(t, pos)] = robot_id
            if i > 0:
                self.edge_reservations[(t, pos, path[i - 1])] = robot_id

    def _find_path(self, robot: Robot, start_time: int) -> List[Tuple[int, int]]:
        start_pos = robot.position
        target = robot.target
        if target is None:
            return [start_pos]

        dist_map = self.grid.distance_maps.get(target)
        
        def h(pos: Tuple[int, int]) -> float:
            return dist_map[pos[0], pos[1]]

        open_set = []
        heapq.heappush(open_set, (h(start_pos), 0, start_pos, [start_pos]))
        visited = set()

        fallback = [start_pos]

        while open_set:
            f, g, curr, path = heapq.heappop(open_set)
            t = start_time + g

            if curr == target or g >= self.reservation_depth:
                return path

            state_key = (g, curr)
            if state_key in visited:
                continue
            visited.add(state_key)

            if h(curr) < h(fallback[-1]):
                fallback = path

            neighbors = self.grid.get_neighbors(curr[0], curr[1]) + [curr]
            neighbors.sort(key=lambda p: (h(p), p == curr))

            for nxt in neighbors:
                next_t = t + 1
                if (next_t, nxt) in self.reservations and self.reservations[(next_t, nxt)] != robot.id:
                    continue
                if (next_t, curr, nxt) in self.edge_reservations and self.edge_reservations[(next_t, curr, nxt)] != robot.id:
                    continue

                new_g = g + 1
                new_h = h(nxt)
                heapq.heappush(open_set, (new_g + new_h, new_g, nxt, path + [nxt]))

        return fallback if len(fallback) > 1 else [start_pos, start_pos]

    def plan_step(self, robots: List[Robot], current_time: int, rng: random.Random) -> Dict[int, Tuple[int, int]]:
        self.reservations = {k: v for k, v in self.reservations.items() if k[0] >= current_time}
        self.edge_reservations = {k: v for k, v in self.edge_reservations.items() if k[0] >= current_time}

        for r in robots:
            if r.is_failed():
                for dt in range(self.reservation_depth):
                    self.reservations[(current_time + dt, r.position)] = r.id

        sorted_robots = sorted(
            robots,
            key=lambda r: (r.is_failed(), len(r.planned_path) > 0, r.wait_counter + rng.random()*0.5),
            reverse=True
        )

        planned_moves = {}

        for r in sorted_robots:
            if r.is_failed():
                planned_moves[r.id] = r.position
                continue

            if not r.planned_path or r.wait_counter >= self.wait_threshold:
                self.reservations = {k: v for k, v in self.reservations.items() if v != r.id}
                self.edge_reservations = {k: v for k, v in self.edge_reservations.items() if v != r.id}
                
                path = self._find_path(r, current_time)
                self._reserve_path(r.id, current_time, path)
                r.planned_path = path[1:]
                r.total_replan_count += 1
                r.state = RobotState.REPLANNING

            next_pos = r.planned_path[0] if r.planned_path else r.position
            planned_moves[r.id] = next_pos

        return planned_moves
