"""
Warehouse Simulator core engine.
Implements:
- Discrete-time step-by-step MAPF execution
- Conflict checking & resolution (vertex and swap conflicts)
- Step failure stochasticity (p_step_fail)
- MTBF / MTTR exponential reliability failure engine
- Task dispatcher (endpoints <-> workstations)
- Statistics and cell utilization tracking
- Warmup cutoff (T_warmup)
"""
from typing import List, Dict, Tuple, Optional
import random
import numpy as np

from .grid import WarehouseGrid, CellType
from .robot import Robot, RobotState, TargetType
from .planners import BasePlanner, GreedyPriorityPlanner, RollingHorizonPlanner, DummyPathPlanner


class SimulationStats:
    def __init__(self, grid_height: int, grid_width: int):
        self.grid_height = grid_height
        self.grid_width = grid_width
        
        self.completed_tasks: int = 0
        self.cycle_times: List[int] = []
        self.total_wait_ticks: int = 0
        self.total_active_ticks: int = 0
        self.total_replans: int = 0
        self.cell_utilization = np.zeros((grid_height, grid_width), dtype=int)

    def record_cell_usage(self, r: int, c: int):
        self.cell_utilization[r, c] += 1

    def reset_warmup(self):
        """Reset counters after warmup period T_warmup."""
        self.completed_tasks = 0
        self.cycle_times = []
        self.total_wait_ticks = 0
        self.total_active_ticks = 0
        self.total_replans = 0
        self.cell_utilization.fill(0)


class WarehouseSimulator:
    def __init__(
        self,
        grid: Optional[WarehouseGrid] = None,
        num_robots: int = 60,
        strategy_name: str = "S1",
        p_step_fail: float = 0.05,
        mtbf: float = 2000.0,
        mttr: float = 60.0,
        sim_duration: int = 1000,
        warmup_duration: int = 200,
        seed: Optional[int] = None,
        planner_kwargs: Optional[dict] = None
    ):
        self.grid = grid if grid is not None else WarehouseGrid()
        self.num_robots = num_robots
        self.strategy_name = strategy_name
        self.p_step_fail = p_step_fail
        self.mtbf = mtbf
        self.mttr = mttr
        self.sim_duration = sim_duration
        self.warmup_duration = warmup_duration
        
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        
        # Instantiate planner
        p_kwargs = planner_kwargs or {}
        if strategy_name == "S1":
            self.planner: BasePlanner = GreedyPriorityPlanner(self.grid, **p_kwargs)
        elif strategy_name == "S2":
            self.planner = RollingHorizonPlanner(self.grid, **p_kwargs)
        elif strategy_name == "S3":
            self.planner = DummyPathPlanner(self.grid, **p_kwargs)
        else:
            raise ValueError(f"Unknown strategy: {strategy_name}")

        self.robots: List[Robot] = []
        self.stats = SimulationStats(self.grid.height, self.grid.width)
        self.current_time = 0
        
        self._init_robots()

    def _init_robots(self):
        # Place robots uniformly at distinct endpoints
        available_endpoints = list(self.grid.endpoints)
        self.rng.shuffle(available_endpoints)
        
        if self.num_robots > len(available_endpoints):
            raise ValueError(f"Too many robots ({self.num_robots}) for available endpoints ({len(available_endpoints)})")
            
        for i in range(self.num_robots):
            pos = available_endpoints[i]
            robot = Robot(robot_id=i, initial_pos=pos)
            
            # Initial failure time sampled from exponential distribution
            robot.time_to_failure = self.rng.expovariate(1.0 / self.mtbf) if self.mtbf > 0 else float('inf')
            
            # Initial task: go to a random workstation
            target_station = self.rng.choice(self.grid.workstations)
            robot.assign_task(target_station, TargetType.WORKSTATION, current_time=0)
            
            self.robots.append(robot)

    def _sample_next_target(self, robot: Robot) -> Tuple[Tuple[int, int], TargetType]:
        # Cycle: WORKSTATION -> ENDPOINT -> WORKSTATION
        if robot.target_type == TargetType.WORKSTATION:
            # Pick a random endpoint
            nxt = self.rng.choice(self.grid.endpoints)
            return nxt, TargetType.ENDPOINT
        else:
            # Pick a random workstation
            nxt = self.rng.choice(self.grid.workstations)
            return nxt, TargetType.WORKSTATION

    def _update_failures(self):
        for robot in self.robots:
            if robot.is_failed():
                robot.time_to_repair -= 1.0
                if robot.time_to_repair <= 0:
                    # Repaired!
                    robot.state = RobotState.MOVING
                    robot.time_to_failure = self.rng.expovariate(1.0 / self.mtbf) if self.mtbf > 0 else float('inf')
                    robot.planned_path = []
            else:
                robot.time_to_failure -= 1.0
                if robot.time_to_failure <= 0:
                    # Break down!
                    robot.state = RobotState.FAILED
                    robot.time_to_repair = self.rng.expovariate(1.0 / self.mttr) if self.mttr > 0 else 10.0
                    robot.planned_path = []

    def _resolve_conflicts_and_step_failures(self, proposed_moves: Dict[int, Tuple[int, int]]) -> Dict[int, Tuple[int, int]]:
        """
        Validates transitions:
        - Prevents step failure with probability p_step_fail
        - Resolves vertex conflicts: no two robots in same cell
        - Resolves swap / edge conflicts: no robot A->B while B->A
        - Propagates cascading cancellations if a robot's move is canceled
        """
        actual_moves = {r.id: proposed_moves.get(r.id, r.position) for r in self.robots}
        
        # 1. Random step failures (stochastic slippage/delay)
        for r in self.robots:
            if not r.is_failed() and actual_moves[r.id] != r.position:
                if self.rng.random() < self.p_step_fail:
                    actual_moves[r.id] = r.position

        curr_pos = {r.id: r.position for r in self.robots}

        # 2. Iterative conflict resolution until stable
        changed = True
        while changed:
            changed = False
            
            # Check edge / swap conflicts
            for r1 in self.robots:
                for r2 in self.robots:
                    if r1.id < r2.id:
                        if actual_moves[r1.id] == curr_pos[r2.id] and actual_moves[r2.id] == curr_pos[r1.id] and actual_moves[r1.id] != curr_pos[r1.id]:
                            # Swap conflict -> cancel moves
                            actual_moves[r1.id] = curr_pos[r1.id]
                            actual_moves[r2.id] = curr_pos[r2.id]
                            changed = True

            # Check vertex conflicts
            target_counts: Dict[Tuple[int, int], List[int]] = {}
            for r_id, target_cell in actual_moves.items():
                target_counts.setdefault(target_cell, []).append(r_id)

            for cell, robot_ids in target_counts.items():
                if len(robot_ids) > 1:
                    # Conflict! Prefer robot that is already staying or highest wait counter
                    robot_objs = [self.robots[rid] for rid in robot_ids]
                    # Winner is the one staying in place, else highest wait counter
                    winner = max(robot_objs, key=lambda rob: (actual_moves[rob.id] == rob.position, rob.wait_counter))
                    for rob in robot_objs:
                        if rob.id != winner.id:
                            if actual_moves[rob.id] != curr_pos[rob.id]:
                                actual_moves[rob.id] = curr_pos[rob.id]
                                changed = True

        return actual_moves

    def step(self):
        # 1. Warmup reset check
        if self.current_time == self.warmup_duration:
            self.stats.reset_warmup()

        # 2. Update robot failure timers
        self._update_failures()

        # 3. Planning step
        proposed_moves = self.planner.plan_step(self.robots, self.current_time, self.rng)

        # 4. Resolve conflicts and stochastic delays
        actual_moves = self._resolve_conflicts_and_step_failures(proposed_moves)

        # 5. Execute moves and update metrics
        for robot in self.robots:
            new_pos = actual_moves[robot.id]
            
            if new_pos == robot.position:
                robot.record_wait()
                if self.current_time >= self.warmup_duration:
                    self.stats.total_wait_ticks += 1
            else:
                robot.record_move(new_pos)
                if robot.planned_path and robot.planned_path[0] == new_pos:
                    robot.planned_path.pop(0)

            if self.current_time >= self.warmup_duration:
                self.stats.total_active_ticks += 1
                self.stats.record_cell_usage(robot.position[0], robot.position[1])

            # Check target reached
            if robot.position == robot.target:
                task_cycle_time = self.current_time - robot.current_task_start_time
                robot.completed_tasks_count += 1
                
                if self.current_time >= self.warmup_duration:
                    self.stats.completed_tasks += 1
                    self.stats.cycle_times.append(task_cycle_time)
                
                # Assign new target
                nxt_target, nxt_type = self._sample_next_target(robot)
                robot.assign_task(nxt_target, nxt_type, self.current_time)

        self.current_time += 1

    def run(self) -> Dict[str, float]:
        """Runs the simulation for sim_duration ticks and returns summary metrics."""
        for _ in range(self.sim_duration):
            self.step()

        effective_ticks = max(1, self.sim_duration - self.warmup_duration)
        throughput = self.stats.completed_tasks / effective_ticks
        avg_cycle_time = float(np.mean(self.stats.cycle_times)) if self.stats.cycle_times else 0.0
        std_cycle_time = float(np.std(self.stats.cycle_times)) if self.stats.cycle_times else 0.0
        wait_fraction = self.stats.total_wait_ticks / max(1, self.num_robots * effective_ticks)
        
        total_replans = sum(r.total_replan_count for r in self.robots)
        replans_per_100 = (total_replans / max(1, self.stats.completed_tasks)) * 100.0

        return {
            "throughput": throughput,
            "avg_cycle_time": avg_cycle_time,
            "std_cycle_time": std_cycle_time,
            "wait_fraction": wait_fraction,
            "replans_per_100_tasks": replans_per_100,
            "completed_tasks": self.stats.completed_tasks,
            "num_robots": self.num_robots,
            "strategy": self.strategy_name
        }
