"""
Robot model and state machine representation for warehouse simulation.
"""
from enum import Enum
from typing import Tuple, Optional, List


class RobotState(Enum):
    MOVING = "MOVING"               # Движение по маршруту
    WAITING = "WAITING"             # Ожидание освобождения клетки
    REPLANNING = "REPLANNING"       # Перепланирование маршрута
    FAILED = "FAILED"               # Отказ (в ремонте)


class TargetType(Enum):
    ENDPOINT = "ENDPOINT"           # Едет к стеллажу за товаром
    WORKSTATION = "WORKSTATION"     # Везет товар на рабочую станцию


class Robot:
    def __init__(self, robot_id: int, initial_pos: Tuple[int, int]):
        self.id = robot_id
        self.position: Tuple[int, int] = initial_pos
        self.target: Optional[Tuple[int, int]] = None
        self.target_type: Optional[TargetType] = None
        
        self.state: RobotState = RobotState.MOVING
        self.planned_path: List[Tuple[int, int]] = []
        
        # Reliability & Failures
        self.time_to_failure: float = 0.0
        self.time_to_repair: float = 0.0
        
        # Task & Congestion Metrics
        self.current_task_start_time: int = 0
        self.wait_counter: int = 0          # Число тактов подряд в ожидании
        self.total_wait_steps: int = 0
        self.total_move_steps: int = 0
        self.total_replan_count: int = 0
        self.completed_tasks_count: int = 0

    def assign_task(self, target: Tuple[int, int], target_type: TargetType, current_time: int):
        self.target = target
        self.target_type = target_type
        self.current_task_start_time = current_time
        self.wait_counter = 0
        self.planned_path = []
        self.state = RobotState.MOVING

    def record_wait(self):
        self.wait_counter += 1
        self.total_wait_steps += 1
        self.state = RobotState.WAITING

    def record_move(self, new_pos: Tuple[int, int]):
        self.position = new_pos
        self.wait_counter = 0
        self.total_move_steps += 1
        self.state = RobotState.MOVING

    def is_failed(self) -> bool:
        return self.state == RobotState.FAILED
