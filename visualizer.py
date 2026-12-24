"""
Interactive / Animated Visualizer for Warehouse Simulation.
Allows visualizing the movement, congestion, and task execution of robots step-by-step.
Saves animated GIF / MP4 or displays real-time animation.
"""
import os
import argparse
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

from warehouse_sim.grid import WarehouseGrid, CellType
from warehouse_sim.simulator import WarehouseSimulator
from warehouse_sim.robot import RobotState


def run_animation(
    grid: WarehouseGrid,
    num_robots: int = 40,
    strategy: str = "S1",
    num_steps: int = 150,
    interval_ms: int = 100,
    save_path: str = "results/warehouse_animation.gif"
):
    sim = WarehouseSimulator(
        grid=grid,
        num_robots=num_robots,
        strategy_name=strategy,
        p_step_fail=0.03,
        mtbf=1500.0,
        mttr=40.0,
        sim_duration=num_steps,
        warmup_duration=0,
        seed=42
    )

    fig, ax = plt.subplots(figsize=(10, 9))

    # Base background: 0=Aisle (light gray), 1=Obstacle (dark gray), 2=Endpoint (light pink), 3=Workstation (orange)
    bg = np.zeros((grid.height, grid.width, 3), dtype=float)
    for r in range(grid.height):
        for c in range(grid.width):
            ct = grid.grid[r, c]
            if ct == CellType.OBSTACLE:
                bg[r, c] = [0.25, 0.25, 0.25] # dark gray
            elif ct == CellType.ENDPOINT:
                bg[r, c] = [0.90, 0.82, 0.75] # light beige/pink
            elif ct == CellType.WORKSTATION:
                bg[r, c] = [0.95, 0.65, 0.20] # orange
            else:
                bg[r, c] = [0.96, 0.96, 0.96] # white/light gray

    im = ax.imshow(bg, origin='upper')

    # Scatter plots for robots
    moving_scatter = ax.scatter([], [], c='blue', s=45, marker='s', label='В движении', edgecolors='black', linewidth=0.5)
    waiting_scatter = ax.scatter([], [], c='red', s=45, marker='s', label='Ожидание / Затор', edgecolors='black', linewidth=0.5)
    failed_scatter = ax.scatter([], [], c='black', s=55, marker='X', label='Отказ', edgecolors='yellow', linewidth=0.8)

    ax.set_title(f"Имитация роботизированного склада ({strategy}, N={num_robots})\nТакт t=0")
    ax.set_xticks(range(0, grid.width, 5))
    ax.set_yticks(range(0, grid.height, 5))
    ax.grid(True, color='gray', linestyle=':', alpha=0.4)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=3)

    def init():
        moving_scatter.set_offsets(np.empty((0, 2)))
        waiting_scatter.set_offsets(np.empty((0, 2)))
        failed_scatter.set_offsets(np.empty((0, 2)))
        return moving_scatter, waiting_scatter, failed_scatter

    def update(frame):
        sim.step()
        
        mov_pts = []
        wait_pts = []
        fail_pts = []

        for r in sim.robots:
            # (col=x, row=y)
            pt = [r.position[1], r.position[0]]
            if r.state == RobotState.FAILED:
                fail_pts.append(pt)
            elif r.wait_counter > 0:
                wait_pts.append(pt)
            else:
                mov_pts.append(pt)

        moving_scatter.set_offsets(np.array(mov_pts) if mov_pts else np.empty((0, 2)))
        waiting_scatter.set_offsets(np.array(wait_pts) if wait_pts else np.empty((0, 2)))
        failed_scatter.set_offsets(np.array(fail_pts) if fail_pts else np.empty((0, 2)))

        ax.set_title(
            f"Имитация роботизированного склада ({strategy}, N={num_robots})\n"
            f"Такт t={sim.current_time} | Выполнено заданий: {sim.stats.completed_tasks} | Ожидают: {len(wait_pts)}"
        )
        return moving_scatter, waiting_scatter, failed_scatter

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=num_steps,
        init_func=init,
        blit=False,
        interval=interval_ms
    )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"Rendering and saving animation to {save_path} ({num_steps} frames)...")
    anim.save(save_path, writer='pillow', fps=10)
    plt.close()
    print("Animation saved successfully!")


if __name__ == "__main__":
    grid = WarehouseGrid()
    run_animation(grid, num_robots=50, strategy="S1", num_steps=100, save_path="results/warehouse_animation.gif")
