import sys
import argparse
from warehouse_sim.grid import WarehouseGrid
from warehouse_sim.simulator import WarehouseSimulator
from warehouse_sim.experiments import experiment_throughput_vs_n, experiment_cycle_time_distribution, experiment_cell_utilization_heatmap


def main():
    parser = argparse.ArgumentParser(description="Warehouse Simulation CLI")
    parser.add_argument("--mode", type=str, default="single", choices=["single", "experiment", "animate"],
                        help="Execution mode: single run, full experiment, or generate animation")
    parser.add_argument("--strategy", "-s", type=str, default="S1", choices=["S1", "S2", "S3"], help="Planning strategy")
    parser.add_argument("--robots", "-N", type=int, default=60, help="Number of robots (fleet size)")
    parser.add_argument("--ticks", "-T", type=int, default=1000, help="Simulation duration (ticks)")
    parser.add_argument("--warmup", type=int, default=200, help="Warmup period to discard (ticks)")
    parser.add_argument("--p_fail", "--p-fail", type=float, default=0.05, help="Step failure probability")
    parser.add_argument("--mtbf", type=float, default=2000.0, help="Mean time between failures")
    parser.add_argument("--mttr", type=float, default=60.0, help="Mean time to repair")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()

    print("=" * 60)
    print("ИМИТАЦИОННАЯ МОДЕЛЬ РОБОТИЗИРОВАННОГО СКЛАДА (lifelong MAPF)")
    print("=" * 60)

    grid = WarehouseGrid()

    if args.mode == "single":
        print(f"Запуск одного прогона: Стратегия={args.strategy}, N={args.robots}, T={args.ticks}, T_р={args.warmup}, p_сб={args.p_fail}")
        sim = WarehouseSimulator(
            grid=grid,
            num_robots=args.robots,
            strategy_name=args.strategy,
            p_step_fail=args.p_fail,
            mtbf=args.mtbf,
            mttr=args.mttr,
            sim_duration=args.ticks,
            warmup_duration=args.warmup,
            seed=args.seed
        )
        res = sim.run()
        print("\n--- РЕЗУЛЬТАТЫ ПРОГОНА ---")
        print(f"Выполнено заданий: {res['completed_tasks']}")
        print(f"Пропускная способность Theta: {res['throughput']:.4f} заданий/такт")
        print(f"Среднее время цикла T_ц: {res['avg_cycle_time']:.2f} +/- {res['std_cycle_time']:.2f} тактов")
        print(f"Доля времени в ожидании omega: {res['wait_fraction']:.4f}")
        print(f"Число перепланирований на 100 заданий rho: {res['replans_per_100_tasks']:.2f}")

    elif args.mode == "experiment":
        print("\nЗапуск комплекса модельных экспериментов...")
        experiment_throughput_vs_n(grid, strategies=["S1", "S2"], n_values=[10, 20, 40, 60, 80, 100, 120], repeats=4)
        experiment_cycle_time_distribution(grid, n_robots=60, strategy="S1", repeats=3)
        experiment_cell_utilization_heatmap(grid, n_values=[40, 100], strategy="S1")

    elif args.mode == "animate":
        from warehouse_sim.visualizer import run_animation
        print(f"\nГенерация GIF-анимации работы склада (N={args.robots}, {args.strategy})...")
        run_animation(grid, num_robots=args.robots, strategy=args.strategy, num_steps=120, save_path="results/warehouse_animation.gif")


if __name__ == "__main__":
    main()
