"""
Experiment runner and evaluation suite for the warehouse simulation.
Runs:
1. Throughput vs N (robot fleet size) for S1, S2, S3 with confidence intervals (Student-t)
2. Cycle time distribution fitting (Gamma, Exponential, Normal, Lognormal) and Kolmogorov-Smirnov test
3. Reliability & step failure sensitivity analysis (varying p_step_fail, MTBF, MTTR)
4. Heatmap of cell utilization U (congestion analysis)
"""
import os
import argparse
import time
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import pandas as pd

from warehouse_sim.grid import WarehouseGrid
from warehouse_sim.simulator import WarehouseSimulator


def compute_confidence_interval(data: list, confidence: float = 0.95):
    """Computes mean and half-width of Student-t confidence interval."""
    a = 1.0 * np.array(data)
    n = len(a)
    if n <= 1:
        return np.mean(a), 0.0
    m, se = np.mean(a), stats.sem(a)
    h = se * stats.t.ppf((1 + confidence) / 2.0, n - 1)
    return m, h


def experiment_throughput_vs_n(
    grid: WarehouseGrid,
    strategies: list = ["S1", "S2"],
    n_values: list = [10, 20, 40, 60, 80, 100, 120, 140, 160],
    repeats: int = 5,
    sim_duration: int = 1000,
    warmup: int = 200,
    output_dir: str = "results"
):
    """Runs experiment 1: Throughput and metrics vs fleet size N."""
    os.makedirs(output_dir, exist_ok=True)
    results = []

    print(f"\n=== Experiment 1: Throughput vs Fleet Size N ({strategies}, N={n_values}, repeats={repeats}) ===")

    for strat in strategies:
        for n in n_values:
            ths = []
            cycles = []
            waits = []
            replans = []
            
            t0 = time.time()
            for r in range(repeats):
                seed = 1000 * r + n
                sim = WarehouseSimulator(
                    grid=grid,
                    num_robots=n,
                    strategy_name=strat,
                    p_step_fail=0.05,
                    mtbf=2000.0,
                    mttr=60.0,
                    sim_duration=sim_duration,
                    warmup_duration=warmup,
                    seed=seed
                )
                res = sim.run()
                ths.append(res["throughput"])
                cycles.append(res["avg_cycle_time"])
                waits.append(res["wait_fraction"])
                replans.append(res["replans_per_100_tasks"])
                
            elapsed = time.time() - t0
            th_mean, th_ci = compute_confidence_interval(ths)
            cyc_mean, _ = compute_confidence_interval(cycles)
            wait_mean, _ = compute_confidence_interval(waits)
            rep_mean, _ = compute_confidence_interval(replans)
            
            print(f"[{strat}] N={n:3d} | Theta = {th_mean:.3f} +/- {th_ci:.3f} | T_cycle = {cyc_mean:.1f} | Wait = {wait_mean:.2f} | Time = {elapsed:.1f}s")
            
            results.append({
                "strategy": strat,
                "N": n,
                "throughput_mean": th_mean,
                "throughput_ci": th_ci,
                "cycle_time_mean": cyc_mean,
                "wait_fraction_mean": wait_mean,
                "replans_per_100_mean": rep_mean
            })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "throughput_vs_n.csv"), index=False)

    # Plot Throughput vs N
    plt.figure(figsize=(9, 5))
    for strat in strategies:
        sub = df[df["strategy"] == strat]
        plt.errorbar(
            sub["N"],
            sub["throughput_mean"],
            yerr=sub["throughput_ci"],
            fmt='-o',
            capsize=4,
            label=f"Стратегия {strat}"
        )
    plt.xlabel("Число роботов N, шт.")
    plt.ylabel("Пропускная способность $\\Theta$, заданий/такт")
    plt.title("Зависимость пропускной способности склада от числа роботов")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "throughput_vs_n.png"), dpi=200)
    plt.close()

    print(f"Saved results and plot to {output_dir}/")
    return df


def experiment_cycle_time_distribution(
    grid: WarehouseGrid,
    n_robots: int = 60,
    strategy: str = "S1",
    repeats: int = 4,
    sim_duration: int = 1500,
    warmup: int = 200,
    output_dir: str = "results"
):
    """Runs experiment 2: Cycle time distribution fitting & goodness-of-fit."""
    os.makedirs(output_dir, exist_ok=True)
    all_cycle_times = []

    print(f"\n=== Experiment 2: Cycle Time Distribution Analysis (N={n_robots}, {strategy}) ===")

    for r in range(repeats):
        sim = WarehouseSimulator(
            grid=grid,
            num_robots=n_robots,
            strategy_name=strategy,
            p_step_fail=0.05,
            mtbf=2000.0,
            mttr=60.0,
            sim_duration=sim_duration,
            warmup_duration=warmup,
            seed=42 + r * 10
        )
        sim.run()
        all_cycle_times.extend(sim.stats.cycle_times)

    data = np.array(all_cycle_times)
    print(f"Collected {len(data)} task cycle time observations. Mean={np.mean(data):.2f}, Std={np.std(data):.2f}, CV={np.std(data)/np.mean(data):.2f}")

    # Fit distributions
    dists = {
        "Экспоненциальное": stats.expon,
        "Гамма": stats.gamma,
        "Логнормальное": stats.lognorm,
        "Нормальное": stats.norm
    }

    fit_results = []
    x = np.linspace(min(data), np.percentile(data, 99.5), 300)

    plt.figure(figsize=(9, 5))
    plt.hist(data, bins=35, density=True, alpha=0.5, color='gray', label='Эмпирические данные')

    for name, dist in dists.items():
        params = dist.fit(data)
        ks_stat, p_val = stats.kstest(data, dist.name, args=params)
        log_lik = np.sum(dist.logpdf(data, *params))
        k_params = len(params)
        aic = 2 * k_params - 2 * log_lik
        
        fit_results.append({
            "Distribution": name,
            "KS_statistic": ks_stat,
            "p_value": p_val,
            "AIC": aic,
            "params": str(params)
        })
        
        pdf = dist.pdf(x, *params)
        plt.plot(x, pdf, label=f"{name} (AIC={aic:.0f})", linewidth=1.8)

    plt.xlabel("Время цикла $T_ц$, тактов")
    plt.ylabel("Плотность вероятности")
    plt.title(f"Эмпирическая плотность времени цикла и теоретические распределения (N={n_robots})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cycle_time_distribution.png"), dpi=200)
    plt.close()

    df_fit = pd.DataFrame(fit_results)
    df_fit.to_csv(os.path.join(output_dir, "distribution_fits.csv"), index=False)
    print(df_fit[["Distribution", "KS_statistic", "p_value", "AIC"]])
    return df_fit


def experiment_cell_utilization_heatmap(
    grid: WarehouseGrid,
    n_values: list = [40, 100],
    strategy: str = "S1",
    output_dir: str = "results"
):
    """Generates 2D heatmap of cell utilization to detect bottlenecks and congestion."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, len(n_values), figsize=(6 * len(n_values), 5))
    if len(n_values) == 1:
        axes = [axes]

    for idx, n in enumerate(n_values):
        sim = WarehouseSimulator(
            grid=grid,
            num_robots=n,
            strategy_name=strategy,
            p_step_fail=0.05,
            mtbf=2000.0,
            mttr=60.0,
            sim_duration=1000,
            warmup_duration=200,
            seed=42
        )
        sim.run()
        
        eff_ticks = sim.sim_duration - sim.warmup_duration
        usage_fraction = sim.stats.cell_utilization / float(eff_ticks)
        
        # Mask out obstacles
        masked_usage = np.ma.masked_where(grid.grid == 1, usage_fraction)
        
        im = axes[idx].imshow(masked_usage, cmap='magma', origin='upper')
        axes[idx].set_title(f"Загрузка клеток (N = {n} роботов, {strategy})")
        axes[idx].set_xlabel("Столбец сетки (X)")
        axes[idx].set_ylabel("Строка сетки (Y)")
        fig.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04, label="Доля робото-тактов")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cell_utilization_heatmap.png"), dpi=200)
    plt.close()
    print(f"Heatmap saved to {output_dir}/cell_utilization_heatmap.png")


def main():
    parser = argparse.ArgumentParser(description="Warehouse Lifelong MAPF Simulation Experiments")
    parser.add_argument("--exp", type=str, default="all", choices=["all", "throughput", "distribution", "heatmap"])
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--outdir", type=str, default="results")
    args = parser.parse_args()

    print("Initializing shared warehouse grid layout (33x36)...")
    grid = WarehouseGrid()
    grid.print_summary()

    if args.exp in ["all", "throughput"]:
        experiment_throughput_vs_n(grid, strategies=["S1", "S2"], n_values=[10, 20, 40, 60, 80, 100, 120, 140], repeats=args.repeats, output_dir=args.outdir)

    if args.exp in ["all", "distribution"]:
        experiment_cycle_time_distribution(grid, n_robots=60, strategy="S1", repeats=args.repeats, output_dir=args.outdir)

    if args.exp in ["all", "heatmap"]:
        experiment_cell_utilization_heatmap(grid, n_values=[40, 100], strategy="S1", output_dir=args.outdir)

    print("\nAll experiments completed successfully!")


if __name__ == "__main__":
    main()
