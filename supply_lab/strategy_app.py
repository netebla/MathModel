"""Пайплайн экспериментов стратегий (анализ_стратегий.ipynb) для веб-приложения."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from supply_lab.demand_builder import DemandConfig, build_demand
from supply_lab.strategy_search import (
    FAST_ECHELON_MENUS,
    assemble_strategy_cost_comparison,
    best_per_demand_from_matrix,
    build_all_weekly_panels,
    build_weekly_panel_for_benchmark,
    collect_demands_for_benchmarks,
    default_benchmarks,
    evaluate_echelon_configs,
    enumerate_per_echelon_combinations,
    evaluate_lpr_fitted_policies,
    optimize_per_demand_and_universal,
    pass_through_configs,
    run_catalog_search,
    DemandBenchmark,
)


@dataclass
class StrategyExperimentBundle:
    benchmarks: List[DemandBenchmark]
    cost_matrix: pd.DataFrame
    baseline_df: pd.DataFrame
    best_df: pd.DataFrame
    opt_df: pd.DataFrame
    comparison: pd.DataFrame
    lpr_rules: pd.DataFrame
    weekly_orders: pd.DataFrame
    weekly_costs: pd.DataFrame
    universal_label: str


def _baseline_pass_through(
    benchmarks: Sequence[DemandBenchmark],
    demand_bank: Dict[str, List[List[float]]],
) -> pd.DataFrame:
    pt_cfg = pass_through_configs()
    rows = []
    for bm in benchmarks:
        costs = [evaluate_echelon_configs(pt_cfg, d) for d in demand_bank[bm.key]]
        rows.append({
            "demand_key": bm.key,
            "demand_label": bm.label,
            "pass_through": sum(costs) / len(costs),
        })
    return pd.DataFrame(rows)


def run_strategy_experiments(
    xlsx: Path,
    use_fast_menu: bool = True,
    opt_maxiter: int = 50,
    benchmark_keys: Optional[Sequence[str]] = None,
    stochastic_sample: int = 10,
) -> StrategyExperimentBundle:
    """Полный прогон: перебор, оптимизация, сравнение с §10, понедельные ряды."""
    from supply_lab.lpr_fitting import run_full_fitting

    all_benchmarks = default_benchmarks(xlsx=xlsx, include_actual=True)
    if benchmark_keys:
        keys = set(benchmark_keys)
        benchmarks = [b for b in all_benchmarks if b.key in keys]
    else:
        benchmarks = all_benchmarks

    fitting = run_full_fitting(xlsx)
    demand_bank = collect_demands_for_benchmarks(
        benchmarks, xlsx=xlsx, stochastic_sample=stochastic_sample,
    )
    baseline_df = _baseline_pass_through(benchmarks, demand_bank)
    pt_map = baseline_df.set_index("demand_key")["pass_through"].to_dict()

    menus = FAST_ECHELON_MENUS if use_fast_menu else None
    catalog = enumerate_per_echelon_combinations(menus)
    cost_matrix = run_catalog_search(catalog, benchmarks, xlsx=xlsx, fitting_bundle=fitting)
    best_df = best_per_demand_from_matrix(cost_matrix, benchmarks, baseline_costs=pt_map)
    opt_df, universal_opt = optimize_per_demand_and_universal(
        benchmarks, demand_bank, per_echelon=True, maxiter=opt_maxiter,
    )

    lpr_rules, lpr_costs, _ = evaluate_lpr_fitted_policies(
        benchmarks, demand_bank, xlsx, policy_types=("fitted_10",),
    )
    fact_cost = fitting.fact_replay.metrics["total_cost"]
    comparison = assemble_strategy_cost_comparison(
        benchmarks, baseline_df, best_df, opt_df, lpr_costs, fact_replay_cost=fact_cost,
    )

    weekly_orders, weekly_costs = build_all_weekly_panels(
        benchmarks,
        demand_bank,
        best_df,
        cost_matrix,
        opt_df,
        fitting,
        xlsx=xlsx,
    )

    return StrategyExperimentBundle(
        benchmarks=benchmarks,
        cost_matrix=cost_matrix,
        baseline_df=baseline_df,
        best_df=best_df,
        opt_df=opt_df,
        comparison=comparison,
        lpr_rules=lpr_rules,
        weekly_orders=weekly_orders,
        weekly_costs=weekly_costs,
        universal_label=str(universal_opt.get("mean_cost", "")),
    )


def make_custom_benchmark(
    key: str,
    label: str,
    config: DemandConfig,
) -> DemandBenchmark:
    return DemandBenchmark(key=key, label=label, config=config, mc_runs=1)


def run_weekly_for_demand(
    demand: Sequence[float],
    demand_label: str,
    xlsx: Path,
    best_strategy_key: str,
    cost_matrix: pd.DataFrame,
    opt_row: pd.Series,
    fitting_bundle,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Понедельные ряды для произвольного спроса (те же стратегии сравнения)."""
    bm = make_custom_benchmark("custom", demand_label, DemandConfig(preset="constant"))
    return build_weekly_panel_for_benchmark(
        bm,
        list(demand),
        best_strategy_key,
        cost_matrix,
        opt_row,
        fitting_bundle,
        xlsx=xlsx,
        include_fact_replay=False,
    )


def build_demand_from_ui(
    preset: str,
    xlsx: Path,
    base: float = 5.0,
    jump_week: int = 5,
    jump_value: float = 9.0,
    stoch_mu: float = 9.0,
    stoch_sigma: float = 2.0,
    seed: int = 42,
    horizon: int = 52,
) -> Tuple[List[float], str]:
    cfg = DemandConfig(
        preset=preset,
        base=base,
        jump_week=int(jump_week),
        jump_value=jump_value,
        stochastic_mu=stoch_mu,
        stochastic_sigma=stoch_sigma,
        seed=int(seed),
        horizon=int(horizon),
    )
    demand = build_demand(cfg, xlsx=xlsx if preset == "actual" else None)
    label = f"Спрос: {preset}"
    return demand, label
