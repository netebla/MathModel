"""
Поиск стратегий заказа по звеньям (перебор и оптимизация).

Возможности:
- бенчмарки спроса (расширяемый набор);
- каталог дискретных политик (в т.ч. разные правила на каждое звено);
- перебор комбинаций;
- оптимизация линейной политики (единая или по звеньям).
"""

from __future__ import annotations

import itertools
import statistics
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

import sim
from supply_lab.demand_builder import DemandConfig, build_demand, expanded_benchmark_configs
from supply_lab.lpr_policies import build_policies, make_linear_policy

LINEAR_FEATURES = ["incoming", "backlog", "ma3_incoming", "const"]
ECHELON_LABELS = {e: sim.ECHELON_LABELS[e] for e in sim.ECHELON_NAMES}

# Дискретное меню политик: ключ → конфиг одного звена
POLICY_VARIANTS: Dict[str, dict] = {
    "pass_through": {"type": "pass_through"},
    "shared_demand": {"type": "shared_demand"},
    "ma2": {"type": "moving_avg", "window": 2},
    "ma3": {"type": "moving_avg", "window": 3},
    "ma4": {"type": "moving_avg", "window": 4},
    "def025": {"type": "deficit_k", "k": 0.25},
    "def05": {"type": "deficit_k", "k": 0.5},
    "def075": {"type": "deficit_k", "k": 0.75},
    "def10": {"type": "deficit_k", "k": 1.0},
    "info0": {"type": "info_delay", "delay": 0},
    "info1": {"type": "info_delay", "delay": 1},
    "info2": {"type": "info_delay", "delay": 2},
    "info3": {"type": "info_delay", "delay": 3},
    "info4": {"type": "info_delay", "delay": 4},
}

# Рекомендуемые меню по ролям звена (можно переопределить в ноутбуке)
DEFAULT_ECHELON_MENUS: Dict[str, List[str]] = {
    "retail": ["pass_through", "ma3", "def05"],
    "wholesaler": ["pass_through", "ma2", "ma3", "ma4", "info1", "info2", "info3", "def05"],
    "distributor": ["pass_through", "ma2", "ma3", "ma4", "info1", "info2", "info3", "def05"],
    "factory": ["pass_through", "ma2", "ma3", "ma4", "info1", "info2", "info3", "def05"],
}

# Укороченное меню для быстрого прогона в ноутбуке
FAST_ECHELON_MENUS: Dict[str, List[str]] = {
    "retail": ["pass_through", "ma3"],
    "wholesaler": ["pass_through", "ma3", "info2", "info3"],
    "distributor": ["pass_through", "ma3", "info2", "info3"],
    "factory": ["pass_through", "ma3", "info2", "info3"],
}

LINEAR_BOUNDS_PER_COEF = [(0.0, 2.0), (0.0, 2.5), (-1.0, 1.0), (0.0, 5.0)]


@dataclass
class DemandBenchmark:
    key: str
    label: str
    config: DemandConfig
    mc_runs: int = 1


@dataclass
class StrategySpec:
    key: str
    label: str
    echelon_configs: Dict[str, dict]
    echelon_variants: Optional[Dict[str, str]] = None  # retail→ma3, …


def benchmarks_from_configs(
    configs: List[Tuple[str, str, DemandConfig, int]],
    xlsx: Optional[Path] = None,
) -> List[DemandBenchmark]:
    return [DemandBenchmark(k, lbl, cfg, mc) for k, lbl, cfg, mc in configs]


def default_benchmarks(
    xlsx: Optional[Path] = None,
    include_actual: bool = True,
) -> List[DemandBenchmark]:
    """Бенчмарки из расширенного реестра пресетов спроса."""
    configs = expanded_benchmark_configs(include_actual=include_actual and xlsx is not None)
    return benchmarks_from_configs(configs)


def _pt_all() -> Dict[str, dict]:
    return {e: {"type": "pass_through"} for e in sim.ECHELON_NAMES}


def pass_through_configs() -> Dict[str, dict]:
    return _pt_all()


def variant_to_config(variant_key: str) -> dict:
    if variant_key not in POLICY_VARIANTS:
        raise KeyError(f"Unknown policy variant: {variant_key}")
    return deepcopy(POLICY_VARIANTS[variant_key])


def build_echelon_configs(selection: Dict[str, str]) -> Dict[str, dict]:
    """selection: {echelon: variant_key} → полный конфиг для simulate_multi."""
    return {e: variant_to_config(selection[e]) for e in sim.ECHELON_NAMES}


def strategy_label_from_selection(selection: Dict[str, str]) -> str:
    parts = [f"{ECHELON_LABELS[e][:3]}:{selection[e]}" for e in sim.ECHELON_NAMES]
    return " | ".join(parts)


def strategy_key_from_selection(selection: Dict[str, str]) -> str:
    return "__".join(f"{e}={selection[e]}" for e in sim.ECHELON_NAMES)


def enumerate_per_echelon_combinations(
    menus: Optional[Dict[str, List[str]]] = None,
) -> List[StrategySpec]:
    """Полный перебор: своё правило из меню на каждое звено."""
    menus = menus or DEFAULT_ECHELON_MENUS
    keys = list(sim.ECHELON_NAMES)
    option_lists = [menus[e] for e in keys]
    catalog: List[StrategySpec] = []
    for combo in itertools.product(*option_lists):
        selection = dict(zip(keys, combo))
        catalog.append(
            StrategySpec(
                key=strategy_key_from_selection(selection),
                label=strategy_label_from_selection(selection),
                echelon_configs=build_echelon_configs(selection),
                echelon_variants=selection,
            )
        )
    return catalog


def build_uniform_catalog() -> List[StrategySpec]:
    """Одна политика на все звенья (базовый каталог)."""
    catalog: List[StrategySpec] = []
    for vkey, cfg in POLICY_VARIANTS.items():
        if vkey == "shared_demand":
            continue
        full = {e: deepcopy(cfg) for e in sim.ECHELON_NAMES}
        catalog.append(
            StrategySpec(
                key=f"all_{vkey}",
                label=f"Все: {vkey}",
                echelon_configs=full,
                echelon_variants={e: vkey for e in sim.ECHELON_NAMES},
            )
        )
    full = {e: POLICY_VARIANTS["shared_demand"] for e in sim.ECHELON_NAMES}
    catalog.append(
        StrategySpec(
            key="all_shared_demand",
            label="Все: shared_demand",
            echelon_configs=full,
            echelon_variants={e: "shared_demand" for e in sim.ECHELON_NAMES},
        )
    )
    return catalog


def resolve_demand_series(
    benchmark: DemandBenchmark,
    xlsx: Optional[Path] = None,
    run_idx: int = 0,
) -> List[float]:
    cfg = benchmark.config
    if benchmark.mc_runs > 1:
        cfg = DemandConfig(
            preset=cfg.preset,
            base=cfg.base,
            jump_week=cfg.jump_week,
            jump_value=cfg.jump_value,
            multi_jumps=list(cfg.multi_jumps),
            stochastic_mu=cfg.stochastic_mu,
            stochastic_sigma=cfg.stochastic_sigma,
            seed=cfg.seed + run_idx,
            horizon=cfg.horizon,
            tail_mode=cfg.tail_mode,
            pulse_weeks=list(cfg.pulse_weeks),
            ramp_weeks=cfg.ramp_weeks,
        )
    return build_demand(cfg, xlsx=xlsx)


def collect_demands_for_benchmarks(
    benchmarks: Sequence[DemandBenchmark],
    xlsx: Optional[Path] = None,
    stochastic_sample: int = 10,
) -> Dict[str, List[List[float]]]:
    """Для каждого бенчмарка — один или несколько рядов спроса."""
    out: Dict[str, List[List[float]]] = {}
    for bm in benchmarks:
        series_list: List[List[float]] = []
        runs = bm.mc_runs if bm.config.preset in ("stochastic", "volatile") else 1
        if runs > 1:
            runs = min(runs, stochastic_sample)
        for i in range(runs):
            series_list.append(resolve_demand_series(bm, xlsx, run_idx=i))
        out[bm.key] = series_list
    return out


def evaluate_echelon_configs(
    echelon_configs: Dict[str, dict],
    demand: Sequence[float],
    fitting_bundle=None,
) -> float:
    policies = build_policies(echelon_configs, fitting_bundle)
    return sim.simulate_multi(list(demand), policies).metrics["total_cost"]


def evaluate_on_benchmark(
    echelon_configs: Dict[str, dict],
    benchmark: DemandBenchmark,
    xlsx: Optional[Path] = None,
    fitting_bundle=None,
) -> float:
    costs = []
    runs = benchmark.mc_runs if benchmark.config.preset in ("stochastic", "volatile") else 1
    for i in range(runs):
        demand = resolve_demand_series(benchmark, xlsx, run_idx=i)
        costs.append(evaluate_echelon_configs(echelon_configs, demand, fitting_bundle))
    return statistics.mean(costs)


def evaluate_strategy_spec(
    spec: StrategySpec,
    benchmark: DemandBenchmark,
    xlsx: Optional[Path] = None,
    fitting_bundle=None,
) -> float:
    return evaluate_on_benchmark(spec.echelon_configs, benchmark, xlsx, fitting_bundle)


def run_catalog_search(
    catalog: List[StrategySpec],
    benchmarks: Sequence[DemandBenchmark],
    xlsx: Optional[Path] = None,
    fitting_bundle=None,
    progress_every: int = 0,
) -> pd.DataFrame:
    rows = []
    for i, spec in enumerate(catalog):
        row = {"strategy_key": spec.key, "strategy_label": spec.label}
        if spec.echelon_variants:
            for e, v in spec.echelon_variants.items():
                row[f"var_{e}"] = v
        costs = []
        for bm in benchmarks:
            c = evaluate_strategy_spec(spec, bm, xlsx, fitting_bundle)
            row[bm.key] = c
            costs.append(c)
        row["mean_cost"] = statistics.mean(costs)
        rows.append(row)
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  … {i + 1}/{len(catalog)}")
    return pd.DataFrame(rows).set_index("strategy_key")


def best_per_demand_from_matrix(
    cost_matrix: pd.DataFrame,
    benchmarks: Sequence[DemandBenchmark],
    baseline_costs: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    numeric_cols = [b.key for b in benchmarks]
    rows = []
    for col in numeric_cols:
        idx = cost_matrix[col].idxmin()
        pt_cost = baseline_costs.get(col) if baseline_costs else None
        rows.append({
            "demand_key": col,
            "demand_label": next(b.label for b in benchmarks if b.key == col),
            "best_strategy_key": idx,
            "best_strategy_label": cost_matrix.loc[idx, "strategy_label"],
            "min_cost": cost_matrix.loc[idx, col],
            "pass_through_cost": pt_cost,
            "saving_vs_pt": (pt_cost - cost_matrix.loc[idx, col]) if pt_cost is not None else None,
        })
    return pd.DataFrame(rows)


def universal_best_from_matrix(cost_matrix: pd.DataFrame) -> pd.Series:
    idx = cost_matrix["mean_cost"].idxmin()
    return pd.Series({
        "strategy_key": idx,
        "strategy_label": cost_matrix.loc[idx, "strategy_label"],
        "mean_cost": cost_matrix.loc[idx, "mean_cost"],
    })


# --- Линейные политики ---

def _coefs_from_slice(params: Sequence[float], start: int) -> List[float]:
    a, b, d, g = params[start : start + 4]
    return [max(0.0, a), max(0.0, b), float(d), max(0.0, g)]


def make_linear_echelon_configs(
    params: Sequence[float],
    per_echelon: bool = True,
    delay: int = 0,
) -> Dict[str, dict]:
    """per_echelon=False → одни коэффициенты на все звенья (4 параметра)."""
    configs: Dict[str, dict] = {}
    if per_echelon:
        for i, e in enumerate(sim.ECHELON_NAMES):
            coefs = _coefs_from_slice(params, i * 4)
            configs[e] = {
                "type": "custom_linear",
                "features": LINEAR_FEATURES,
                "coefs": coefs,
                "delay": delay,
            }
    else:
        coefs = _coefs_from_slice(params, 0)
        for e in sim.ECHELON_NAMES:
            configs[e] = {
                "type": "custom_linear",
                "features": LINEAR_FEATURES,
                "coefs": list(coefs),
                "delay": delay,
            }
    return configs


def _mean_cost_on_demands(
    echelon_configs: Dict[str, dict],
    demands: List[List[float]],
) -> float:
    return statistics.mean(
        evaluate_echelon_configs(echelon_configs, d) for d in demands
    )


def optimize_linear_policy(
    demands: List[List[float]],
    per_echelon: bool = False,
    delay: int = 0,
    seed: int = 42,
    maxiter: int = 80,
) -> dict:
    n_params = len(sim.ECHELON_NAMES) * 4 if per_echelon else 4
    bounds = LINEAR_BOUNDS_PER_COEF * (len(sim.ECHELON_NAMES) if per_echelon else 1)

    def objective(params):
        cfg = make_linear_echelon_configs(params, per_echelon=per_echelon, delay=delay)
        return _mean_cost_on_demands(cfg, demands)

    res = differential_evolution(
        objective,
        bounds=bounds,
        seed=seed,
        maxiter=maxiter,
        polish=True,
        tol=0.5,
    )
    final_cfg = make_linear_echelon_configs(res.x, per_echelon=per_echelon, delay=delay)
    per_series = [evaluate_echelon_configs(final_cfg, d) for d in demands]
    coefs_by_echelon = {
        e: final_cfg[e]["coefs"] for e in sim.ECHELON_NAMES
    }
    return {
        "per_echelon": per_echelon,
        "echelon_configs": final_cfg,
        "coefs_by_echelon": coefs_by_echelon,
        "mean_cost": res.fun,
        "per_series_costs": per_series,
        "optimizer_success": res.success,
        "raw_params": list(res.x),
    }


def optimize_per_demand_and_universal(
    benchmarks: Sequence[DemandBenchmark],
    demand_bank: Dict[str, List[List[float]]],
    per_echelon: bool = True,
    maxiter: int = 60,
    seed: int = 42,
) -> Tuple[pd.DataFrame, dict]:
    """Для каждого типа спроса — своя оптимальная линейная политика + одна универсальная."""
    per_rows = []
    for bm in benchmarks:
        demands = demand_bank[bm.key]
        opt = optimize_linear_policy(
            demands, per_echelon=per_echelon, maxiter=maxiter, seed=seed
        )
        row = {
            "demand_key": bm.key,
            "demand_label": bm.label,
            "mean_cost": opt["mean_cost"],
            "per_echelon": per_echelon,
        }
        for e in sim.ECHELON_NAMES:
            c = opt["coefs_by_echelon"][e]
            row[f"{e}_coefs"] = c
            row[f"{e}_α"], row[f"{e}_β"], row[f"{e}_δ"], row[f"{e}_γ"] = c
        per_rows.append(row)

    all_demands = [d for series in demand_bank.values() for d in series]
    universal = optimize_linear_policy(
        all_demands, per_echelon=per_echelon, maxiter=maxiter, seed=seed
    )
    return pd.DataFrame(per_rows), universal


def echelon_coefs_wide(df: pd.DataFrame) -> pd.DataFrame:
    """Таблица коэффициентов для визуализации."""
    rows = []
    for _, r in df.iterrows():
        for e in sim.ECHELON_NAMES:
            rows.append({
                "demand": r["demand_label"],
                "echelon": ECHELON_LABELS[e],
                "α": r[f"{e}_α"],
                "β": r[f"{e}_β"],
                "δ": r[f"{e}_δ"],
                "γ": r[f"{e}_γ"],
                "cost": r["mean_cost"],
            })
    return pd.DataFrame(rows)


def evaluate_lpr_fitted_policies(
    benchmarks: Sequence[DemandBenchmark],
    demand_bank: Dict[str, List[List[float]]],
    xlsx: Path,
    policy_types: Sequence[str] = ("fitted_84", "fitted_9", "fitted_10"),
) -> Tuple[pd.DataFrame, pd.DataFrame, object]:
    """
    Затраты, если вместо оптимальных стратегий звенья ведут себя как в §8.4 / §9 / §10
    (линейные правила, подогнанные под фактические заказы игры «Скудерия»).
    """
    from supply_lab.lpr_fitting import run_full_fitting
    from supply_lab.lpr_policies import build_policies, default_echelon_configs

    bundle = run_full_fitting(xlsx)
    rules = bundle.exhaust_best_df[
        ["Звено", "echelon", "Лучшая формула", "Задержка", "§10 MAE"]
    ].copy()

    cost_rows = []
    detail_rows = []
    fact_total = bundle.fact_replay.metrics["total_cost"]

    for ptype in policy_types:
        policies = build_policies(default_echelon_configs(ptype), bundle)
        for bm in benchmarks:
            costs = []
            for d in demand_bank[bm.key]:
                res = sim.simulate_multi(d, policies, ptype)
                costs.append(res.metrics["total_cost"])
            mean_cost = statistics.mean(costs)
            cost_rows.append({
                "policy": ptype,
                "demand_key": bm.key,
                "demand_label": bm.label,
                "mean_cost": mean_cost,
            })
            if len(demand_bank[bm.key]) == 1:
                res = sim.simulate_multi(demand_bank[bm.key][0], policies, ptype)
                row = {
                    "policy": ptype,
                    "demand_label": bm.label,
                    "total": res.metrics["total_cost"],
                    "fact_replay_total": fact_total if bm.key == "actual" else None,
                }
                for e in sim.ECHELON_NAMES:
                    row[ECHELON_LABELS[e]] = res.metrics["echelons"][e]["total_cost"]
                detail_rows.append(row)

    return rules, pd.DataFrame(cost_rows), pd.DataFrame(detail_rows)


STRATEGY_DISPLAY_NAMES = {
    "pass_through": "Pass-through",
    "catalog_best": "Лучший перебор",
    "opt_linear": "Опт. линейная",
    "lpr_10": "ЛПР §10 (модель)",
    "fact_replay": "Факт игры (replay)",
}


def assemble_strategy_cost_comparison(
    benchmarks: Sequence[DemandBenchmark],
    baseline_df: pd.DataFrame,
    best_df: pd.DataFrame,
    opt_df: pd.DataFrame,
    lpr_costs: pd.DataFrame,
    fact_replay_cost: Optional[float] = None,
) -> pd.DataFrame:
    """Сводная таблица затрат: экспериментальные стратегии vs модель реальных ЛПР (§10)."""
    pt = baseline_df.set_index("demand_key")["pass_through"]
    best = best_df.set_index("demand_key")["min_cost"]
    opt = opt_df.set_index("demand_key")["mean_cost"]
    lpr10 = (
        lpr_costs[lpr_costs.policy == "fitted_10"]
        .set_index("demand_key")["mean_cost"]
    )

    rows = []
    for bm in benchmarks:
        row = {
            "demand_key": bm.key,
            "demand_label": bm.label,
            "pass_through": float(pt[bm.key]),
            "catalog_best": float(best[bm.key]),
            "opt_linear": float(opt[bm.key]),
            "lpr_10": float(lpr10[bm.key]),
            "fact_replay": float(fact_replay_cost) if bm.key == "actual" and fact_replay_cost else None,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_to_long(comparison: pd.DataFrame) -> pd.DataFrame:
    """Длинный формат для графиков."""
    id_cols = ["demand_key", "demand_label"]
    value_cols = [c for c in comparison.columns if c not in id_cols]
    long = comparison.melt(
        id_vars=id_cols,
        value_vars=value_cols,
        var_name="strategy",
        value_name="cost",
    )
    long["strategy_label"] = long["strategy"].map(STRATEGY_DISPLAY_NAMES)
    return long.dropna(subset=["cost"])


def plot_strategy_cost_bars(
    comparison: pd.DataFrame,
    strategies: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (12, 5.5),
    highlight: str = "lpr_10",
):
    """Grouped bar chart: затраты по типам спроса."""
    import matplotlib.pyplot as plt

    strategies = list(strategies or [
        "pass_through", "catalog_best", "opt_linear", "lpr_10", "fact_replay",
    ])
    labels = [STRATEGY_DISPLAY_NAMES[s] for s in strategies]
    x = np.arange(len(comparison))
    n = len(strategies)
    w = 0.8 / n
    colors = {
        "pass_through": "#aec7e8",
        "catalog_best": "#98df8a",
        "opt_linear": "#2ca02c",
        "lpr_10": "#d62728",
        "fact_replay": "#9467bd",
    }

    fig, ax = plt.subplots(figsize=figsize)
    for i, s in enumerate(strategies):
        vals = comparison[s].values
        mask = ~pd.isna(vals)
        ax.bar(
            x[mask] + (i - (n - 1) / 2) * w,
            vals[mask],
            width=w,
            label=labels[i],
            color=colors.get(s, "#888"),
            edgecolor="white",
            linewidth=0.5,
            zorder=3 if s == highlight else 2,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(comparison["demand_label"], rotation=28, ha="right")
    ax.set_ylabel("Затраты цепи за 52 нед., руб.")
    ax.set_title("Сравнение стратегий vs модель поведения ЛПР (§10)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig, ax


def plot_strategy_cost_lines(
    comparison: pd.DataFrame,
    strategies: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (11, 5),
    highlight: str = "lpr_10",
):
    """Линейный график затрат по сценариям спроса."""
    import matplotlib.pyplot as plt

    strategies = list(strategies or [
        "pass_through", "catalog_best", "opt_linear", "lpr_10",
    ])
    x = np.arange(len(comparison))
    styles = {
        "pass_through": ("o-", "#1f77b4"),
        "catalog_best": ("s-", "#ff7f0e"),
        "opt_linear": ("^-", "#2ca02c"),
        "lpr_10": ("D-", "#d62728"),
        "fact_replay": ("*-", "#9467bd"),
    }

    fig, ax = plt.subplots(figsize=figsize)
    for s in strategies:
        if s not in comparison.columns:
            continue
        y = comparison[s].values.astype(float)
        mask = ~np.isnan(y)
        fmt, color = styles.get(s, ("o-", "#333"))
        lw = 2.5 if s == highlight else 1.5
        ax.plot(
            x[mask], y[mask], fmt,
            color=color, label=STRATEGY_DISPLAY_NAMES[s],
            lw=lw, ms=6 if s == highlight else 4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(comparison["demand_label"], rotation=28, ha="right")
    ax.set_ylabel("Затраты цепи, руб.")
    ax.set_title("Профиль затрат по типам спроса")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig, ax


def plot_echelon_cost_stacked(
    detail_df: pd.DataFrame,
    policy: str = "fitted_10",
    demand_labels: Optional[Sequence[str]] = None,
    compare_fact: bool = True,
    figsize: Tuple[float, float] = (11, 5),
):
    """Stacked bar: вклад звеньев (§10) + маркер факта игры на «Факт Excel»."""
    import matplotlib.pyplot as plt

    echelon_cols = list(ECHELON_LABELS.values())
    sub = detail_df[detail_df.policy == policy].copy()
    if demand_labels:
        sub = sub[sub.demand_label.isin(demand_labels)]
    sub = sub.set_index("demand_label")

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(sub))
    bottom = np.zeros(len(sub))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for col, color in zip(echelon_cols, colors):
        vals = sub[col].values
        ax.bar(x, vals, bottom=bottom, label=col, color=color, width=0.55)
        bottom = bottom + vals

    if compare_fact and "fact_replay_total" in sub.columns:
        fact_val = sub["fact_replay_total"].dropna()
        if not fact_val.empty:
            idx = list(sub.index).index(fact_val.index[0])
            ax.plot(idx, fact_val.iloc[0], "k*", ms=16, label="Факт игры (всего)", zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(sub.index, rotation=25, ha="right")
    ax.set_ylabel("Затраты, руб.")
    ax.set_title(f"Разбивка по звеньям — {STRATEGY_DISPLAY_NAMES.get('lpr_10', policy)}")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    plt.tight_layout()
    return fig, ax


def plot_lpr_vs_others_ratio(comparison: pd.DataFrame, figsize: Tuple[float, float] = (10, 4)):
    """Во сколько раз §10 дороже pass-through и оптимальной стратегии."""
    import matplotlib.pyplot as plt

    df = comparison.copy()
    df["§10 / PT"] = df["lpr_10"] / df["pass_through"]
    df["§10 / опт."] = df["lpr_10"] / df["opt_linear"]

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(df))
    w = 0.35
    ax.bar(x - w / 2, df["§10 / PT"], width=w, label="§10 ÷ Pass-through", color="#d62728", alpha=0.85)
    ax.bar(x + w / 2, df["§10 / опт."], width=w, label="§10 ÷ Опт. линейная", color="#ff9896", alpha=0.85)
    ax.axhline(1, color="#333", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["demand_label"], rotation=28, ha="right")
    ax.set_ylabel("Кратность затрат")
    ax.set_title("Насколько модель ЛПР (§10) дороже рациональных стратегий")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig, ax


# --- Понедельные ряды ---

WEEKLY_STRATEGY_STYLES = {
    "Pass-through": ("#1f77b4", "-"),
    "Лучший перебор": ("#ff7f0e", "-"),
    "Опт. линейная": ("#2ca02c", "-"),
    "ЛПР §10 (модель)": ("#d62728", "-"),
    "Факт игры (replay)": ("#9467bd", "--"),
}


def _shade_phases(ax, ymax: Optional[float] = None) -> None:
    from supply_lab.constants import PHASES
    if ymax is None:
        ymax = ax.get_ylim()[1]
    for w0, w1, _label, color in PHASES:
        ax.axvspan(w0 - 0.5, w1 + 0.5, color=color, alpha=0.25, lw=0)


def simulation_to_weekly_tables(
    result: sim.SimulationResult,
    strategy_label: str,
    demand_label: str = "",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Понедельные заказы и затраты в длинном формате."""
    order_rows = []
    cost_rows = []
    chain_cum = 0.0
    for rec in result.weeks:
        chain_week = sum(rec.costs[e] for e in sim.ECHELON_NAMES)
        chain_cum += chain_week
        for e in sim.ECHELON_NAMES:
            order_rows.append({
                "week": rec.week,
                "demand_label": demand_label,
                "strategy": strategy_label,
                "echelon": e,
                "echelon_label": ECHELON_LABELS[e],
                "order": rec.orders[e],
                "demand": rec.demand,
                "inventory": rec.inventories[e],
                "backlog": rec.backlogs[e],
            })
            cost_rows.append({
                "week": rec.week,
                "demand_label": demand_label,
                "strategy": strategy_label,
                "echelon": e,
                "echelon_label": ECHELON_LABELS[e],
                "week_cost": rec.costs[e],
                "cumulative_cost": rec.cumulative_costs[e],
                "chain_week_cost": chain_week,
                "chain_cumulative_cost": chain_cum,
            })
    return pd.DataFrame(order_rows), pd.DataFrame(cost_rows)


def run_strategy_weekly(
    demand: Sequence[float],
    echelon_configs: Dict[str, dict],
    strategy_label: str,
    demand_label: str = "",
    fitting_bundle=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    policies = build_policies(echelon_configs, fitting_bundle)
    result = sim.simulate_multi(list(demand), policies, strategy_label)
    return simulation_to_weekly_tables(result, strategy_label, demand_label)


def catalog_row_to_echelon_configs(row: pd.Series) -> Dict[str, dict]:
    selection = {
        e: row[f"var_{e}"]
        for e in sim.ECHELON_NAMES
        if f"var_{e}" in row.index and pd.notna(row[f"var_{e}"])
    }
    return build_echelon_configs(selection)


def opt_row_to_echelon_configs(row: pd.Series) -> Dict[str, dict]:
    configs: Dict[str, dict] = {}
    for e in sim.ECHELON_NAMES:
        coefs = [float(row[f"{e}_α"]), float(row[f"{e}_β"]), float(row[f"{e}_δ"]), float(row[f"{e}_γ"])]
        configs[e] = {
            "type": "custom_linear",
            "features": LINEAR_FEATURES,
            "coefs": coefs,
            "delay": 0,
        }
    return configs


def default_echelon_configs_from_fitted(policy_type: str) -> Dict[str, dict]:
    from supply_lab.lpr_policies import default_echelon_configs
    return default_echelon_configs(policy_type)


def build_weekly_panel_for_benchmark(
    benchmark: DemandBenchmark,
    demand: Sequence[float],
    best_strategy_key: str,
    cost_matrix: pd.DataFrame,
    opt_row: pd.Series,
    fitting_bundle,
    xlsx: Optional[Path] = None,
    include_fact_replay: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Прогон всех стратегий сравнения на одном ряде спроса → понедельные таблицы."""
    label = benchmark.label
    specs: List[Tuple[str, Dict[str, dict]]] = [
        (STRATEGY_DISPLAY_NAMES["pass_through"], pass_through_configs()),
        (STRATEGY_DISPLAY_NAMES["catalog_best"], catalog_row_to_echelon_configs(cost_matrix.loc[best_strategy_key])),
        (STRATEGY_DISPLAY_NAMES["opt_linear"], opt_row_to_echelon_configs(opt_row)),
        (STRATEGY_DISPLAY_NAMES["lpr_10"], default_echelon_configs_from_fitted("fitted_10")),
    ]

    if include_fact_replay and benchmark.key == "actual" and xlsx is not None and Path(xlsx).exists():
        specs.append((STRATEGY_DISPLAY_NAMES["fact_replay"], {"_replay": True}))

    all_orders = []
    all_costs = []
    for strat_label, cfg in specs:
        if cfg.get("_replay"):
            actual_orders = sim.load_actual_orders_from_xlsx(Path(xlsx))
            result = sim.simulate(
                list(demand),
                sim.policy_replay_actual,
                scenario="fact_replay",
                params={"actual_orders": actual_orders},
            )
            o, c = simulation_to_weekly_tables(result, strat_label, label)
        else:
            o, c = run_strategy_weekly(demand, cfg, strat_label, label, fitting_bundle)
        all_orders.append(o)
        all_costs.append(c)

    return pd.concat(all_orders, ignore_index=True), pd.concat(all_costs, ignore_index=True)


def build_all_weekly_panels(
    benchmarks: Sequence[DemandBenchmark],
    demand_bank: Dict[str, List[List[float]]],
    best_df: pd.DataFrame,
    cost_matrix: pd.DataFrame,
    opt_df: pd.DataFrame,
    fitting_bundle,
    xlsx: Optional[Path] = None,
    benchmark_keys: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Собрать понедельные данные по выбранным бенчмаркам."""
    keys = benchmark_keys or [b.key for b in benchmarks]
    best_map = best_df.set_index("demand_key")
    opt_map = opt_df.set_index("demand_key")
    order_parts, cost_parts = [], []
    for bm in benchmarks:
        if bm.key not in keys:
            continue
        demand = demand_bank[bm.key][0]
        o, c = build_weekly_panel_for_benchmark(
            bm,
            demand,
            best_map.loc[bm.key, "best_strategy_key"],
            cost_matrix,
            opt_map.loc[bm.key],
            fitting_bundle,
            xlsx=xlsx,
            include_fact_replay=True,
        )
        order_parts.append(o)
        cost_parts.append(c)
    return pd.concat(order_parts, ignore_index=True), pd.concat(cost_parts, ignore_index=True)


def plot_weekly_orders_by_echelon(
    orders_df: pd.DataFrame,
    demand_label: str,
    strategies: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (12, 9),
):
    """4 панели: понедельный заказ каждого звена, несколько стратегий."""
    import matplotlib.pyplot as plt

    sub = orders_df[orders_df.demand_label == demand_label]
    strategies = list(strategies or sub.strategy.unique())
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)
    for ax, e in zip(axes.flatten(), sim.ECHELON_NAMES):
        for strat in strategies:
            s = sub[(sub.echelon == e) & (sub.strategy == strat)].sort_values("week")
            if s.empty:
                continue
            color, ls = WEEKLY_STRATEGY_STYLES.get(strat, ("#333", "-"))
            ax.plot(s.week, s.order, ls, color=color, label=strat, lw=2 if "§10" in strat else 1.4)
        if e == "retail":
            d = sub[sub.echelon == e].drop_duplicates("week").sort_values("week")
            ax.plot(d.week, d.demand, "k--", lw=1.2, alpha=0.7, label="Спрос")
        _shade_phases(ax)
        ax.set_title(ECHELON_LABELS[e])
        ax.set_ylabel("Заказ, ед.")
        ax.grid(alpha=0.3)
    axes[1, 0].set_xlabel("Неделя")
    axes[1, 1].set_xlabel("Неделя")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Понедельные заказы — {demand_label}", y=1.06)
    plt.tight_layout()
    return fig, axes


def plot_weekly_chain_costs(
    costs_df: pd.DataFrame,
    demand_label: str,
    strategies: Optional[Sequence[str]] = None,
    figsize: Tuple[float, float] = (12, 4.5),
):
    """Недельные и накопленные затраты всей цепи."""
    import matplotlib.pyplot as plt

    sub = costs_df[costs_df.demand_label == demand_label]
    strategies = list(strategies or sub.strategy.unique())
    weekly = (
        sub.groupby(["week", "strategy"], as_index=False)
        .agg(chain_week_cost=("chain_week_cost", "first"), chain_cumulative_cost=("chain_cumulative_cost", "first"))
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=False)
    for strat in strategies:
        s = weekly[weekly.strategy == strat].sort_values("week")
        color, ls = WEEKLY_STRATEGY_STYLES.get(strat, ("#333", "-"))
        ax1.plot(s.week, s.chain_week_cost, ls, color=color, label=strat, lw=2 if "§10" in strat else 1.4)
        ax2.plot(s.week, s.chain_cumulative_cost, ls, color=color, label=strat, lw=2 if "§10" in strat else 1.4)
    for ax in (ax1, ax2):
        _shade_phases(ax)
        ax.set_xlabel("Неделя")
        ax.grid(alpha=0.3)
    ax1.set_ylabel("Затраты за неделю, руб.")
    ax2.set_ylabel("Накопленные затраты, руб.")
    ax1.set_title("Понедельные затраты цепи")
    ax2.set_title("Накопленные затраты цепи")
    ax1.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Затраты цепи — {demand_label}", y=1.02)
    plt.tight_layout()
    return fig, (ax1, ax2)


def plot_weekly_echelon_costs(
    costs_df: pd.DataFrame,
    demand_label: str,
    strategy: str,
    cumulative: bool = False,
    figsize: Tuple[float, float] = (12, 8),
):
    """Затраты по звеньям для одной стратегии (понедельные или накопленные)."""
    import matplotlib.pyplot as plt

    sub = costs_df[(costs_df.demand_label == demand_label) & (costs_df.strategy == strategy)]
    ycol = "cumulative_cost" if cumulative else "week_cost"
    ylabel = "Накопленные затраты, руб." if cumulative else "Затраты за неделю, руб."
    title_suffix = "Накопленные" if cumulative else "Понедельные"
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for ax, e, color in zip(axes.flatten(), sim.ECHELON_NAMES, colors):
        s = sub[sub.echelon == e].sort_values("week")
        ax.fill_between(s.week, 0, s[ycol], alpha=0.25, color=color)
        ax.plot(s.week, s[ycol], color=color, lw=2)
        _shade_phases(ax)
        ax.set_title(ECHELON_LABELS[e])
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[1, 0].set_xlabel("Неделя")
    axes[1, 1].set_xlabel("Неделя")
    fig.suptitle(f"{title_suffix} затраты по звеньям — {strategy} / {demand_label}")
    plt.tight_layout()
    return fig, axes


def plot_weekly_echelon_costs_compare(
    costs_df: pd.DataFrame,
    demand_label: str,
    strategies: Optional[Sequence[str]] = None,
    cumulative: bool = False,
    figsize: Tuple[float, float] = (12, 8),
):
    """Понедельные (или накопл.) затраты: несколько стратегий на одном графике, 4 звена."""
    import matplotlib.pyplot as plt

    sub = costs_df[costs_df.demand_label == demand_label]
    if sub.empty:
        raise ValueError(f"Нет данных для спроса: {demand_label!r}")
    strategies = list(strategies or sorted(sub.strategy.unique()))
    ycol = "cumulative_cost" if cumulative else "week_cost"
    ylabel = "Накопленные затраты, руб." if cumulative else "Затраты за неделю, руб."
    title_suffix = "Накопленные" if cumulative else "Понедельные"

    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True)
    for ax, e in zip(axes.flatten(), sim.ECHELON_NAMES):
        for strat in strategies:
            s = sub[(sub.echelon == e) & (sub.strategy == strat)].sort_values("week")
            if s.empty:
                continue
            color, ls = WEEKLY_STRATEGY_STYLES.get(strat, ("#333333", "-"))
            ax.plot(
                s.week, s[ycol], ls, color=color, label=strat,
                lw=2.2 if "§10" in strat else 1.5,
                alpha=0.95 if "§10" in strat else 0.85,
            )
        _shade_phases(ax)
        ax.set_title(ECHELON_LABELS[e])
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")

    axes[1, 0].set_xlabel("Неделя")
    axes[1, 1].set_xlabel("Неделя")
    fig.suptitle(f"{title_suffix} затраты по звеньям — сравнение стратегий / {demand_label}", y=1.02)
    plt.tight_layout()
    return fig, axes


def plot_weekly_orders_vs_costs_summary(
    orders_df: pd.DataFrame,
    costs_df: pd.DataFrame,
    demand_label: str,
    strategy: str = "ЛПР §10 (модель)",
    figsize: Tuple[float, float] = (12, 5),
):
    """Сводка: заказы завода и дистрибьютора + накопленные затраты цепи."""
    import matplotlib.pyplot as plt

    o = orders_df[(orders_df.demand_label == demand_label) & (orders_df.strategy == strategy)]
    c = costs_df[(costs_df.demand_label == demand_label) & (costs_df.strategy == strategy)]
    chain = c.drop_duplicates("week").sort_values("week")
    fig, ax1 = plt.subplots(figsize=figsize)
    ax2 = ax1.twinx()
    for e, color in [("distributor", "#2ca02c"), ("factory", "#d62728")]:
        s = o[o.echelon == e].sort_values("week")
        ax1.plot(s.week, s.order, "-o", ms=3, color=color, label=f"Заказ {ECHELON_LABELS[e]}", lw=1.8)
    ax2.plot(chain.week, chain.chain_cumulative_cost, "k--", lw=2, label="Затраты цепи (накопл.)")
    _shade_phases(ax1)
    ax1.set_xlabel("Неделя")
    ax1.set_ylabel("Заказ, ед.")
    ax2.set_ylabel("Накопл. затраты, руб.")
    ax1.set_title(f"{strategy} — заказы upstream и затраты ({demand_label})")
    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lab1 + lab2, loc="upper left", fontsize=8)
    ax1.grid(alpha=0.3)
    plt.tight_layout()
    return fig, (ax1, ax2)


def _weekly_subset(
    orders_df: pd.DataFrame,
    costs_df: pd.DataFrame,
    demand_label: str,
    strategy: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    o = orders_df[
        (orders_df.demand_label == demand_label) & (orders_df.strategy == strategy)
    ].copy()
    c = costs_df[
        (costs_df.demand_label == demand_label) & (costs_df.strategy == strategy)
    ].copy()
    if o.empty or c.empty:
        raise ValueError(f"Нет данных: {demand_label!r} / {strategy!r}")
    return o, c


def weekly_echelon_totals(costs_df: pd.DataFrame, demand_label: str, strategy: str) -> pd.Series:
    """Итоговые затраты по звеньям за 52 нед. (как в анализ_цепи_поставок)."""
    c = costs_df[
        (costs_df.demand_label == demand_label) & (costs_df.strategy == strategy)
    ]
    totals = c.groupby("echelon")["week_cost"].sum()
    totals.index = [ECHELON_LABELS[e] for e in totals.index]
    return totals


def plot_fact_style_inventory_costs(
    orders_df: pd.DataFrame,
    costs_df: pd.DataFrame,
    demand_label: str,
    strategy: str,
    figsize: Tuple[float, float] = (12, 8),
    print_totals: bool = False,
):
    """
    Два графика как в анализ_цепи_поставок.ipynb:
    сверху — запасы по звеньям, снизу — накопленные затраты по звеньям.
    """
    import matplotlib.pyplot as plt
    from supply_lab.constants import ECHELONS

    o, c = _weekly_subset(orders_df, costs_df, demand_label, strategy)
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)

    for col, label, color in ECHELONS[1:]:
        s = o[o.echelon == col].sort_values("week")
        axes[0].plot(s.week, s.inventory, label=label, color=color, lw=1.5)
        sc = c[c.echelon == col].sort_values("week")
        axes[1].plot(sc.week, sc.cumulative_cost, label=label, color=color, lw=1.5)

    _shade_phases(axes[0])
    axes[0].set_ylabel("Запас (ед.)")
    axes[0].set_title(f"Запасы на складах — {strategy}")
    axes[0].legend(loc="upper left")

    _shade_phases(axes[1])
    axes[1].set_xlabel("Неделя")
    axes[1].set_ylabel("Накопленные затраты (руб.)")
    axes[1].set_title(f"Затраты по звеньям — {strategy}")
    axes[1].legend(loc="upper left")

    fig.suptitle(demand_label, y=1.01, fontsize=11)
    plt.tight_layout()

    totals = weekly_echelon_totals(costs_df, demand_label, strategy)
    if print_totals:
        print(f"Итого за 52 нед., руб. ({strategy}):")
        print(totals.to_string())
        print(f"Цепь: {totals.sum():,.0f}")

    return fig, axes, totals


def plot_fact_style_orders_costs(
    orders_df: pd.DataFrame,
    costs_df: pd.DataFrame,
    demand_label: str,
    strategy: str,
    figsize: Tuple[float, float] = (12, 8),
    print_totals: bool = False,
):
    """
    Аналог fact-style: сверху — заказы по звеньям, снизу — накопленные затраты.
    На ритейле дополнительно пунктиром — спрос потребителя.
    """
    import matplotlib.pyplot as plt
    from supply_lab.constants import ECHELONS

    o, c = _weekly_subset(orders_df, costs_df, demand_label, strategy)
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)

    for col, label, color in ECHELONS[1:]:
        s = o[o.echelon == col].sort_values("week")
        axes[0].plot(s.week, s.order, label=label, color=color, lw=1.5)
        if col == "retail":
            axes[0].plot(s.week, s.demand, "k--", lw=1.2, alpha=0.65, label="Спрос")
        sc = c[c.echelon == col].sort_values("week")
        axes[1].plot(sc.week, sc.cumulative_cost, label=label, color=color, lw=1.5)

    _shade_phases(axes[0])
    axes[0].set_ylabel("Заказ (ед.)")
    axes[0].set_title(f"Заказы по звеньям — {strategy}")
    axes[0].legend(loc="upper left", fontsize=9)

    _shade_phases(axes[1])
    axes[1].set_xlabel("Неделя")
    axes[1].set_ylabel("Накопленные затраты (руб.)")
    axes[1].set_title(f"Затраты по звеньям — {strategy}")
    axes[1].legend(loc="upper left")

    fig.suptitle(demand_label, y=1.01, fontsize=11)
    plt.tight_layout()

    totals = weekly_echelon_totals(costs_df, demand_label, strategy)
    if print_totals:
        print(f"Итого за 52 нед., руб. ({strategy}):")
        print(totals.to_string())
        print(f"Цепь: {totals.sum():,.0f}")

    return fig, axes, totals

