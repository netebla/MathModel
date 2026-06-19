"""Метрики и эксперименты устойчивости цепи и отдельных ЛПР."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import sim
from supply_lab.demand_builder import DemandConfig, build_demand


@dataclass
class EchelonStability:
    echelon: str
    label: str
    whip_vs_demand: float
    whip_vs_incoming: float
    stability_coef: float  # 1 / whip_vs_demand (как в Excel)
    local_stability: float  # 1 / whip_vs_incoming
    cv_orders: float
    max_backlog: float
    max_inventory: float
    recovery_weeks: Optional[int]
    order_mae_vs_pass_through: float


@dataclass
class SystemStability:
    scenario: str
    total_cost: float
    chain_stability: float
    bottleneck_echelon: str
    min_echelon_stability: float
    mean_recovery_weeks: float
    echelons: List[EchelonStability]


def _cv(series: Sequence[float]) -> float:
    s = list(series)
    if len(s) < 2:
        return 0.0
    m = statistics.mean(s)
    if m == 0:
        return 0.0
    return statistics.pstdev(s) / m


def _recovery_weeks(
    weeks: Sequence[int],
    backlog: Sequence[float],
    shock_week: int = 5,
    threshold: float = 1.0,
) -> Optional[int]:
    """Недель после скачка спроса до backlog < threshold (None если не восстановился)."""
    after = [(w, b) for w, b in zip(weeks, backlog) if w > shock_week]
    for w, b in after:
        if b <= threshold:
            return w - shock_week
    return None


def compute_echelon_stability(
    result: sim.SimulationResult,
    echelon: str,
    shock_week: int = 5,
) -> EchelonStability:
    demand = [r.demand for r in result.weeks]
    orders = [r.orders[echelon] for r in result.weeks]
    backlogs = [r.backlogs[echelon] for r in result.weeks]
    weeks = [r.week for r in result.weeks]

    var_d = statistics.pvariance(demand) if len(demand) > 1 else 0.0
    var_o = statistics.pvariance(orders) if len(orders) > 1 else 0.0
    whip_d = var_o / var_d if var_d > 0 else float("inf")

    incoming = []
    for r in result.weeks:
        if echelon == "retail":
            incoming.append(r.demand)
        else:
            downstream = {"wholesaler": "retail", "distributor": "wholesaler", "factory": "distributor"}[echelon]
            incoming.append(r.orders[downstream])
    var_in = statistics.pvariance(incoming) if len(incoming) > 1 else 0.0
    whip_in = var_o / var_in if var_in > 0 else float("inf")

    pt_orders = [max(0.0, inc) for inc in incoming]
    mae_pt = statistics.mean(abs(a - b) for a, b in zip(orders, pt_orders))

    whip_d_finite = whip_d if np.isfinite(whip_d) else 1e6
    whip_in_finite = whip_in if np.isfinite(whip_in) else 1e6

    return EchelonStability(
        echelon=echelon,
        label=sim.ECHELON_LABELS[echelon],
        whip_vs_demand=whip_d_finite,
        whip_vs_incoming=whip_in_finite,
        stability_coef=1.0 / whip_d_finite,
        local_stability=1.0 / whip_in_finite,
        cv_orders=_cv(orders),
        max_backlog=max(backlogs),
        max_inventory=max(r.inventories[echelon] for r in result.weeks),
        recovery_weeks=_recovery_weeks(weeks, backlogs, shock_week),
        order_mae_vs_pass_through=mae_pt,
    )


def compute_system_stability(
    result: sim.SimulationResult,
    scenario: str = "",
    shock_week: int = 5,
) -> SystemStability:
    echelons = [compute_echelon_stability(result, e, shock_week) for e in sim.ECHELON_NAMES]
    coefs = [e.stability_coef for e in echelons if e.stability_coef > 0]
    chain_stability = statistics.harmonic_mean(coefs) if coefs else 0.0
    bottleneck = min(echelons, key=lambda e: e.stability_coef)
    recoveries = [e.recovery_weeks for e in echelons if e.recovery_weeks is not None]
    mean_rec = statistics.mean(recoveries) if recoveries else float("nan")

    return SystemStability(
        scenario=scenario or result.scenario,
        total_cost=result.metrics["total_cost"],
        chain_stability=chain_stability,
        bottleneck_echelon=bottleneck.label,
        min_echelon_stability=bottleneck.stability_coef,
        mean_recovery_weeks=mean_rec,
        echelons=echelons,
    )


def stability_to_dataframe(sys_stab: SystemStability) -> pd.DataFrame:
    rows = []
    for e in sys_stab.echelons:
        rows.append({
            "Звено": e.label,
            "echelon": e.echelon,
            "Индекс хлыста": round(e.whip_vs_demand, 2),
            "Коэфф. устойчивости": round(e.stability_coef, 6),
            "Локал. устойчивость": round(e.local_stability, 4),
            "CV заказов": round(e.cv_orders, 3),
            "Max дефицит": e.max_backlog,
            "Max запас": e.max_inventory,
            "Восстановление, нед.": e.recovery_weeks if e.recovery_weeks is not None else "—",
            "MAE vs pass-through": round(e.order_mae_vs_pass_through, 2),
        })
    return pd.DataFrame(rows)


def load_excel_stability_benchmark(whip_df: pd.DataFrame) -> pd.DataFrame:
    """Бенчмарк из листа «Статистика игры» (колонка коэфф. устойчивости)."""
    if whip_df is None or whip_df.empty:
        return pd.DataFrame()
    out = whip_df.copy()
    if "whip_index" in out.columns:
        out["Коэфф. устойчивости (Excel)"] = 1.0 / out["whip_index"].replace(0, np.nan)
    return out


def run_stability_experiments(
    xlsx=None,
    shock_week: int = 5,
) -> pd.DataFrame:
    """
    Сравнение устойчивости в разных условиях:
    факт, pass-through, fitted_10, без скачка спроса, info_delay.
    """
    from supply_lab.lpr_fitting import run_full_fitting
    from supply_lab.lpr_policies import build_policies, default_echelon_configs

    path = xlsx or sim.DEFAULT_XLSX
    rows = []

    def add(result: sim.SimulationResult, label: str):
        s = compute_system_stability(result, label, shock_week)
        rows.append({
            "Условие": label,
            "Затраты цепи": round(s.total_cost, 0),
            "Устойчивость цепи": round(s.chain_stability, 6),
            "Узкое звено": s.bottleneck_echelon,
            "Min коэфф.": round(s.min_echelon_stability, 6),
            "Ср. восстановление, нед.": round(s.mean_recovery_weeks, 1)
            if np.isfinite(s.mean_recovery_weeks) else "—",
            "Хлыст завод": round(result.metrics["echelons"]["factory"]["whip_index"], 1),
        })

    if Path(path).exists():
        add(sim.make_fact_replay_scenario(path), "Факт (replay)")

    bundle = run_full_fitting(path) if Path(path).exists() else None

    demand_game = build_demand(DemandConfig(preset="game_default"))
    add(sim.simulate(demand_game, sim.policy_pass_through, "pass_through"), "Pass-through")

    if bundle:
        policies = build_policies(default_echelon_configs("fitted_10"), bundle)
        add(sim.simulate_multi(demand_game, policies, "fitted_10"), "ЛПР §10 (факт. правила)")

    demand_no_jump = build_demand(DemandConfig(preset="no_jump"))
    add(sim.simulate(demand_no_jump, sim.policy_pass_through, "PT без скачка"), "PT + спрос без скачка")

    for delay in (0, 2, 4):
        res = sim.simulate(
            demand_game,
            sim.policy_info_delay_pass_through,
            f"info_delay_{delay}",
            params={"info_delay": delay},
        )
        add(res, f"Pass-through + delay={delay}")

    return pd.DataFrame(rows)


def run_stability_under_custom_demand(
    demand: List[float],
    policies: Dict[str, sim.PolicyFn],
    label: str,
    shock_week: int = 5,
) -> SystemStability:
    result = sim.simulate_multi(demand, policies, scenario=label)
    return compute_system_stability(result, label, shock_week)
