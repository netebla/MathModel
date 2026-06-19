#!/usr/bin/env python3
"""
Имитационная модель цепи поставок (beer game) — команда «Скудерия».

Параметры: lead_time=2, хранение 1 руб./ед., дефицит 2 руб./ед.
Цепь: Потребитель → Ритейл → Оптовик → Дистрибьютор → Завод
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

try:
    import openpyxl
except ImportError:
    openpyxl = None

# ---------------------------------------------------------------------------
# Константы игры
# ---------------------------------------------------------------------------

LEAD_TIME = 2
HOLDING_COST = 1
BACKLOG_COST = 2
INITIAL_INVENTORY = 12
INITIAL_PIPELINE_ORDER = 4  # заказы в конвейере до старта (нед. -2 и -1)
WEEKS = 52

ECHELON_NAMES = ("retail", "wholesaler", "distributor", "factory")
ECHELON_LABELS = {
    "retail": "Ритейл",
    "wholesaler": "Оптовик",
    "distributor": "Дистрибьютор",
    "factory": "Завод",
}

DEFAULT_XLSX = Path(__file__).parent / "Скудерия - рабочая телица цепи поставок.xlsx"
OUTPUT_DIR = Path(__file__).parent / "sim_output"


# ---------------------------------------------------------------------------
# Структуры данных
# ---------------------------------------------------------------------------

@dataclass
class EchelonState:
    inventory: float = INITIAL_INVENTORY
    backlog: float = 0.0
    order_history: Dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for offset in range(-LEAD_TIME, 0):
            self.order_history[offset] = INITIAL_PIPELINE_ORDER


@dataclass
class WeekRecord:
    week: int
    demand: float
    orders: Dict[str, float]
    shipments: Dict[str, float]
    inventories: Dict[str, float]
    backlogs: Dict[str, float]
    costs: Dict[str, float]
    cumulative_costs: Dict[str, float]


@dataclass
class SimulationResult:
    scenario: str
    params: Dict
    weeks: List[WeekRecord]
    metrics: Dict


# ---------------------------------------------------------------------------
# Загрузка данных из Excel
# ---------------------------------------------------------------------------

def load_demand_from_xlsx(path: Path) -> List[float]:
    if openpyxl is None:
        raise RuntimeError("Установите openpyxl: pip install openpyxl")
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["ЗАКАЗЫ"]
    demand: List[float] = []
    for row in ws.iter_rows(min_row=3, values_only=True):
        week, d = row[0], row[1]
        if week is None or d is None:
            break
        if isinstance(week, (int, float)) and week > WEEKS:
            break
        demand.append(float(d))
    return demand[:WEEKS]


def load_actual_orders_from_xlsx(path: Path) -> Dict[str, List[float]]:
    if openpyxl is None:
        raise RuntimeError("Установите openpyxl: pip install openpyxl")
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["ЗАКАЗЫ"]
    orders = {name: [] for name in ECHELON_NAMES}
    col_map = {"retail": 2, "wholesaler": 3, "distributor": 4, "factory": 5}
    for row in ws.iter_rows(min_row=3, values_only=True):
        week = row[0]
        if week is None:
            break
        if isinstance(week, (int, float)) and week > WEEKS:
            break
        for name, col in col_map.items():
            val = row[col]
            orders[name].append(0.0 if val is None else float(val))
    for name in ECHELON_NAMES:
        orders[name] = orders[name][:WEEKS]
    return orders


def default_demand() -> List[float]:
    return [5.0, 5.0, 5.0, 5.0] + [9.0] * (WEEKS - 4)


def demand_no_jump() -> List[float]:
    return [5.0] * WEEKS


def demand_no_initial_bump() -> List[float]:
    return [4.0, 4.0, 4.0, 4.0] + [9.0] * (WEEKS - 4)


# ---------------------------------------------------------------------------
# Политики заказа
# ---------------------------------------------------------------------------

PolicyFn = Callable[
    [int, str, float, EchelonState, Dict[str, object]],
    float,
]


def policy_pass_through(
    week: int,
    echelon: str,
    incoming: float,
    state: EchelonState,
    ctx: Dict[str, object],
) -> float:
    return max(0.0, incoming)


def policy_deficit_aggressive(
    week: int,
    echelon: str,
    incoming: float,
    state: EchelonState,
    ctx: Dict[str, object],
) -> float:
    k = float(ctx.get("k", 1.0))
    return max(0.0, incoming + k * state.backlog)


def policy_moving_average(
    week: int,
    echelon: str,
    incoming: float,
    state: EchelonState,
    ctx: Dict[str, object],
) -> float:
    window = int(ctx.get("window", 3))
    history: List[float] = ctx.setdefault("incoming_history", {e: [] for e in ECHELON_NAMES})[echelon]
    history.append(incoming)
    tail = history[-window:]
    return max(0.0, sum(tail) / len(tail))


def policy_replay_actual(
    week: int,
    echelon: str,
    incoming: float,
    state: EchelonState,
    ctx: Dict[str, object],
) -> float:
    actual: Dict[str, List[float]] = ctx["actual_orders"]
    return actual[echelon][week - 1]


def policy_shared_demand(
    week: int,
    echelon: str,
    incoming: float,
    state: EchelonState,
    ctx: Dict[str, object],
) -> float:
    """Все звенья видят спрос потребителя и заказывают его уровень."""
    demand_series: List[float] = ctx["demand"]
    return max(0.0, demand_series[week - 1])


def _visible_demand(week: int, ctx: Dict[str, object]) -> float:
    demand_series: List[float] = ctx["demand"]
    delay = int(ctx.get("info_delay", 0))
    idx = max(0, week - 1 - delay)
    return demand_series[idx]


def policy_info_delay_pass_through(
    week: int,
    echelon: str,
    incoming: float,
    state: EchelonState,
    ctx: Dict[str, object],
) -> float:
    """
    Pass-through по входящему заказу, но если задан info_delay > 0,
    звено ориентируется на отложенный спрос (для верхних звеньев)
    вместо текущего входящего — моделирует запаздывание информации.
    """
    delay = int(ctx.get("info_delay", 0))
    if delay == 0:
        return max(0.0, incoming)
    # Верхние звенья не видят актуальный спрос → заказывают по устаревшему сигналу
    if echelon != "retail":
        stale = _visible_demand(week, ctx)
        return max(0.0, stale)
    return max(0.0, incoming)


# ---------------------------------------------------------------------------
# Ядро симуляции
# ---------------------------------------------------------------------------

def _resolve_policy(
    policy: Optional[PolicyFn],
    policies: Optional[Dict[str, PolicyFn]],
    echelon: str,
) -> PolicyFn:
    if policies is not None:
        return policies[echelon]
    if policy is not None:
        return policy
    raise ValueError("Either policy or policies must be provided")


def simulate_multi(
    demand: Sequence[float],
    policies: Dict[str, PolicyFn],
    scenario: str = "custom",
    params: Optional[Dict] = None,
    n_weeks: Optional[int] = None,
) -> SimulationResult:
    """Симуляция с отдельной политикой на каждое звено."""
    return _simulate_core(
        demand,
        policy=None,
        policies=policies,
        scenario=scenario,
        params=params,
        n_weeks=n_weeks,
    )


def simulate(
    demand: Sequence[float],
    policy: PolicyFn,
    scenario: str = "custom",
    params: Optional[Dict] = None,
    n_weeks: Optional[int] = None,
) -> SimulationResult:
    return _simulate_core(
        demand,
        policy=policy,
        policies=None,
        scenario=scenario,
        params=params,
        n_weeks=n_weeks,
    )


def _simulate_core(
    demand: Sequence[float],
    policy: Optional[PolicyFn],
    policies: Optional[Dict[str, PolicyFn]],
    scenario: str = "custom",
    params: Optional[Dict] = None,
    n_weeks: Optional[int] = None,
) -> SimulationResult:
    params = dict(params or {})
    params.setdefault("lead_time", LEAD_TIME)
    lead_time = int(params["lead_time"])
    holding = float(params.get("holding_cost", HOLDING_COST))
    backlog_cost = float(params.get("backlog_cost", BACKLOG_COST))
    horizon = n_weeks or len(demand)
    demand = list(demand[:horizon])
    if len(demand) < horizon:
        demand.extend([demand[-1]] * (horizon - len(demand)))

    states = {name: EchelonState() for name in ECHELON_NAMES}
    ctx: Dict[str, object] = {"demand": demand, **params}

    cumulative = {name: 0.0 for name in ECHELON_NAMES}
    records: List[WeekRecord] = []

    downstream_of = {
        "wholesaler": "retail",
        "distributor": "wholesaler",
        "factory": "distributor",
    }

    for week in range(1, horizon + 1):
        d = demand[week - 1]
        orders: Dict[str, float] = {}
        shipments: Dict[str, float] = {}
        inventories: Dict[str, float] = {}
        backlogs: Dict[str, float] = {}
        costs: Dict[str, float] = {}

        # --- Ритейл: спрос потребителя ---
        retail = states["retail"]
        retail_arrival = retail.order_history.get(week - lead_time, INITIAL_PIPELINE_ORDER)
        retail.inventory += retail_arrival

        retail_demand = d
        retail_ship = min(retail.inventory, retail.backlog + retail_demand)
        retail.inventory -= retail_ship
        retail.backlog = retail.backlog + retail_demand - retail_ship

        shipments["retail"] = retail_ship
        inventories["retail"] = retail.inventory
        backlogs["retail"] = retail.backlog
        costs["retail"] = retail.inventory * holding + retail.backlog * backlog_cost
        cumulative["retail"] += costs["retail"]

        retail_incoming = retail_demand
        retail_policy = _resolve_policy(policy, policies, "retail")
        retail_order = retail_policy(week, "retail", retail_incoming, retail, ctx)
        retail_order = max(0.0, round(retail_order))
        orders["retail"] = retail_order
        retail.order_history[week] = retail_order

        # --- Остальные звенья ---
        for echelon in ("wholesaler", "distributor", "factory"):
            st = states[echelon]
            downstream = downstream_of[echelon]
            ds = states[downstream]

            arrival = st.order_history.get(week - lead_time, INITIAL_PIPELINE_ORDER)
            st.inventory += arrival

            obligation = ds.order_history.get(week - lead_time, INITIAL_PIPELINE_ORDER)
            ship = min(st.inventory, st.backlog + obligation)
            st.inventory -= ship
            st.backlog = st.backlog + obligation - ship

            incoming = orders[downstream]

            echelon_policy = _resolve_policy(policy, policies, echelon)
            order = echelon_policy(week, echelon, incoming, st, ctx)
            order = max(0.0, round(order))
            orders[echelon] = order
            st.order_history[week] = order

            shipments[echelon] = ship
            inventories[echelon] = st.inventory
            backlogs[echelon] = st.backlog
            costs[echelon] = st.inventory * holding + st.backlog * backlog_cost
            cumulative[echelon] += costs[echelon]

        records.append(
            WeekRecord(
                week=week,
                demand=d,
                orders=orders.copy(),
                shipments=shipments.copy(),
                inventories=inventories.copy(),
                backlogs=backlogs.copy(),
                costs=costs.copy(),
                cumulative_costs=cumulative.copy(),
            )
        )

    metrics = compute_metrics(records, demand)
    return SimulationResult(scenario=scenario, params=params, weeks=records, metrics=metrics)


def compute_metrics(records: List[WeekRecord], demand: Sequence[float]) -> Dict:
    var_demand = statistics.pvariance(demand) if len(demand) > 1 else 0.0

    result: Dict = {
        "weeks": len(records),
        "var_demand": var_demand,
        "echelons": {},
        "total_cost": 0.0,
    }

    for name in ECHELON_NAMES:
        order_series = [r.orders[name] for r in records]
        var_orders = statistics.pvariance(order_series) if len(order_series) > 1 else 0.0
        whip = var_orders / var_demand if var_demand > 0 else float("inf")
        total_cost = records[-1].cumulative_costs[name]
        max_backlog = max(r.backlogs[name] for r in records)
        max_inventory = max(r.inventories[name] for r in records)
        max_order = max(r.orders[name] for r in records)

        result["echelons"][name] = {
            "label": ECHELON_LABELS[name],
            "var_orders": var_orders,
            "whip_index": whip,
            "total_cost": total_cost,
            "max_backlog": max_backlog,
            "max_inventory": max_inventory,
            "max_order": max_order,
        }
        result["total_cost"] += total_cost

    return result


def make_fact_replay_scenario(xlsx: Path) -> SimulationResult:
    demand = load_demand_from_xlsx(xlsx)
    actual_orders = load_actual_orders_from_xlsx(xlsx)
    return simulate(
        demand,
        policy_replay_actual,
        scenario="fact_replay",
        params={"actual_orders": actual_orders},
    )


# ---------------------------------------------------------------------------
# Сценарии
# ---------------------------------------------------------------------------

SCENARIOS: Dict[str, Dict] = {
    "pass_through": {
        "description": "Каждый заказывает ровно столько, сколько заказали ему (2.1.1)",
        "policy": policy_pass_through,
        "demand_fn": default_demand,
    },
    "pass_through_no_jump": {
        "description": "Pass-through без скачка спроса 5→9 (2.1.2)",
        "policy": policy_pass_through,
        "demand_fn": demand_no_jump,
    },
    "pass_through_no_initial_bump": {
        "description": "Pass-through без начального спроса 5 (старт с 4) (2.1.3)",
        "policy": policy_pass_through,
        "demand_fn": demand_no_initial_bump,
    },
    "shared_demand": {
        "description": "Все звенья видят спрос потребителя и заказывают его (H-B2)",
        "policy": policy_shared_demand,
        "demand_fn": default_demand,
    },
    "deficit_aggressive": {
        "description": "Заказ = входящий + k×дефицит (H-B4)",
        "policy": policy_deficit_aggressive,
        "demand_fn": default_demand,
        "params": {"k": 1.0},
    },
    "moving_average": {
        "description": "Сглаживание заказа MA (H-B7)",
        "policy": policy_moving_average,
        "demand_fn": default_demand,
        "params": {"window": 3},
    },
}


def run_monte_carlo(
    n_runs: int = 500,
    base_demand: float = 9.0,
    noise: float = 2.0,
    seed: int = 42,
) -> Dict:
    rng = random.Random(seed)
    totals = []
    whips = {name: [] for name in ECHELON_NAMES}
    max_backlogs = {name: [] for name in ECHELON_NAMES}

    for _ in range(n_runs):
        demand = []
        for w in range(1, WEEKS + 1):
            if w <= 4:
                demand.append(5.0)
            else:
                demand.append(max(1.0, round(base_demand + rng.gauss(0, noise))))

        res = simulate(demand, policy_pass_through, scenario="monte_carlo", params={"run_noise": noise})
        totals.append(res.metrics["total_cost"])
        for name in ECHELON_NAMES:
            whips[name].append(res.metrics["echelons"][name]["whip_index"])
            max_backlogs[name].append(res.metrics["echelons"][name]["max_backlog"])

    return {
        "n_runs": n_runs,
        "demand": f"нед.1-4: 5, нед.5+: N({base_demand}, {noise}²)",
        "total_cost_mean": statistics.mean(totals),
        "total_cost_stdev": statistics.stdev(totals) if len(totals) > 1 else 0,
        "total_cost_min": min(totals),
        "total_cost_max": max(totals),
        "whip_mean": {name: statistics.mean(whips[name]) for name in ECHELON_NAMES},
        "max_backlog_mean": {name: statistics.mean(max_backlogs[name]) for name in ECHELON_NAMES},
    }


def run_info_delay_sweep(delays: Sequence[int] = (0, 1, 2, 3, 4)) -> List[Dict]:
    results = []
    demand = default_demand()
    for delay in delays:
        res = simulate(
            demand,
            policy_info_delay_pass_through,
            scenario=f"info_delay_{delay}",
            params={"info_delay": delay},
        )
        results.append({
            "info_delay": delay,
            "total_cost": res.metrics["total_cost"],
            "whip_factory": res.metrics["echelons"]["factory"]["whip_index"],
            "whip_distributor": res.metrics["echelons"]["distributor"]["whip_index"],
            "max_backlog_distributor": res.metrics["echelons"]["distributor"]["max_backlog"],
        })
    return results


def run_replay_validation(xlsx: Path) -> Dict:
    demand = load_demand_from_xlsx(xlsx)
    actual_orders = load_actual_orders_from_xlsx(xlsx)
    res = simulate(
        demand,
        policy_replay_actual,
        scenario="replay_actual",
        params={"actual_orders": actual_orders},
    )

    comparisons = {}
    for name in ECHELON_NAMES:
        sim_orders = [r.orders[name] for r in res.weeks]
        actual = actual_orders[name]
        diffs = [abs(a - b) for a, b in zip(sim_orders, actual)]
        comparisons[name] = {
            "mean_abs_error": statistics.mean(diffs),
            "max_abs_error": max(diffs),
            "match_rate": sum(1 for a, b in zip(sim_orders, actual) if a == b) / len(actual),
        }

    return {
        "note": "replay использует фактические заказы; расхождения в отгрузках ожидаемы",
        "metrics": res.metrics,
        "order_comparison": comparisons,
    }


# ---------------------------------------------------------------------------
# Экспорт
# ---------------------------------------------------------------------------

def export_weeks_csv(result: SimulationResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["week", "demand"]
    for name in ECHELON_NAMES:
        for suffix in ("order", "shipment", "inventory", "backlog", "cost"):
            fieldnames.append(f"{name}_{suffix}")
    fieldnames.append("total_cost_chain")

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in result.weeks:
            row: Dict = {"week": r.week, "demand": r.demand}
            chain_cost = 0.0
            for name in ECHELON_NAMES:
                row[f"{name}_order"] = r.orders[name]
                row[f"{name}_shipment"] = r.shipments[name]
                row[f"{name}_inventory"] = r.inventories[name]
                row[f"{name}_backlog"] = r.backlogs[name]
                row[f"{name}_cost"] = r.costs[name]
                chain_cost += r.costs[name]
            row["total_cost_chain"] = chain_cost
            writer.writerow(row)


def print_summary(result: SimulationResult) -> None:
    print(f"\n{'='*60}")
    print(f"Сценарий: {result.scenario}")
    if result.params:
        display_params = {
            k: v for k, v in result.params.items() if k != "actual_orders"
        }
        if display_params:
            print(f"Параметры: {display_params}")
    print(f"{'='*60}")
    print(f"{'Звено':<14} {'Затраты':>8} {'Var заказ':>10} {'Хлыст':>10} {'Max деф':>8} {'Max зап':>8}")
    print("-" * 60)
    for name in ECHELON_NAMES:
        m = result.metrics["echelons"][name]
        print(
            f"{m['label']:<14} {m['total_cost']:>8.0f} {m['var_orders']:>10.1f} "
            f"{m['whip_index']:>10.1f} {m['max_backlog']:>8.0f} {m['max_inventory']:>8.0f}"
        )
    print("-" * 60)
    print(f"{'ИТОГО цепь':<14} {result.metrics['total_cost']:>8.0f}")
    print()


def print_comparison_table(results: List[SimulationResult]) -> None:
    print(f"\n{'='*70}")
    print("СРАВНЕНИЕ СЦЕНАРИЕВ")
    print(f"{'='*70}")
    print(f"{'Сценарий':<35} {'Затраты':>10} {'Хлыст завод':>12} {'Max деф дистр':>14}")
    print("-" * 70)
    for res in results:
        m = res.metrics
        print(
            f"{res.scenario:<35} {m['total_cost']:>10.0f} "
            f"{m['echelons']['factory']['whip_index']:>12.1f} "
            f"{m['echelons']['distributor']['max_backlog']:>14.0f}"
        )
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Симуляция цепи поставок — Скудерия")
    p.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()) + ["all", "fact_replay", "info_delay_sweep", "monte_carlo", "extend"],
        default="all",
        help="Сценарий для запуска",
    )
    p.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX, help="Путь к Excel с данными игры")
    p.add_argument("--output", type=Path, default=OUTPUT_DIR, help="Папка для CSV/JSON")
    p.add_argument("--weeks", type=int, default=WEEKS, help="Горизонт симуляции")
    p.add_argument("--k", type=float, default=1.0, help="Коэфф. k для deficit_aggressive")
    p.add_argument("--info-delay", type=int, default=0, help="Задержка информации (недели)")
    p.add_argument("--monte-carlo-runs", type=int, default=500, help="Число прогонов Монте-Карло")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    all_results: List[SimulationResult] = []

    if args.scenario == "fact_replay":
        res = make_fact_replay_scenario(args.xlsx)
        all_results.append(res)
        export_weeks_csv(res, args.output / "fact_replay.csv")
        print_summary(res)

    if args.scenario == "all" and args.xlsx.exists():
        fact = make_fact_replay_scenario(args.xlsx)
        all_results.append(fact)
        export_weeks_csv(fact, args.output / "fact_replay.csv")
        print_summary(fact)

    if args.scenario in SCENARIOS or args.scenario == "all":
        targets = list(SCENARIOS.keys()) if args.scenario == "all" else [args.scenario]
        for key in targets:
            cfg = SCENARIOS[key]
            params = dict(cfg.get("params", {}))
            if key == "deficit_aggressive":
                params["k"] = args.k
            res = simulate(
                cfg["demand_fn"](),
                cfg["policy"],
                scenario=key,
                params=params,
                n_weeks=args.weeks,
            )
            all_results.append(res)
            export_weeks_csv(res, args.output / f"{key}.csv")
            print_summary(res)

    if args.scenario in ("info_delay_sweep", "all"):
        sweep = run_info_delay_sweep()
        sweep_path = args.output / "info_delay_sweep.json"
        sweep_path.write_text(json.dumps(sweep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n{'='*60}")
        print("SWEEP: задержка информации (H-B1)")
        print(f"{'='*60}")
        print(f"{'delay':>6} {'затраты':>10} {'хлыст завод':>12} {'max деф дистр':>14}")
        for row in sweep:
            print(
                f"{row['info_delay']:>6} {row['total_cost']:>10.0f} "
                f"{row['whip_factory']:>12.1f} {row['max_backlog_distributor']:>14.0f}"
            )

    if args.scenario in ("monte_carlo", "all"):
        mc = run_monte_carlo(n_runs=args.monte_carlo_runs, seed=args.seed)
        mc_path = args.output / "monte_carlo.json"
        mc_path.write_text(json.dumps(mc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n{'='*60}")
        print(f"МОНТЕ-КАРЛО ({mc['n_runs']} прогонов, pass-through)")
        print(f"{'='*60}")
        print(f"Средние затраты цепи: {mc['total_cost_mean']:.0f} ± {mc['total_cost_stdev']:.0f}")
        print(f"Диапазон: {mc['total_cost_min']:.0f} – {mc['total_cost_max']:.0f}")
        print("Средний индекс хлыста (завод):", f"{mc['whip_mean']['factory']:.1f}")

    if args.scenario == "extend":
        demand = default_demand()
        extended = list(demand) + [9.0] * 26  # +26 недель = 78 всего
        res = simulate(
            extended,
            policy_pass_through,
            scenario="pass_through_extended_78w",
            n_weeks=len(extended),
        )
        all_results.append(res)
        export_weeks_csv(res, args.output / "pass_through_extended.csv")
        print_summary(res)

    if args.scenario == "all" and len(all_results) > 1:
        print_comparison_table(all_results)

        summary = {
            "scenarios": [
                {
                    "name": r.scenario,
                    "metrics": r.metrics,
                    "params": {k: v for k, v in r.params.items() if k != "actual_orders"},
                }
                for r in all_results
            ]
        }
        (args.output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if args.xlsx.exists():
        validation = run_replay_validation(args.xlsx)
        val_path = args.output / "replay_validation.json"
        val_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nВалидация заказов (replay vs Excel): сохранено в {val_path.name}")

    print(f"\nРезультаты: {args.output.resolve()}")


if __name__ == "__main__":
    main()
