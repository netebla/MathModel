"""Smoke-тесты Supply Chain Lab."""

from pathlib import Path

import sim
from supply_lab.demand_builder import DemandConfig, build_demand
from supply_lab.lpr_fitting import run_full_fitting
from supply_lab.lpr_policies import build_policies, default_echelon_configs, rotate_echelon_configs

ROOT = Path(__file__).resolve().parent.parent
XLSX = ROOT / "Скудерия - рабочая телица цепи поставок.xlsx"


def test_simulate_multi_pass_through():
    demand = sim.default_demand()
    policies = {e: sim.policy_pass_through for e in sim.ECHELON_NAMES}
    res = sim.simulate_multi(demand, policies, scenario="pt")
    assert res.metrics["total_cost"] < 5000
    assert len(res.weeks) == 52


def test_demand_presets():
    d = build_demand(DemandConfig(preset="no_jump"))
    assert len(d) == 52
    assert all(x == 5.0 for x in d)


def test_jump_down_preset():
    d = build_demand(DemandConfig(preset="jump_down", base=5.0, jump_week=5, jump_value=9.0))
    assert d[0] == 9.0 and d[4] == 5.0


def test_strategy_catalog_search():
    from supply_lab.strategy_search import (
        build_uniform_catalog,
        enumerate_per_echelon_combinations,
        run_catalog_search,
        default_benchmarks,
        FAST_ECHELON_MENUS,
    )
    benchmarks = default_benchmarks()[:3]
    catalog = build_uniform_catalog()[:6]
    matrix = run_catalog_search(catalog, benchmarks)
    assert len(matrix) == 6
    combo = enumerate_per_echelon_combinations(FAST_ECHELON_MENUS)
    assert len(combo) == 2 * 4 ** 3


def test_linear_optimization_smoke():
    from supply_lab.strategy_search import optimize_linear_policy
    from supply_lab.demand_builder import build_demand, DemandConfig
    d = build_demand(DemandConfig(preset="no_jump"))
    opt = optimize_linear_policy([d], per_echelon=False, maxiter=15)
    assert opt["mean_cost"] < 2500
    opt2 = optimize_linear_policy([d], per_echelon=True, maxiter=10)
    assert len(opt2["coefs_by_echelon"]) == 4


def test_rotate_policies():
    cfg = default_echelon_configs("pass_through")
    cfg["retail"]["type"] = "deficit_k"
    rotated = rotate_echelon_configs(cfg)
    assert rotated["wholesaler"]["type"] == "deficit_k"


def test_fitted_policies_simulation():
    if not XLSX.exists():
        return
    bundle = run_full_fitting(XLSX)
    configs = default_echelon_configs("fitted_10")
    policies = build_policies(configs, bundle)
    demand = sim.default_demand()
    res = sim.simulate_multi(demand, policies, scenario="fitted_10")
    assert len(res.weeks) == 52
    assert res.metrics["total_cost"] > 0


def test_full_fitting_mae():
    if not XLSX.exists():
        return
    bundle = run_full_fitting(XLSX)
    chain10 = bundle.exhaust_best_df["§10 MAE"].mean()
    assert 5 < chain10 < 12


def test_phases():
    if not XLSX.exists():
        return
    bundle = run_full_fitting(XLSX)
    from supply_lab.lpr_phases import run_full_phase_analysis
    pdata = run_full_phase_analysis(bundle.lpr_df)
    assert len(pdata["adaptive_summary"]) == 4
    assert "piecewise_all" in pdata


def test_stability():
    if not XLSX.exists():
        return
    from supply_lab.stability import compute_system_stability, run_stability_experiments
    fact = sim.make_fact_replay_scenario(XLSX)
    s = compute_system_stability(fact)
    assert 0 < s.chain_stability < 1
    exp = run_stability_experiments(XLSX)
    assert len(exp) >= 5


if __name__ == "__main__":
    test_simulate_multi_pass_through()
    test_demand_presets()
    test_jump_down_preset()
    test_strategy_catalog_search()
    test_linear_optimization_smoke()
    test_rotate_policies()
    test_fitted_policies_simulation()
    test_full_fitting_mae()
    test_phases()
    test_stability()
    print("All smoke tests passed.")
