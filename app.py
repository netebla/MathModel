#!/usr/bin/env python3
"""Supply Chain Lab — локальное веб-приложение (§1–§13)."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sim
from supply_lab import charts, data_loader, demand_builder, insights, scenarios
from supply_lab.constants import ECHELONS, PHASES, POLICY_TYPES
from supply_lab.demand_builder import DemandConfig
from supply_lab.lpr_fitting import FittingBundle, compare_models_df, run_full_fitting
from supply_lab.lpr_phases import run_full_phase_analysis
from supply_lab.lpr_policies import (
    build_policies,
    default_echelon_configs,
    rotate_echelon_configs,
)
from supply_lab.metrics import result_to_df, simulation_to_weekly_df

ROOT = Path(__file__).parent
_DEFAULT_XLSX_CANDIDATES = [
    Path(os.environ.get("SUPPLY_LAB_XLSX", "")),
    Path.home() / ".supply-lab-run/data/skuderia.xlsx",
    Path("/tmp/supply_lab_skuderia.xlsx"),
    ROOT / "data/skuderia.xlsx",
    ROOT / "Скудерия - рабочая телица цепи поставок.xlsx",
]


def _pick_xlsx() -> Path:
    for p in _DEFAULT_XLSX_CANDIDATES:
        if str(p) and p.is_file() and p.stat().st_size > 0:
            return p
    return _DEFAULT_XLSX_CANDIDATES[-1]


DEFAULT_XLSX = _pick_xlsx()


def _local_xlsx(path: Path) -> Path:
    """Локальная копия Excel (не читать из iCloud при каждом запросе)."""
    import shutil
    if not path.is_file() or path.stat().st_size == 0:
        return path
    data_dir = Path.home() / ".supply-lab-run/data"
    data_dir.mkdir(parents=True, exist_ok=True)
    dest = data_dir / "skuderia.xlsx"
    try:
        if not dest.exists() or path.stat().st_mtime > dest.stat().st_mtime:
            shutil.copy2(path, dest)
    except OSError:
        return path if path.stat().st_size > 0 else dest
    return dest


st.set_page_config(page_title="Supply Chain Lab", layout="wide", page_icon="📦")


@st.cache_data(show_spinner="Загрузка Excel…")
def load_data(xlsx_str: str):
    return data_loader.load_excel_data(_local_xlsx(Path(xlsx_str)))


@st.cache_data(show_spinner="Подгонка моделей ЛПР (§7–§10)…")
def load_fitting(xlsx_str: str) -> dict:
    bundle = run_full_fitting(_local_xlsx(Path(xlsx_str)))
    return {"bundle": bundle}


@st.cache_data(show_spinner="Анализ фаз (§12–§13)…")
def load_phases(xlsx_str: str):
    fitting = load_fitting(xlsx_str)
    bundle: FittingBundle = fitting["bundle"]
    return run_full_phase_analysis(bundle.lpr_df)


@st.cache_data(show_spinner="Эксперименты устойчивости…")
def load_stability_experiments(xlsx_str: str):
    from supply_lab.stability import run_stability_experiments
    return run_stability_experiments(_local_xlsx(Path(xlsx_str)))


@st.cache_data(show_spinner="Поиск стратегий (перебор + оптимизация)…")
def load_strategy_experiments(xlsx_str: str, use_fast: bool, opt_maxiter: int):
    from supply_lab.strategy_app import run_strategy_experiments
    bundle = run_strategy_experiments(
        _local_xlsx(Path(xlsx_str)),
        use_fast_menu=use_fast,
        opt_maxiter=opt_maxiter,
    )
    return {
        "benchmarks": [(b.key, b.label) for b in bundle.benchmarks],
        "comparison": bundle.comparison,
        "cost_matrix": bundle.cost_matrix,
        "best_df": bundle.best_df,
        "opt_df": bundle.opt_df,
        "lpr_rules": bundle.lpr_rules,
        "weekly_orders": bundle.weekly_orders,
        "weekly_costs": bundle.weekly_costs,
    }


def init_session_state():
    if "echelon_configs" not in st.session_state:
        st.session_state.echelon_configs = default_echelon_configs("pass_through")
    if "last_result" not in st.session_state:
        st.session_state.last_result = None


def sidebar_global():
    st.sidebar.header("Настройки")
    xlsx = st.sidebar.text_input("Путь к Excel", value=str(DEFAULT_XLSX))
    if st.sidebar.button("Сбросить кэш / пересчитать модели"):
        st.cache_data.clear()
        st.rerun()
    return xlsx


def render_fact_tab(data, fitting, xlsx):
    st.header("§1–§4. Фактические данные")
    fact = fitting["bundle"].fact_replay
    orders = data["orders"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Затраты цепи (replay)", f"{fact.metrics['total_cost']:,.0f} ₽")
    c2.metric("Хлыст завод", f"{fact.metrics['echelons']['factory']['whip_index']:.0f}")
    c3.metric("Max дефицит дистр.", f"{fact.metrics['echelons']['distributor']['max_backlog']:.0f}")
    c4.metric("Max запас дистр.", f"{fact.metrics['echelons']['distributor']['max_inventory']:.0f}")

    st.markdown(insights.fact_insights(data, fact))

    st.plotly_chart(charts.orders_chart(orders, title="Заказы vs спрос (факт)"), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(charts.whip_bar_chart(fact), use_container_width=True)
    with col2:
        st.plotly_chart(charts.cumulative_costs_chart(fact), use_container_width=True)

    st.plotly_chart(charts.inventory_backlog_chart(fact, "distributor"), use_container_width=True)

    st.subheader("Реакция ЛПР: входящий → заказ")
    lpr_df = fitting["bundle"].lpr_df
    cols = st.columns(2)
    for i, echelon in enumerate(sim.ECHELON_NAMES):
        with cols[i % 2]:
            st.plotly_chart(charts.scatter_incoming_order(lpr_df, echelon), use_container_width=True)


def render_scenarios_tab(fitting):
    st.header("§5–§6. Сценарии sim.py")
    fact = fitting["bundle"].fact_replay
    all_sc = scenarios.run_all_scenarios()
    all_sc["fact_replay"] = fact

    rows = []
    for name, res in all_sc.items():
        rows.append({
            "Сценарий": name,
            "Затраты": res.metrics["total_cost"],
            "Хлыст завод": res.metrics["echelons"]["factory"]["whip_index"],
            "Max деф. дистр.": res.metrics["echelons"]["distributor"]["max_backlog"],
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.plotly_chart(go_orders_compare(fact, all_sc["pass_through"]), use_container_width=True)

    st.subheader("Задержка информации (info_delay sweep)")
    sweep = scenarios.run_info_delay_sweep()
    sweep_df = pd.DataFrame(sweep)
    st.dataframe(sweep_df, use_container_width=True)
    st.plotly_chart(charts.info_delay_sweep_chart(sweep_df), use_container_width=True)

    st.subheader("Монте-Карло")
    n_mc = st.slider("Число прогонов", 50, 1000, 200, 50)
    if st.button("Запустить Монте-Карло"):
        from supply_lab.demand_builder import DemandConfig, run_monte_carlo_demand
        mc = run_monte_carlo_demand(
            n_mc,
            sim.policy_pass_through,
            DemandConfig(preset="stochastic"),
        )
        st.write(f"Средние затраты: **{mc['mean']:,.0f} ± {mc['stdev']:,.0f}**")
        st.plotly_chart(charts.monte_carlo_histogram(mc["totals"]), use_container_width=True)


def go_orders_compare(fact, pt):
    import plotly.graph_objects as go
    fig = go.Figure()
    for col, label, color in ECHELONS[1:]:
        weeks_f = [r.week for r in fact.weeks]
        orders_f = [r.orders[col] for r in fact.weeks]
        weeks_p = [r.week for r in pt.weeks]
        orders_p = [r.orders[col] for r in pt.weeks]
        fig.add_trace(go.Scatter(x=weeks_f, y=orders_f, name=f"{label} факт", line=dict(color=color)))
        fig.add_trace(go.Scatter(x=weeks_p, y=orders_p, name=f"{label} PT", line=dict(color=color, dash="dash")))
    demand = [r.demand for r in fact.weeks]
    fig.add_trace(go.Scatter(x=weeks_f, y=demand, name="Спрос", line=dict(color="#333", width=2)))
    fig.update_layout(title="Факт vs pass-through", height=450)
    return fig


def render_lab_tab(fitting, phases_data, xlsx):
    st.header("Лаборатория — интерактивные эксперименты")
    bundle: FittingBundle = fitting["bundle"]

    with st.sidebar.expander("Спрос", expanded=True):
        preset = st.selectbox(
            "Пресет спроса",
            ["game_default", "actual", "no_jump", "no_initial_bump", "custom_jump", "multi_jump", "stochastic", "constant"],
        )
        horizon = st.number_input("Горизонт (нед.)", 52, 104, 52)
        base = st.number_input("Базовый уровень", 1.0, 20.0, 5.0)
        jump_week = st.number_input("Неделя скачка", 1, 52, 5)
        jump_value = st.number_input("Значение после скачка", 1.0, 30.0, 9.0)
        stoch_mu = st.number_input("μ (стохастика)", 1.0, 20.0, 9.0)
        stoch_sigma = st.number_input("σ (стохастика)", 0.0, 10.0, 2.0)
        seed = st.number_input("Seed", 0, 99999, 42)

    with st.sidebar.expander("Параметры игры"):
        lead_time = st.number_input("lead_time", 1, 4, sim.LEAD_TIME)
        holding = st.number_input("Хранение, ₽/ед.", 0.0, 10.0, float(sim.HOLDING_COST))
        backlog_cost = st.number_input("Дефицит, ₽/ед.", 0.0, 10.0, float(sim.BACKLOG_COST))
        info_delay = st.number_input("info_delay (глоб.)", 0, 4, 0)

    st.subheader("Агенты (ЛПР)")
    btn1, btn2, btn3 = st.columns(3)
    if btn1.button("↻ Сдвинуть стратегии"):
        st.session_state.echelon_configs = rotate_echelon_configs(st.session_state.echelon_configs)
    if btn2.button("Все = pass-through"):
        st.session_state.echelon_configs = default_echelon_configs("pass_through")
    if btn3.button("Все = fitted §10"):
        st.session_state.echelon_configs = default_echelon_configs("fitted_10")

    configs = st.session_state.echelon_configs
    for echelon in sim.ECHELON_NAMES:
        with st.expander(sim.ECHELON_LABELS[echelon], expanded=False):
            ptype = st.selectbox(
                "Стратегия", POLICY_TYPES,
                index=POLICY_TYPES.index(configs.get(echelon, {}).get("type", "fitted_10")),
                key=f"ptype_{echelon}",
            )
            cfg = {"type": ptype}
            if ptype == "deficit_k":
                cfg["k"] = st.slider("k", 0.0, 5.0, float(configs.get(echelon, {}).get("k", 1.0)), key=f"k_{echelon}")
            if ptype == "moving_avg":
                cfg["window"] = st.slider("MA window", 1, 6, int(configs.get(echelon, {}).get("window", 3)), key=f"w_{echelon}")
            if ptype == "info_delay":
                cfg["delay"] = st.slider("delay", 0, 4, int(configs.get(echelon, {}).get("delay", 0)), key=f"d_{echelon}")
            if ptype == "phase_fixed":
                cfg["phase_coefs"] = phases_data["phase_coefs"].get(echelon, {})
            if ptype == "phase_adaptive":
                seg = phases_data["adaptive_segments"][echelon]
                cfg["breaks"] = seg["breaks"]
                cfg["segments"] = seg["segments"]
            if ptype == "fitted_84":
                row = bundle.fit_m4.set_index("echelon").loc[echelon]
                cfg["α"] = st.number_input("α", value=float(row["α"]), key=f"a_{echelon}")
                cfg["β"] = st.number_input("β", value=float(row["β"]), key=f"b_{echelon}")
                cfg["δ"] = st.number_input("δ", value=float(row["δ (MA₃)"]), key=f"d84_{echelon}")
                cfg["γ"] = st.number_input("γ", value=float(row["γ"]), key=f"g_{echelon}")
            configs[echelon] = cfg

    st.session_state.echelon_configs = configs

    if st.button("▶ Запустить симуляцию", type="primary"):
        dcfg = DemandConfig(
            preset=preset,
            base=base,
            jump_week=int(jump_week),
            jump_value=jump_value,
            stochastic_mu=stoch_mu,
            stochastic_sigma=stoch_sigma,
            seed=int(seed),
            horizon=int(horizon),
        )
        demand = demand_builder.build_demand(dcfg, xlsx=Path(xlsx))
        policies = build_policies(configs, bundle)
        params = {
            "lead_time": int(lead_time),
            "holding_cost": holding,
            "backlog_cost": backlog_cost,
            "info_delay": int(info_delay),
            "echelon_configs": configs,
        }
        if any(c.get("type") == "replay_actual" for c in configs.values()):
            params["actual_orders"] = sim.load_actual_orders_from_xlsx(Path(xlsx))

        result = sim.simulate_multi(demand, policies, scenario="lab", params=params)
        st.session_state.last_result = result

    if st.session_state.last_result:
        result = st.session_state.last_result
        fact = bundle.fact_replay
        m = result.metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Затраты цепи", f"{m['total_cost']:,.0f} ₽")
        c2.metric("Хлыст завод", f"{m['echelons']['factory']['whip_index']:.1f}")
        c3.metric("Max дефицит дистр.", f"{m['echelons']['distributor']['max_backlog']:.0f}")
        c4.metric("Max запас завод", f"{m['echelons']['factory']['max_inventory']:.0f}")

        st.markdown(insights.simulation_insights(result, fact))

        weekly = simulation_to_weekly_df(result)
        orders_like = weekly.rename(columns={
            f"order_{c}": c for c in sim.ECHELON_NAMES
        })
        orders_like["demand"] = weekly["demand"]

        st.plotly_chart(charts.orders_chart(orders_like, title="Заказы (эксперимент)"), use_container_width=True)
        st.plotly_chart(charts.cumulative_costs_chart(result), use_container_width=True)
        st.plotly_chart(charts.whip_bar_chart(result), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(charts.inventory_backlog_chart(result, "retail"), use_container_width=True)
        with col2:
            st.plotly_chart(charts.inventory_backlog_chart(result, "factory"), use_container_width=True)

        csv = weekly.to_csv(index=False).encode("utf-8")
        st.download_button("Экспорт CSV", csv, "simulation.csv", "text/csv")
        st.download_button(
            "Экспорт JSON",
            json.dumps({"metrics": m, "params": result.params}, ensure_ascii=False, indent=2, default=str),
            "simulation.json",
            "application/json",
        )


def render_models_tab(fitting):
    st.header("§7–§10. Модели поведения ЛПР")
    bundle: FittingBundle = fitting["bundle"]

    st.subheader("§7. Общее k (симуляция)")
    st.dataframe(bundle.section7, use_container_width=True)

    compare = compare_models_df(bundle.section7, bundle.fit_m1, bundle.fit_m2, bundle.fit_m3, bundle.fit_m4)
    st.dataframe(compare, use_container_width=True)
    st.plotly_chart(
        charts.mae_comparison_bar(compare, compare.columns[1:].tolist(), "MAE: §7 vs §8.1–8.4"),
        use_container_width=True,
    )

    st.subheader("§8.4 Коэффициенты")
    st.dataframe(bundle.fit_m4, use_container_width=True)

    st.subheader("§9. Индивидуальные формулы")
    st.dataframe(bundle.personal_df.drop(columns=["features"], errors="ignore"), use_container_width=True)

    st.subheader("§10. Расширенный перебор")
    st.dataframe(bundle.exhaust_best_df.drop(columns=["feature_list"], errors="ignore"), use_container_width=True)

    compare910 = pd.DataFrame({
        "Звено": bundle.exhaust_best_df["Звено"],
        "§8.4": bundle.fit_m4["MAE"].values,
        "§9": bundle.exhaust_best_df["§9 MAE"].values,
        "§10": bundle.exhaust_best_df["§10 MAE"].values,
    })
    st.plotly_chart(
        charts.mae_comparison_bar(compare910, ["§8.4", "§9", "§10"], "MAE: §8.4 vs §9 vs §10"),
        use_container_width=True,
    )
    st.markdown(insights.fitting_insights(bundle))


def render_validation_tab(fitting):
    st.header("§11. Предел точности")
    bundle: FittingBundle = fitting["bundle"]
    st.dataframe(bundle.bounds_df, use_container_width=True)

    for pred_df in bundle.pred_weekly:
        echelon = pred_df["echelon"].iloc[0]
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(charts.fact_vs_model_chart(pred_df, echelon), use_container_width=True)
        with col2:
            st.plotly_chart(charts.residual_chart(pred_df, echelon), use_container_width=True)


def render_phases_tab(fitting, phases_data, data, xlsx):
    st.header("§12–§13. Фазы, смена стратегии и устойчивость")
    bundle = fitting["bundle"]

    st.subheader("§12. Фиксированные фазы + Chow")
    st.dataframe(phases_data["chow_df"], use_container_width=True)
    st.dataframe(phases_data["phase_df"], use_container_width=True)

    st.plotly_chart(
        charts.dual_mae_bar(
            phases_data["strategy_summary"],
            "MAE единая модель", "MAE по фазам",
            "Единая", "По фазам",
            "§12: единая стратегия vs разные стратегии по фазам",
        ),
        use_container_width=True,
    )
    st.plotly_chart(charts.beta_by_phase_heatmap(phases_data["phase_df"]), use_container_width=True)
    st.plotly_chart(charts.order_incoming_ratio_chart(phases_data["piecewise_all"]), use_container_width=True)
    st.plotly_chart(charts.phase_colored_scatter_grid(phases_data["piecewise_all"]), use_container_width=True)

    st.subheader("§13. Адаптивная пофазная модель (BIC)")
    st.dataframe(phases_data["adaptive_df"], use_container_width=True)
    st.dataframe(phases_data["adaptive_summary"], use_container_width=True)

    st.plotly_chart(
        charts.triple_mae_bar(
            phases_data["adaptive_summary"],
            ["MAE единая §8.4", "MAE фазы 1-10|11-23|24-52", "MAE адаптив."],
            ["Единая §8.4", "Фикс. фазы §12", "Адаптив. §13"],
            "§13: сравнение MAE — единая / фикс. фазы / адаптивные этапы",
        ),
        use_container_width=True,
    )

    for echelon in sim.ECHELON_NAMES:
        st.plotly_chart(
            charts.adaptive_trajectory_chart(
                phases_data["adaptive_all"],
                phases_data["adaptive_summary"],
                echelon,
            ),
            use_container_width=True,
        )

    avg = phases_data["adaptive_summary"]
    st.info(
        f"Средний MAE по цепи: единая §8.4 = {avg['MAE единая §8.4'].mean():.2f}, "
        f"фикс. фазы §12 = {avg['MAE фазы 1-10|11-23|24-52'].mean():.2f}, "
        f"адаптив. §13 = {avg['MAE адаптив.'].mean():.2f}"
    )
    st.markdown(insights.phase_insights(phases_data["chow_df"], phases_data["adaptive_df"]))

    st.info("Метрики устойчивости — на вкладке **Устойчивость**.")


def render_stability_tab(fitting, data, xlsx):
    st.header("Устойчивость цепи поставок")
    from supply_lab.stability import (
        compute_system_stability,
        load_excel_stability_benchmark,
        stability_to_dataframe,
    )

    st.markdown("""
**Определения** (`анализ_устойчивости.ipynb`, `supply_lab/stability.py`):

- **Индекс хлыста:** $B_e = \\mathrm{Var}(заказы_e) / \\mathrm{Var}(спрос)$
- **Коэфф. устойчивости (Excel):** $S_e = 1 / B_e$
- **Локальная устойчивость ЛПР:** $S^{local}_e = 1 / (\\mathrm{Var}(заказ_e)/\\mathrm{Var}(входящий_e))$
- **Устойчивость цепи:** гармоническое среднее $S_e$ по звеньям
- **Восстановление:** число недель после скачка спроса (нед. 5) до дефицита < 1 ед.
""")

    bundle = fitting["bundle"]
    fact = bundle.fact_replay
    fact_stab = compute_system_stability(fact, "Факт (replay)")
    st.markdown(insights.stability_insights(fact_stab))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Устойчивость цепи", f"{fact_stab.chain_stability:.6f}")
    c2.metric("Узкое звено", fact_stab.bottleneck_echelon)
    c3.metric("Min коэфф.", f"{fact_stab.min_echelon_stability:.6f}")
    rec = fact_stab.mean_recovery_weeks
    c4.metric("Ср. восстановление", f"{rec:.1f} нед." if rec == rec else "—")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            charts.stability_echelon_chart(stability_to_dataframe(fact_stab), "Коэфф. устойчивости"),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            charts.stability_echelon_chart(stability_to_dataframe(fact_stab), "Локал. устойчивость"),
            use_container_width=True,
        )

    stab_df = stability_to_dataframe(fact_stab)
    st.dataframe(stab_df, use_container_width=True)

    excel_stab = load_excel_stability_benchmark(data.get("whip"))
    if excel_stab is not None and len(excel_stab):
        with st.expander("Бенчмарк из Excel (лист «Статистика игры»)"):
            st.dataframe(excel_stab, use_container_width=True)

    st.subheader("Эксперименты в разных условиях")
    exp_df = load_stability_experiments(xlsx)
    st.dataframe(exp_df, use_container_width=True)

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(charts.stability_comparison_chart(exp_df), use_container_width=True)
    with g2:
        st.plotly_chart(charts.stability_whip_comparison_chart(exp_df), use_container_width=True)

    st.subheader("Сравнение устойчивости по сценариям")
    scenario_pick = st.multiselect(
        "Сценарии",
        exp_df["Условие"].tolist(),
        default=exp_df["Условие"].tolist()[:4],
    )
    metric_pick = st.selectbox(
        "Метрика для сравнения",
        ["Коэфф. устойчивости", "Локал. устойчивость", "Индекс хлыста"],
        index=0,
    )
    if scenario_pick:
        from supply_lab.demand_builder import DemandConfig, build_demand
        from supply_lab.lpr_policies import build_policies, default_echelon_configs

        rows = []
        demand_game = build_demand(DemandConfig(preset="game_default"))
        policies_10 = build_policies(default_echelon_configs("fitted_10"), bundle)

        scenario_map = {
            "Факт (replay)": lambda: sim.make_fact_replay_scenario(Path(xlsx)),
            "Pass-through": lambda: sim.simulate(demand_game, sim.policy_pass_through, "pass_through"),
            "ЛПР §10 (факт. правила)": lambda: sim.simulate_multi(demand_game, policies_10, "fitted_10"),
            "PT + спрос без скачка": lambda: sim.simulate(
                build_demand(DemandConfig(preset="no_jump")),
                sim.policy_pass_through, "PT без скачка",
            ),
        }
        for delay in (0, 2, 4):
            scenario_map[f"Pass-through + delay={delay}"] = (
                lambda d=delay: sim.simulate(
                    demand_game, sim.policy_info_delay_pass_through,
                    f"info_delay_{d}", params={"info_delay": d},
                )
            )

        for label in scenario_pick:
            if label not in scenario_map:
                continue
            res = scenario_map[label]()
            s = compute_system_stability(res, label)
            for e in s.echelons:
                rows.append({
                    "Сценарий": label,
                    "Звено": e.label,
                    "Индекс хлыста": round(e.whip_vs_demand, 2),
                    "Коэфф. устойчивости": round(e.stability_coef, 6),
                    "Локал. устойчивость": round(e.local_stability, 4),
                })
        if rows:
            cmp_df = pd.DataFrame(rows)
            pivot = cmp_df.pivot(index="Звено", columns="Сценарий", values=metric_pick)
            fig = go.Figure()
            for scen in scenario_pick:
                if scen in pivot.columns:
                    fig.add_trace(go.Bar(name=scen, x=pivot.index, y=pivot[scen]))
            fig.update_layout(
                title=f"{metric_pick} по звеньям",
                barmode="group",
                height=420,
                xaxis_tickangle=-15,
            )
            st.plotly_chart(fig, use_container_width=True)

    if st.session_state.last_result:
        st.divider()
        st.subheader("Последний прогон из лаборатории")
        lab_stab = compute_system_stability(st.session_state.last_result, "Лаборатория")
        st.dataframe(stability_to_dataframe(lab_stab), use_container_width=True)


def render_strategy_tab(fitting, xlsx):
    st.header("Эксперименты: поиск и сравнение стратегий")
    st.caption("Пайплайн из `анализ_стратегий.ipynb`: перебор по звеньям, оптимизация αβδγ, сравнение с моделью ЛПР §10.")

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        use_fast = st.checkbox("Быстрое меню (128 комб.)", value=True)
    with c2:
        opt_maxiter = st.slider("Итерации оптимизатора", 20, 80, 40)
    with c3:
        run_key = f"{use_fast}_{opt_maxiter}"
        if st.button("▶ Запустить расчёт стратегий", type="primary"):
            st.session_state.strat_run_key = run_key
            st.session_state.strat_run_requested = True

    if not st.session_state.get("strat_run_requested"):
        st.info(
            "Нажмите **«Запустить расчёт стратегий»**. Первый прогон занимает **3–10 мин** "
            "(перебор + оптимизация); результат кэшируется до сброса кэша в сайдбаре."
        )
        return

    if st.session_state.get("strat_run_key") != run_key:
        st.warning("Параметры изменились — нажмите «Запустить расчёт стратегий» снова.")
        return

    strat_data = load_strategy_experiments(xlsx, use_fast, opt_maxiter)
    comparison = strat_data["comparison"]
    weekly_orders = strat_data["weekly_orders"]
    weekly_costs = strat_data["weekly_costs"]
    best_df = strat_data["best_df"]
    opt_df = strat_data["opt_df"]
    lpr_rules = strat_data["lpr_rules"]

    benchmark_options = {k: lbl for k, lbl in strat_data["benchmarks"]}
    demand_key = st.selectbox(
        "Тип спроса (бенчмарк)",
        list(benchmark_options.keys()),
        format_func=lambda k: benchmark_options[k],
    )
    demand_label = benchmark_options[demand_key]

    st.subheader("Сводное сравнение затрат")
    overview_strats = st.multiselect(
        "Стратегии на сводном графике",
        ["pass_through", "catalog_best", "opt_linear", "lpr_10", "fact_replay"],
        default=["pass_through", "opt_linear", "lpr_10"],
        format_func=lambda s: charts._STRATEGY_NAMES.get(s, s),
    )
    if overview_strats:
        st.plotly_chart(
            charts.strategy_cost_comparison_bar(comparison, strategies=overview_strats),
            use_container_width=True,
        )
        st.plotly_chart(charts.strategy_cost_ratio_bar(comparison), use_container_width=True)

    with st.expander("Таблица затрат по всем бенчмаркам"):
        show_cols = ["demand_label"] + [c for c in overview_strats if c in comparison.columns]
        st.dataframe(comparison[show_cols].round(0), use_container_width=True)

    with st.expander("Лучшие стратегии перебора и коэффициенты оптимизации"):
        st.dataframe(best_df, use_container_width=True)
        st.dataframe(opt_df.drop(columns=[c for c in opt_df.columns if c.endswith("_coefs")], errors="ignore"), use_container_width=True)

    with st.expander("Правила §10 (модель реальных ЛПР из §10 ноутбука)"):
        st.dataframe(lpr_rules, use_container_width=True)
        st.markdown(
            "Модель **ЛПР §10** — линейные правила, подогнанные под фактические заказы игры "
            "(расширенный перебор признаков, `анализ_цепи_поставок.ipynb`, §10)."
        )

    st.divider()
    st.subheader("Конструктор графика")

    avail = sorted(weekly_orders[weekly_orders.demand_label == demand_label]["strategy"].unique())
    col_a, col_b = st.columns(2)
    with col_a:
        strategy_a = st.selectbox("Стратегия A", avail, index=min(1, len(avail) - 1))
    with col_b:
        default_b = avail.index("ЛПР §10 (модель)") if "ЛПР §10 (модель)" in avail else 0
        strategy_b = st.selectbox("Стратегия B (сравнение)", avail, index=default_b)

    metric_key = st.selectbox(
        "Показатель",
        list(charts.WEEKLY_METRICS.keys()),
        format_func=lambda k: charts.WEEKLY_METRICS[k][0],
        index=0,
    )
    chain_only = metric_key.startswith("chain_")
    scope = st.radio(
        "Охват",
        ["chain", "echelon", "all_echelons"],
        format_func=lambda s: {"chain": "Вся цепь", "echelon": "Одно звено", "all_echelons": "Все звенья (4 панели)"}[s],
        index=0 if chain_only else 1,
        horizontal=True,
        disabled=chain_only,
    )
    echelon = "distributor"
    if scope == "echelon":
        echelon = st.selectbox(
            "Звено",
            sim.ECHELON_NAMES,
            index=sim.ECHELON_NAMES.index("distributor"),
            format_func=lambda e: sim.ECHELON_LABELS[e],
        )
    show_demand = st.checkbox("Показать спрос (для заказов ритейла)", value=metric_key == "orders")

    strategies_plot = [strategy_a]
    if strategy_b != strategy_a:
        strategies_plot.append(strategy_b)

    st.plotly_chart(
        charts.flexible_weekly_chart(
            weekly_orders, weekly_costs, demand_label, strategies_plot,
            metric_key=metric_key,
            scope="chain" if chain_only else scope,
            echelon=echelon,
            show_demand=show_demand,
            title=f"{charts.WEEKLY_METRICS[metric_key][0]}: {strategy_a}" + (
                f" vs {strategy_b}" if strategy_b != strategy_a else ""
            ),
        ),
        use_container_width=True,
    )

    st.divider()
    st.subheader("Свой сценарий спроса")
    with st.expander("Параметры спроса", expanded=False):
        custom_preset = st.selectbox(
            "Пресет",
            ["game_default", "no_jump", "jump_down", "ramp_up", "pulse", "stochastic", "actual", "constant"],
        )
        c_base = st.number_input("Базовый уровень", 1.0, 20.0, 5.0, key="strat_base")
        c_jump_w = st.number_input("Неделя скачка", 1, 52, 5, key="strat_jw")
        c_jump_v = st.number_input("Значение после скачка", 1.0, 30.0, 9.0, key="strat_jv")
        c_mu = st.number_input("μ стохастики", 1.0, 20.0, 9.0, key="strat_mu")
        c_sigma = st.number_input("σ стохастики", 0.0, 10.0, 2.0, key="strat_sigma")
        c_seed = st.number_input("Seed", 0, 99999, 42, key="strat_seed")

    c_strat_a = st.selectbox(
        "Стратегия A (свой спрос)",
        list(charts._STRATEGY_NAMES.values()),
        index=2,
        key="custom_a",
    )
    c_strat_b = st.selectbox(
        "Стратегия B (свой спрос)",
        list(charts._STRATEGY_NAMES.values()),
        index=3,
        key="custom_b",
    )
    c_metric = st.selectbox(
        "Показатель (свой спрос)",
        list(charts.WEEKLY_METRICS.keys()),
        format_func=lambda k: charts.WEEKLY_METRICS[k][0],
        key="custom_metric",
    )

    if st.button("Построить для своего спроса", type="primary"):
        from supply_lab.demand_builder import DemandConfig, build_demand
        from supply_lab.strategy_app import run_weekly_for_demand

        cfg = DemandConfig(
            preset=custom_preset,
            base=c_base,
            jump_week=int(c_jump_w),
            jump_value=c_jump_v,
            stochastic_mu=c_mu,
            stochastic_sigma=c_sigma,
            seed=int(c_seed),
        )
        demand = build_demand(cfg, xlsx=Path(xlsx) if custom_preset == "actual" else None)
        custom_label = f"Свой: {custom_preset}"
        bundle = fitting["bundle"]
        opt_row = opt_df.iloc[0]
        best_key = best_df.iloc[0]["best_strategy_key"]
        o, c = run_weekly_for_demand(
            demand, custom_label, Path(xlsx),
            best_key, strat_data["cost_matrix"], opt_row, bundle,
        )
        c_chain = c_metric.startswith("chain_")
        c_scope = "chain" if c_chain else "echelon"
        st.plotly_chart(
            charts.flexible_weekly_chart(
                o, c, custom_label, [c_strat_a, c_strat_b] if c_strat_a != c_strat_b else [c_strat_a],
                metric_key=c_metric,
                scope=c_scope,
                echelon="distributor",
                show_demand=c_metric == "orders",
            ),
            use_container_width=True,
        )


def render_home():
    st.header("Supply Chain Lab")
    st.success("Приложение запущено.")
    st.markdown("""
**Как пользоваться:**
1. В сайдбаре слева выберите раздел (начните с **Факт**).
2. Первый заход в раздел с моделями — **30–60 сек** (подгонка ЛПР), дальше из кэша.
3. **Стратегии** — только по кнопке «Запустить расчёт» (3–10 мин).

**Запуск:** `pip install -r requirements.txt && streamlit run app.py`
""")


def main():
    init_session_state()
    xlsx = sidebar_global()

    pages = {
        "home": "🏠 Старт",
        "fact": "Факт (§1–4)",
        "scen": "Сценарии (§5–6)",
        "lab": "Лаборатория",
        "models": "Модели (§7–10)",
        "valid": "Валидация (§11)",
        "phases": "Фазы (§12–13)",
        "stab": "Устойчивость",
        "strat": "Стратегии",
    }
    page = st.sidebar.radio("Раздел", list(pages.keys()), format_func=lambda k: pages[k])

    xlsx_path = Path(xlsx)
    if page != "home" and (not xlsx_path.exists() or xlsx_path.stat().st_size == 0):
        st.error(
            f"Excel недоступен: `{xlsx}`\n\n"
            "В Finder: ПКМ на файле «Скудерия - рабочая телица цепи поставок.xlsx» → **Загрузить сейчас**, "
            "затем в терминале:\n"
            "`cp \"…/Скудерия - рабочая телица цепи поставок.xlsx\" /tmp/supply_lab_skuderia.xlsx`"
        )
        st.stop()

    if page == "home":
        render_home()
        if not xlsx_path.exists() or xlsx_path.stat().st_size == 0:
            st.warning("Excel пока не скопирован в /tmp — разделы с данными игры не заработают.")
        return
    elif page == "fact":
        data = load_data(xlsx)
        fitting = load_fitting(xlsx)
        render_fact_tab(data, fitting, xlsx)
    elif page == "scen":
        fitting = load_fitting(xlsx)
        render_scenarios_tab(fitting)
    elif page == "lab":
        fitting = load_fitting(xlsx)
        phases_data = load_phases(xlsx)
        render_lab_tab(fitting, phases_data, xlsx)
    elif page == "models":
        fitting = load_fitting(xlsx)
        render_models_tab(fitting)
    elif page == "valid":
        fitting = load_fitting(xlsx)
        render_validation_tab(fitting)
    elif page == "phases":
        fitting = load_fitting(xlsx)
        phases_data = load_phases(xlsx)
        data = load_data(xlsx)
        render_phases_tab(fitting, phases_data, data, xlsx)
    elif page == "stab":
        data = load_data(xlsx)
        fitting = load_fitting(xlsx)
        render_stability_tab(fitting, data, xlsx)
    elif page == "strat":
        fitting = load_fitting(xlsx)
        render_strategy_tab(fitting, xlsx)

    st.sidebar.markdown("---")
    st.sidebar.caption("Supply Chain Lab · Скудерия")


if __name__ == "__main__":
    main()
