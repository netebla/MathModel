"""Краткие выводы по результатам симуляции для дашборда."""

from __future__ import annotations

import sim
from supply_lab.lpr_fitting import FittingBundle


def fact_insights(data: dict, fact_replay: sim.SimulationResult) -> str:
    whip = data.get("whip")
    orders = data["orders"]
    lines = [
        "**Фактическая игра «Скудерия»**",
        f"- Затраты цепи (replay): **{fact_replay.metrics['total_cost']:,.0f} руб.**",
    ]
    if whip is not None and len(whip) > 0:
        factory_whip = whip.iloc[-1]["whip_index"] if "whip_index" in whip.columns else None
        if factory_whip:
            lines.append(f"- Индекс хлыста на заводе: **{factory_whip:,.1f}×** (спрос = 1)")
    lines.append(
        "- Небольшой скачок спроса 5→9 на 5-й неделе порождает сильный эффект хлыста наверху цепи."
    )
    return "\n".join(lines)


def simulation_insights(
    result: sim.SimulationResult,
    baseline: sim.SimulationResult | None = None,
) -> str:
    m = result.metrics
    lines = [
        f"**Сценарий: {result.scenario}**",
        f"- Суммарные затраты цепи: **{m['total_cost']:,.0f} руб.**",
        f"- Хлыст завод: **{m['echelons']['factory']['whip_index']:.1f}**",
        f"- Max дефицит дистрибьютор: **{m['echelons']['distributor']['max_backlog']:.0f}**",
        f"- Max запас дистрибьютор: **{m['echelons']['distributor']['max_inventory']:.0f}**",
    ]
    if baseline:
        diff = m["total_cost"] - baseline.metrics["total_cost"]
        pct = 100 * diff / baseline.metrics["total_cost"] if baseline.metrics["total_cost"] else 0
        lines.append(
            f"- vs факт (replay): **{diff:+,.0f} руб.** ({pct:+.1f}%)"
        )
    return "\n".join(lines)


def fitting_insights(bundle: FittingBundle) -> str:
    chain84 = bundle.fit_m4["MAE"].mean()
    chain9 = bundle.personal_df["MAE"].mean()
    chain10 = bundle.exhaust_best_df["§10 MAE"].mean()
    chain_resid = bundle.bounds_df["σ остатка §10"].mean()
    return "\n".join([
        "**Подгонка поведения ЛПР**",
        f"- Средний MAE §8.4: **{chain84:.2f}** ед./нед.",
        f"- Средний MAE §9: **{chain9:.2f}** ед./нед.",
        f"- Средний MAE §10: **{chain10:.2f}** ед./нед.",
        f"- σ остатка §10: **{chain_resid:.2f}** — на этом уровне линейные правила почти исчерпаны.",
        f"- §10 лучше наивного «как на прошлой неделе» "
        f"({bundle.bounds_df['MAE «нед.−1»'].mean():.2f}).",
    ])


def phase_insights(chow_df, adaptive_df) -> str:
    sig = chow_df[chow_df["разрыв значим (5%)"] == "да"]
    lines = ["**Анализ смены стратегии**"]
    if len(sig):
        for _, row in sig.iterrows():
            lines.append(
                f"- {row['ЛПР']}, разрыв {row['Разрыв']}: p={row['p-value']:.4f} — значимый сдвиг."
            )
    else:
        lines.append("- Фиксированные границы фаз: нет значимых Chow-разрывов на 5%.")
    lines.append("\n**Адаптивные границы (BIC):**")
    for _, row in adaptive_df.iterrows():
        lines.append(
            f"- {row['ЛПР']}: разрывы {row['Разрывы (нед.)']}, MAE={row['MAE']}, BIC={row['BIC']}"
        )
    return "\n".join(lines)


def stability_insights(sys_stab) -> str:
    lines = [
        "**Устойчивость системы**",
        "",
        "Формулы (`supply_lab/stability.py`, `анализ_устойчивости.ipynb`):",
        "- Индекс хлыста: Var(заказы) / Var(спрос)",
        "- Коэфф. устойчивости (Excel): **S = 1 / хлыст**",
        "- Локальная устойчивость ЛПР: **1 / (Var(заказ)/Var(входящий))**",
        "- Устойчивость цепи: гармоническое среднее S по звеньям",
        "",
        f"- Сценарий **{sys_stab.scenario}**: устойчивость цепи = **{sys_stab.chain_stability:.6f}**",
        f"- Узкое звено: **{sys_stab.bottleneck_echelon}**",
    ]
    import math
    if sys_stab.mean_recovery_weeks is not None and math.isfinite(sys_stab.mean_recovery_weeks):
        lines.append(f"- Ср. восстановление после скачка: **{sys_stab.mean_recovery_weeks:.1f} нед.**")
    return "\n".join(lines)
