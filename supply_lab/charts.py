"""Plotly-графики для дашборда."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sim
from supply_lab.constants import ECHELONS, PHASES
from supply_lab.metrics import result_to_df


def _add_phase_bands(fig, row=None, col=None):
    shapes = []
    for w0, w1, label, color in PHASES:
        shapes.append(dict(
            type="rect",
            xref="x", yref="paper",
            x0=w0 - 0.5, x1=w1 + 0.5,
            y0=0, y1=1,
            fillcolor=color,
            opacity=0.25,
            layer="below",
            line_width=0,
        ))
    fig.update_layout(shapes=fig.layout.shapes + tuple(shapes) if fig.layout.shapes else tuple(shapes))


def orders_chart(
    orders_df: pd.DataFrame,
    overlays: Optional[List[tuple]] = None,
    title: str = "Заказы по звеньям",
) -> go.Figure:
    fig = go.Figure()
    _add_phase_bands(fig)
    fig.add_trace(go.Scatter(
        x=orders_df["week"], y=orders_df["demand"],
        name="Спрос", line=dict(color="#333", width=2),
    ))
    for col, label, color in ECHELONS[1:]:
        fig.add_trace(go.Scatter(
            x=orders_df["week"], y=orders_df[col],
            name=label, line=dict(color=color, width=1.5),
        ))
    if overlays:
        for df, name, dash in overlays:
            for col, label, color in ECHELONS[1:]:
                if f"order_{col}" in df.columns:
                    fig.add_trace(go.Scatter(
                        x=df["week"], y=df[f"order_{col}"],
                        name=f"{label} ({name})",
                        line=dict(color=color, width=1, dash=dash),
                        opacity=0.6,
                    ))
    fig.update_layout(title=title, xaxis_title="Неделя", yaxis_title="Заказ", height=450)
    return fig


def inventory_backlog_chart(result: sim.SimulationResult, echelon: str = "distributor") -> go.Figure:
    weeks = [r.week for r in result.weeks]
    inv = [r.inventories[echelon] for r in result.weeks]
    bl = [r.backlogs[echelon] for r in result.weeks]
    label = sim.ECHELON_LABELS[echelon]
    fig = go.Figure()
    _add_phase_bands(fig)
    fig.add_trace(go.Scatter(x=weeks, y=inv, name="Запас", line=dict(color="#2ca02c")))
    fig.add_trace(go.Scatter(x=weeks, y=bl, name="Дефицит", line=dict(color="#d62728")))
    fig.update_layout(title=f"{label}: запасы и дефицит", xaxis_title="Неделя", height=350)
    return fig


def cumulative_costs_chart(result: sim.SimulationResult) -> go.Figure:
    fig = go.Figure()
    _add_phase_bands(fig)
    for name in sim.ECHELON_NAMES:
        weeks = [r.week for r in result.weeks]
        costs = [r.cumulative_costs[name] for r in result.weeks]
        fig.add_trace(go.Scatter(
            x=weeks, y=costs,
            name=sim.ECHELON_LABELS[name],
        ))
    fig.update_layout(title="Накопленные затраты", xaxis_title="Неделя", yaxis_title="руб.", height=400)
    return fig


def whip_bar_chart(result: sim.SimulationResult) -> go.Figure:
    names = [sim.ECHELON_LABELS[e] for e in sim.ECHELON_NAMES]
    whips = [result.metrics["echelons"][e]["whip_index"] for e in sim.ECHELON_NAMES]
    fig = go.Figure(go.Bar(x=names, y=whips, marker_color=[c for _, _, c in ECHELONS[1:]]))
    fig.update_layout(title="Индекс хлыста по звеньям", yaxis_title="Var(заказы)/Var(спрос)", height=350)
    return fig


def scatter_incoming_order(lpr_df: pd.DataFrame, echelon: str) -> go.Figure:
    d = lpr_df[lpr_df.echelon == echelon]
    maxv = max(d.incoming.max(), d.order.max()) * 1.1
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d.incoming, y=d.order, mode="markers",
        name=sim.ECHELON_LABELS[echelon],
    ))
    fig.add_trace(go.Scatter(
        x=[0, maxv], y=[0, maxv], mode="lines",
        name="y=x", line=dict(dash="dash", color="gray"),
    ))
    fig.update_layout(
        title=f"{sim.ECHELON_LABELS[echelon]}: входящий → заказ",
        xaxis_title="Входящий", yaxis_title="Заказ", height=320,
    )
    return fig


def mae_comparison_bar(df: pd.DataFrame, cols: List[str], title: str) -> go.Figure:
    fig = go.Figure()
    x = list(range(len(df)))
    w = 0.8 / len(cols)
    for i, col in enumerate(cols):
        fig.add_trace(go.Bar(
            x=[xi + (i - len(cols) / 2) * w for xi in x],
            y=df[col],
            name=col,
            width=w,
        ))
    fig.update_layout(
        title=title,
        xaxis=dict(tickvals=x, ticktext=df.iloc[:, 0].tolist()),
        yaxis_title="MAE",
        barmode="overlay",
        height=400,
    )
    return fig


def fact_vs_model_chart(pred_df: pd.DataFrame, echelon: str) -> go.Figure:
    sub = pred_df[pred_df.echelon == echelon]
    fig = go.Figure()
    _add_phase_bands(fig)
    fig.add_trace(go.Scatter(x=sub.week, y=sub["факт"], name="Факт", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=sub.week, y=sub["§8.4"], name="§8.4", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=sub.week, y=sub["§10"], name="§10", line=dict(dash="dash")))
    fig.update_layout(
        title=f"{sim.ECHELON_LABELS[echelon]}: факт vs модель",
        xaxis_title="Неделя", yaxis_title="Заказ", height=350,
    )
    return fig


def residual_chart(pred_df: pd.DataFrame, echelon: str) -> go.Figure:
    sub = pred_df[pred_df.echelon == echelon]
    resid = sub["факт"] - sub["§10"]
    fig = go.Figure()
    _add_phase_bands(fig)
    fig.add_trace(go.Bar(x=sub.week, y=resid, name="остаток"))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title=f"{sim.ECHELON_LABELS[echelon]}: остаток (факт − §10)",
        xaxis_title="Неделя", height=300,
    )
    return fig


def info_delay_sweep_chart(sweep_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=sweep_df["info_delay"], y=sweep_df["total_cost"], name="Затраты", mode="lines+markers"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=sweep_df["info_delay"], y=sweep_df["whip_factory"], name="Хлыст завод", mode="lines+markers"),
        secondary_y=True,
    )
    fig.update_layout(title="Sweep info_delay", height=400)
    fig.update_yaxes(title_text="Затраты, руб.", secondary_y=False)
    fig.update_yaxes(title_text="Хлыст завод", secondary_y=True)
    return fig


def scenario_comparison_chart(results: Dict[str, sim.SimulationResult]) -> go.Figure:
    rows = []
    for name, res in results.items():
        rows.append({
            "scenario": name,
            "cost": res.metrics["total_cost"],
            "whip_factory": res.metrics["echelons"]["factory"]["whip_index"],
        })
    df = pd.DataFrame(rows)
    fig = go.Figure(go.Bar(x=df["scenario"], y=df["cost"], name="Затраты"))
    fig.update_layout(title="Сравнение сценариев: затраты цепи", height=400)
    return fig


def monte_carlo_histogram(totals: List[float]) -> go.Figure:
    fig = go.Figure(go.Histogram(x=totals, nbinsx=30))
    fig.update_layout(title="Монте-Карло: распределение затрат", xaxis_title="руб.", height=350)
    return fig


def beta_by_phase_heatmap(phase_df: pd.DataFrame) -> go.Figure:
    pivot = phase_df.pivot_table(index="ЛПР", columns="Фаза", values="β(деф)", aggfunc="first")
    phase_order = [p[2] for p in PHASES[:3]]
    pivot = pivot[[c for c in phase_order if c in pivot.columns]]
    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="RdYlGn_r",
    ))
    fig.update_layout(title="β(дефицит) по фазам", height=300)
    return fig


PHASE_COLORS = {"Стабильность": "#2ca02c", "Дефицит": "#d62728", "Затоваривание": "#1f77b4"}


def dual_mae_bar(df: pd.DataFrame, col_a: str, col_b: str, label_a: str, label_b: str, title: str) -> go.Figure:
    fig = go.Figure()
    x = list(range(len(df)))
    fig.add_trace(go.Bar(x=[i - 0.2 for i in x], y=df[col_a], name=label_a, marker_color="#aec7e8", width=0.35))
    fig.add_trace(go.Bar(x=[i + 0.2 for i in x], y=df[col_b], name=label_b, marker_color="#2ca02c", width=0.35))
    fig.update_layout(
        title=title,
        xaxis=dict(tickvals=x, ticktext=df["ЛПР"].tolist()),
        yaxis_title="MAE",
        height=380,
    )
    return fig


def triple_mae_bar(df: pd.DataFrame, cols: List[str], labels: List[str], title: str) -> go.Figure:
    fig = go.Figure()
    x = list(range(len(df)))
    w = 0.25
    colors = ["#aec7e8", "#ff7f0e", "#2ca02c"]
    for i, (col, lab) in enumerate(zip(cols, labels)):
        fig.add_trace(go.Bar(
            x=[xi + (i - 1) * w for xi in x],
            y=df[col],
            name=lab,
            marker_color=colors[i % len(colors)],
            width=w,
        ))
    fig.update_layout(
        title=title,
        xaxis=dict(tickvals=x, ticktext=df["ЛПР"].tolist()),
        yaxis_title="MAE заказов",
        barmode="overlay",
        height=420,
    )
    return fig


def order_incoming_ratio_chart(piecewise_all: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, cols=2, subplot_titles=[sim.ECHELON_LABELS[e] for e in sim.ECHELON_NAMES])
    for i, echelon in enumerate(sim.ECHELON_NAMES):
        row, col = i // 2 + 1, i % 2 + 1
        sub = piecewise_all[piecewise_all.echelon == echelon]
        ratio = sub["факт"] / sub["incoming"].replace(0, np.nan)
        fig.add_trace(
            go.Scatter(x=sub["week"], y=ratio, mode="lines+markers", marker=dict(size=4), name=echelon, showlegend=False),
            row=row, col=col,
        )
        fig.add_hline(y=1.0, line_dash="dash", line_color="#333", row=row, col=col)
    fig.update_layout(title="Отношение заказ/входящий (>1 — перестраховка)", height=520)
    fig.update_xaxes(title_text="Неделя")
    fig.update_yaxes(title_text="заказ / входящий")
    return fig


def phase_colored_scatter_grid(piecewise_all: pd.DataFrame) -> go.Figure:
    from supply_lab.constants import PHASE_DEFS
    fig = make_subplots(rows=2, cols=2, subplot_titles=[sim.ECHELON_LABELS[e] for e in sim.ECHELON_NAMES])
    for i, echelon in enumerate(sim.ECHELON_NAMES):
        row, col = i // 2 + 1, i % 2 + 1
        sub = piecewise_all[piecewise_all.echelon == echelon]
        for w0, w1, pname in PHASE_DEFS:
            s = sub[(sub.week >= w0) & (sub.week <= w1)]
            fig.add_trace(
                go.Scatter(
                    x=s["incoming"], y=s["факт"], mode="markers",
                    name=pname if i == 0 else None,
                    marker=dict(color=PHASE_COLORS[pname], size=8),
                    showlegend=(i == 0),
                ),
                row=row, col=col,
            )
        lim = max(sub["incoming"].max(), sub["факт"].max(), 5) * 1.1
        fig.add_trace(
            go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(dash="dash", color="gray"), showlegend=False),
            row=row, col=col,
        )
    fig.update_layout(title="Стратегия по фазам: сдвиг облака = смена поведения", height=560)
    return fig


def adaptive_trajectory_chart(
    adaptive_all: pd.DataFrame,
    adaptive_summary: pd.DataFrame,
    echelon: str,
) -> go.Figure:
    sub = adaptive_all[adaptive_all.echelon == echelon]
    row = adaptive_summary[adaptive_summary.echelon == echelon].iloc[0]
    fig = go.Figure()
    _add_phase_bands(fig)
    fig.add_trace(go.Scatter(x=sub.week, y=sub["факт"], name="Факт", mode="lines+markers", line=dict(color="#222", width=2)))
    fig.add_trace(go.Scatter(
        x=sub.week, y=sub["адаптивная"], name=f"Адаптив. (MAE={row['MAE адаптив.']})",
        line=dict(color="#2ca02c", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=sub.week, y=sub["единая §8.4"], name="Единая §8.4",
        line=dict(color="#1f77b4", dash="dash"),
    ))
    br_str = row["разрывы"]
    if br_str != "нет (1 этап)":
        for part in br_str.split(", "):
            b = int(part.replace("после нед. ", ""))
            fig.add_vline(x=b + 0.5, line_dash="dot", line_color="#9467bd")
    fig.update_layout(
        title=f"{sim.ECHELON_LABELS[echelon]}: факт vs адаптивная модель (§13)",
        xaxis_title="Неделя", yaxis_title="Заказ", height=360,
    )
    return fig


def stability_comparison_chart(exp_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=exp_df["Условие"], y=exp_df["Устойчивость цепи"], name="Устойчивость цепи", marker_color="#2ca02c"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=exp_df["Условие"], y=exp_df["Затраты цепи"], name="Затраты", mode="lines+markers", line=dict(color="#d62728")),
        secondary_y=True,
    )
    fig.update_layout(title="Эксперименты устойчивости: коэфф. vs затраты", height=420, xaxis_tickangle=-25)
    fig.update_yaxes(title_text="Устойчивость цепи (гарм. среднее 1/хлыст)", secondary_y=False)
    fig.update_yaxes(title_text="Затраты, руб.", secondary_y=True)
    return fig


def stability_echelon_chart(stab_df: pd.DataFrame, metric: str = "Коэфф. устойчивости") -> go.Figure:
    fig = go.Figure(go.Bar(
        x=stab_df["Звено"],
        y=stab_df[metric],
        marker_color=[c for _, _, c in ECHELONS[1:]],
    ))
    fig.update_layout(title=f"{metric} по звеньям", yaxis_title=metric, height=340)
    return fig


def stability_whip_comparison_chart(exp_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=exp_df["Условие"],
        y=exp_df["Хлыст завод"],
        marker_color="#d62728",
    ))
    fig.update_layout(
        title="Индекс хлыста на заводе по сценариям",
        yaxis_title="Var(заказы)/Var(спрос)",
        height=380,
        xaxis_tickangle=-25,
    )
    return fig


_STRATEGY_COLORS = {
    "pass_through": "#1f77b4",
    "catalog_best": "#ff7f0e",
    "opt_linear": "#2ca02c",
    "lpr_10": "#d62728",
    "fact_replay": "#9467bd",
}

_STRATEGY_NAMES = {
    "pass_through": "Pass-through",
    "catalog_best": "Лучший перебор",
    "opt_linear": "Опт. линейная",
    "lpr_10": "ЛПР §10 (модель)",
    "fact_replay": "Факт игры (replay)",
}


def strategy_cost_comparison_bar(
    comparison: pd.DataFrame,
    strategies: Optional[List[str]] = None,
    highlight: str = "lpr_10",
) -> go.Figure:
    strategies = strategies or ["pass_through", "catalog_best", "opt_linear", "lpr_10"]
    fig = go.Figure()
    x = list(range(len(comparison)))
    n = len(strategies)
    w = 0.8 / n
    for i, s in enumerate(strategies):
        if s not in comparison.columns:
            continue
        vals = comparison[s].values.astype(float)
        mask = ~np.isnan(vals)
        fig.add_trace(go.Bar(
            x=[xi + (i - (n - 1) / 2) * w for xi in np.where(mask)[0]],
            y=vals[mask],
            name=_STRATEGY_NAMES.get(s, s),
            marker_color=_STRATEGY_COLORS.get(s, "#888"),
            width=w,
            opacity=1.0 if s == highlight else 0.85,
        ))
    fig.update_layout(
        title="Сравнение стратегий vs модель ЛПР (§10)",
        xaxis=dict(tickvals=x, ticktext=comparison["demand_label"].tolist()),
        yaxis_title="Затраты цепи за 52 нед., руб.",
        barmode="overlay",
        height=480,
        xaxis_tickangle=-25,
    )
    return fig


def strategy_cost_ratio_bar(comparison: pd.DataFrame) -> go.Figure:
    df = comparison.copy()
    df["§10 / PT"] = df["lpr_10"] / df["pass_through"]
    df["§10 / опт."] = df["lpr_10"] / df["opt_linear"]
    fig = go.Figure()
    x = list(range(len(df)))
    fig.add_trace(go.Bar(x=[i - 0.18 for i in x], y=df["§10 / PT"], name="§10 ÷ Pass-through", marker_color="#d62728"))
    fig.add_trace(go.Bar(x=[i + 0.18 for i in x], y=df["§10 / опт."], name="§10 ÷ Опт. линейная", marker_color="#ff9896"))
    fig.add_hline(y=1, line_dash="dash", line_color="#333")
    fig.update_layout(
        title="Насколько модель ЛПР (§10) дороже рациональных стратегий",
        xaxis=dict(tickvals=x, ticktext=df["demand_label"].tolist()),
        yaxis_title="Кратность затрат",
        barmode="overlay",
        height=400,
        xaxis_tickangle=-25,
    )
    return fig


WEEKLY_METRICS = {
    "orders": ("Заказы", "order", "ед."),
    "week_cost": ("Затраты за неделю", "week_cost", "руб."),
    "cumulative_cost": ("Накопленные затраты", "cumulative_cost", "руб."),
    "inventory": ("Запас", "inventory", "ед."),
    "backlog": ("Дефицит", "backlog", "ед."),
    "chain_week_cost": ("Затраты цепи за неделю", "chain_week_cost", "руб."),
    "chain_cumulative_cost": ("Накопленные затраты цепи", "chain_cumulative_cost", "руб."),
}

_WEEKLY_COLORS = {
    "Pass-through": "#1f77b4",
    "Лучший перебор": "#ff7f0e",
    "Опт. линейная": "#2ca02c",
    "ЛПР §10 (модель)": "#d62728",
    "Факт игры (replay)": "#9467bd",
}


def flexible_weekly_chart(
    orders_df: pd.DataFrame,
    costs_df: pd.DataFrame,
    demand_label: str,
    strategies: Sequence[str],
    metric_key: str = "orders",
    scope: str = "chain",
    echelon: str = "distributor",
    show_demand: bool = True,
    title: str = "",
) -> go.Figure:
    """
    Универсальный график по понедельным данным.
    scope: chain | echelon | all_echelons
    """
    if metric_key not in WEEKLY_METRICS:
        raise ValueError(f"Unknown metric: {metric_key}")
    metric_title, col, yunit = WEEKLY_METRICS[metric_key]
    chain_metrics = {"chain_week_cost", "chain_cumulative_cost"}

    if scope == "all_echelons":
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[sim.ECHELON_LABELS[e] for e in sim.ECHELON_NAMES],
            shared_xaxes=True,
        )
        for i, e in enumerate(sim.ECHELON_NAMES):
            row, col_idx = i // 2 + 1, i % 2 + 1
            _add_weekly_traces(
                fig, orders_df, costs_df, demand_label, strategies,
                metric_key, col, e, row=row, col_idx=col_idx,
                show_demand=show_demand and e == "retail" and metric_key == "orders",
            )
        fig.update_layout(height=620, title=title or f"{metric_title} — {demand_label}")
        fig.update_xaxes(title_text="Неделя", row=2, col=1)
        fig.update_xaxes(title_text="Неделя", row=2, col=2)
        return fig

    fig = go.Figure()
    if scope == "chain" and metric_key in chain_metrics:
        sub = costs_df[costs_df.demand_label == demand_label]
        for strat in strategies:
            s = sub[sub.strategy == strat].drop_duplicates("week").sort_values("week")
            if s.empty:
                continue
            fig.add_trace(go.Scatter(
                x=s.week, y=s[col],
                name=strat,
                line=dict(color=_WEEKLY_COLORS.get(strat, "#333"), width=2.2 if "§10" in strat else 1.6),
            ))
    elif scope == "echelon":
        _add_weekly_traces(
            fig, orders_df, costs_df, demand_label, strategies,
            metric_key, col, echelon, show_demand=show_demand and metric_key == "orders",
        )
    else:
        raise ValueError(f"Invalid scope/metric: {scope}/{metric_key}")

    _add_phase_bands(fig)
    fig.update_layout(
        title=title or f"{metric_title} — {demand_label}",
        xaxis_title="Неделя",
        yaxis_title=yunit,
        height=450,
    )
    return fig


def _add_weekly_traces(
    fig,
    orders_df: pd.DataFrame,
    costs_df: pd.DataFrame,
    demand_label: str,
    strategies: Sequence[str],
    metric_key: str,
    col: str,
    echelon: str,
    row: Optional[int] = None,
    col_idx: Optional[int] = None,
    show_demand: bool = False,
) -> None:
    use_orders = metric_key in ("orders", "inventory", "backlog")
    for strat in strategies:
        if use_orders:
            sub = orders_df[
                (orders_df.demand_label == demand_label)
                & (orders_df.strategy == strat)
                & (orders_df.echelon == echelon)
            ].sort_values("week")
        else:
            sub = costs_df[
                (costs_df.demand_label == demand_label)
                & (costs_df.strategy == strat)
                & (costs_df.echelon == echelon)
            ].sort_values("week")
        if sub.empty:
            continue
        trace = go.Scatter(
            x=sub.week, y=sub[col],
            name=strat,
            line=dict(color=_WEEKLY_COLORS.get(strat, "#333"), width=2.2 if "§10" in strat else 1.6),
            showlegend=row is None or row == 1 and col_idx == 1,
        )
        if row is not None:
            fig.add_trace(trace, row=row, col=col_idx)
        else:
            fig.add_trace(trace)
    if show_demand and use_orders:
        d = orders_df[
            (orders_df.demand_label == demand_label) & (orders_df.echelon == echelon)
        ].drop_duplicates("week").sort_values("week")
        trace = go.Scatter(
            x=d.week, y=d.demand, name="Спрос",
            line=dict(color="#333", dash="dash", width=1.2),
        )
        if row is not None:
            fig.add_trace(trace, row=row, col=col_idx)
        else:
            fig.add_trace(trace)
