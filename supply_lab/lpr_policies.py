"""Политики заказа ЛПР для симуляции."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional

import numpy as np

import sim
from supply_lab.constants import INFO_DELAYS, PHASE_DEFS, PHASES


def _phase_name(week: int) -> str:
    for w0, w1, name, _ in PHASES:
        if w0 <= week <= w1:
            return name
    return PHASES[-1][2]


def _update_feature_histories(
    ctx: Dict[str, object],
    echelon: str,
    incoming: float,
    state: sim.EchelonState,
) -> Dict[str, float]:
    inc_hist: Dict[str, List[float]] = ctx.setdefault(
        "incoming_history", {e: [] for e in sim.ECHELON_NAMES}
    )
    bl_hist: Dict[str, List[float]] = ctx.setdefault(
        "backlog_history", {e: [] for e in sim.ECHELON_NAMES}
    )
    inc_hist[echelon].append(incoming)
    bl_hist[echelon].append(state.backlog)

    def ma(series: List[float], w: int) -> float:
        tail = series[-w:]
        return sum(tail) / len(tail) if tail else 0.0

    demand: List[float] = ctx["demand"]
    week = len(inc_hist[echelon])
    feats = {
        "incoming": incoming,
        "backlog": state.backlog,
        "inventory": state.inventory,
        "ma2_incoming": ma(inc_hist[echelon], 2),
        "ma3_incoming": ma(inc_hist[echelon], 3),
        "ma4_incoming": ma(inc_hist[echelon], 4),
        "ma2_backlog": ma(bl_hist[echelon], 2),
        "ma3_backlog": ma(bl_hist[echelon], 3),
        "ma4_backlog": ma(bl_hist[echelon], 4),
        "spike": incoming - ma(inc_hist[echelon], 3),
        "net_need": incoming + state.backlog - state.inventory,
        "max_in_ma3": max(incoming, ma(inc_hist[echelon], 3)),
    }
    echelon_cfg = ctx.get("echelon_configs", {}).get(echelon, {})
    delay = int(echelon_cfg.get("delay", ctx.get("info_delay", 0)))
    idx = max(0, week - 1 - delay)
    feats["visible_demand"] = demand[idx] if idx < len(demand) else demand[-1]
    for d in INFO_DELAYS:
        idx_d = max(0, week - 1 - d)
        feats[f"demand_d{d}"] = demand[idx_d] if idx_d < len(demand) else demand[-1]
    return feats


def _linear_from_features(feats: Dict[str, float], feature_cols: List[str], coefs: List[float]) -> float:
    val = 0.0
    for col, c in zip(feature_cols, coefs):
        if col == "const":
            val += c
        else:
            val += c * feats.get(col, 0.0)
    return max(0.0, val)


def _linear_84(feats: Dict[str, float], coef: List[float]) -> float:
    return max(0.0, (
        coef[0] * feats["incoming"]
        + coef[1] * feats["backlog"]
        + coef[2] * feats["ma3_incoming"]
        + coef[3]
    ))


def make_linear_policy(echelon: str, feature_cols: List[str], coefs: List[float], delay: int = 0):
    def policy(week, ech, incoming, state, ctx):
        if ech != echelon:
            return sim.policy_pass_through(week, ech, incoming, state, ctx)
        feats = _update_feature_histories(ctx, echelon, incoming, state)
        cols = list(feature_cols)
        if "visible_demand" in cols:
            feats["visible_demand"] = feats.get(f"demand_d{delay}", feats["visible_demand"])
        return _linear_from_features(feats, cols, coefs)
    return policy


def make_fitted_84_policy(echelon: str, alpha: float, beta: float, delta: float, gamma: float):
    coef = [alpha, beta, delta, gamma]

    def policy(week, ech, incoming, state, ctx):
        if ech != echelon:
            return sim.policy_pass_through(week, ech, incoming, state, ctx)
        feats = _update_feature_histories(ctx, echelon, incoming, state)
        return _linear_84(feats, coef)

    return policy


def make_phase_fixed_policy(echelon: str, phase_coefs: Dict[str, List[float]]):
    def policy(week, ech, incoming, state, ctx):
        if ech != echelon:
            return sim.policy_pass_through(week, ech, incoming, state, ctx)
        pname = _phase_name(week)
        coef = phase_coefs.get(pname, list(phase_coefs.values())[0])
        feats = _update_feature_histories(ctx, echelon, incoming, state)
        return _linear_84(feats, coef)

    return policy


def make_phase_adaptive_policy(echelon: str, breakpoints: List[int], segments: List[dict]):
    breaks = sorted(int(b) for b in breakpoints)

    def segment_for_week(week: int) -> List[float]:
        for seg in segments:
            w0, w1 = [int(x) for x in seg["недели"].split("–")]
            if w0 <= week <= w1:
                return seg["coef"]
        return segments[-1]["coef"]

    def policy(week, ech, incoming, state, ctx):
        if ech != echelon:
            return sim.policy_pass_through(week, ech, incoming, state, ctx)
        coef = segment_for_week(week)
        feats = _update_feature_histories(ctx, echelon, incoming, state)
        return _linear_84(feats, coef)

    return policy


def make_info_delay_policy(echelon: str, delay: int):
    def policy(week, ech, incoming, state, ctx):
        if delay == 0:
            return max(0.0, incoming)
        if ech == "retail":
            return max(0.0, incoming)
        feats = _update_feature_histories(ctx, echelon, incoming, state)
        return max(0.0, feats.get(f"demand_d{delay}", incoming))
    return policy


def resolve_policy_for_echelon(echelon: str, cfg: dict, fitting_bundle=None) -> sim.PolicyFn:
    ptype = cfg.get("type", "pass_through")

    if ptype == "pass_through":
        return sim.policy_pass_through
    if ptype == "deficit_k":
        k = float(cfg.get("k", 1.0))

        def policy(week, ech, incoming, state, ctx):
            kk = float(ctx.get("echelon_configs", {}).get(ech, {}).get("k", ctx.get("k", k)))
            return max(0.0, incoming + kk * state.backlog)

        return policy
    if ptype == "moving_avg":
        window = int(cfg.get("window", 3))

        def policy(week, ech, incoming, state, ctx):
            w = int(ctx.get("echelon_configs", {}).get(ech, {}).get("window", ctx.get("window", window)))
            return sim.policy_moving_average(week, ech, incoming, state, {**ctx, "window": w})

        return policy
    if ptype == "shared_demand":
        return sim.policy_shared_demand
    if ptype == "info_delay":
        delay = int(cfg.get("delay", 0))
        return make_info_delay_policy(echelon, delay)
    if ptype == "replay_actual":
        return sim.policy_replay_actual

    if ptype == "custom_linear":
        feats = cfg.get("features", ["incoming", "backlog", "ma3_incoming", "const"])
        coefs = cfg.get("coefs", [0, 1, 0, 0])
        delay = int(cfg.get("delay", 0))
        return make_linear_policy(echelon, feats, coefs, delay)

    if ptype == "phase_fixed":
        phase_coefs = cfg.get("phase_coefs", {})
        return make_phase_fixed_policy(echelon, phase_coefs)

    if ptype == "phase_adaptive":
        segments = cfg.get("segments", [])
        breaks = cfg.get("breaks", [])
        return make_phase_adaptive_policy(echelon, breaks, segments)

    if fitting_bundle is None:
        raise ValueError(f"fitting_bundle required for policy type {ptype}")

    if ptype == "fitted_84":
        if "α" in cfg:
            return make_fitted_84_policy(echelon, cfg["α"], cfg["β"], cfg["δ"], cfg["γ"])
        row = fitting_bundle.fit_m4.set_index("echelon").loc[echelon]
        return make_fitted_84_policy(
            echelon, row["α"], row["β"], row["δ (MA₃)"], row["γ"]
        )

    if ptype == "fitted_9":
        row = fitting_bundle.personal_df.set_index("echelon").loc[echelon]
        feats = row["features"] if "features" in row else None
        if feats is None:
            from supply_lab.constants import FORMULA_FEATURES
            feats = FORMULA_FEATURES[row["Формула"]]
        delay = int(row["Задержка спроса, нед."])
        d = fitting_bundle.lpr_enriched[fitting_bundle.lpr_enriched.echelon == echelon]
        from supply_lab.lpr_fitting import fit_with_coefficients
        _, coef_map = fit_with_coefficients(
            d.assign(visible_demand=d[f"demand_d{delay}"]) if "visible_demand" in feats else d,
            feats,
        )
        if feats == ["incoming", "backlog"]:
            k = coef_map["k (дефицит)"]

            def policy_k(week, ech, incoming, state, ctx):
                if ech != echelon:
                    return sim.policy_pass_through(week, ech, incoming, state, ctx)
                return max(0.0, incoming + k * state.backlog)

            return policy_k
        coefs = []
        for f in feats:
            if f == "const":
                coefs.append(coef_map["своб. член"])
            else:
                label = "спрос" if f == "visible_demand" else None
                if label:
                    coefs.append(coef_map[label])
                else:
                    from supply_lab.constants import FEATURE_RU
                    coefs.append(coef_map[FEATURE_RU.get(f, f)])
        return make_linear_policy(echelon, feats, coefs, delay)

    if ptype == "fitted_10":
        row = fitting_bundle.exhaust_best_df.set_index("echelon").loc[echelon]
        feats = row["feature_list"]
        delay = int(row["Задержка"])
        d = fitting_bundle.exhaust_df[fitting_bundle.exhaust_df.echelon == echelon]
        from supply_lab.lpr_fitting import fit_with_coefficients
        dd = d.copy()
        if "visible_demand" in feats:
            dd["visible_demand"] = dd[f"demand_d{delay}"]
        _, coef_map = fit_with_coefficients(dd, feats)
        if feats == ["incoming", "backlog"]:
            k = coef_map["k (дефицит)"]

            def policy_k10(week, ech, incoming, state, ctx):
                if ech != echelon:
                    return sim.policy_pass_through(week, ech, incoming, state, ctx)
                return max(0.0, incoming + k * state.backlog)

            return policy_k10
        coefs = []
        for f in feats:
            if f == "const":
                coefs.append(coef_map["своб. член"])
            else:
                from supply_lab.constants import FEATURE_RU
                label = "спрос" if f == "visible_demand" else FEATURE_RU.get(f, f)
                coefs.append(coef_map[label])
        return make_linear_policy(echelon, feats, coefs, delay)

    raise ValueError(f"Unknown policy type: {ptype}")


def build_policies(
    echelon_configs: Dict[str, dict],
    fitting_bundle=None,
) -> Dict[str, sim.PolicyFn]:
    return {
        e: resolve_policy_for_echelon(e, echelon_configs.get(e, {"type": "pass_through"}), fitting_bundle)
        for e in sim.ECHELON_NAMES
    }


def rotate_echelon_configs(configs: Dict[str, dict]) -> Dict[str, dict]:
    names = list(sim.ECHELON_NAMES)
    values = [deepcopy(configs.get(n, {"type": "pass_through"})) for n in names]
    rotated = values[-1:] + values[:-1]
    return {n: c for n, c in zip(names, rotated)}


def default_echelon_configs(policy_type: str = "fitted_10") -> Dict[str, dict]:
    return {e: {"type": policy_type} for e in sim.ECHELON_NAMES}
