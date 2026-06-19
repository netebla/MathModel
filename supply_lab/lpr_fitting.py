"""Подгонка моделей поведения ЛПР (§7–§11)."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import sim
from supply_lab.constants import (
    ECHELON_FORMULAS,
    FEATURE_LABELS,
    FEATURE_RU,
    FORMULA_FEATURES,
    INFO_DELAYS,
    MA_WINDOWS_EX,
)
from supply_lab.lpr_dataset import build_lpr_dataset, enrich_with_demand_delay
from supply_lab.metrics import mae_by_echelon, mae_vec, order_mae


@dataclass
class FittingBundle:
    """Результаты полного пайплайна подгонки."""

    fact_replay: sim.SimulationResult
    lpr_df: pd.DataFrame
    lpr_enriched: pd.DataFrame
    demand_series: List[float]
    section7: pd.DataFrame
    fit_m1: pd.DataFrame
    fit_m2: pd.DataFrame
    fit_m3: pd.DataFrame
    fit_m4: pd.DataFrame
    personal_df: pd.DataFrame
    exhaust_df: pd.DataFrame
    exhaust_best_df: pd.DataFrame
    exhaust_top3: Dict
    bounds_df: pd.DataFrame
    pred_weekly: List[pd.DataFrame] = field(default_factory=list)


def fit_k_for_echelon(
    echelon: str,
    k: float,
    demand: List[float],
    actual_orders: Dict[str, List[float]],
) -> float:
    res = sim.simulate(demand, sim.policy_deficit_aggressive, params={"k": k})
    actual = actual_orders[echelon]
    pred = [w.orders[echelon] for w in res.weeks]
    return float(np.mean(np.abs(np.array(actual) - np.array(pred))))


def fit_section7(xlsx: Path) -> Tuple[pd.DataFrame, List[float], Dict[str, List[float]]]:
    demand = sim.load_demand_from_xlsx(xlsx)
    actual_orders = sim.load_actual_orders_from_xlsx(xlsx)
    fit_rows = []
    for echelon in sim.ECHELON_NAMES:
        opt = minimize_scalar(
            lambda k, e=echelon: fit_k_for_echelon(e, k, demand, actual_orders),
            bounds=(0, 3),
            method="bounded",
        )
        fit_rows.append({
            "echelon": echelon,
            "Звено": sim.ECHELON_LABELS[echelon],
            "k*": round(opt.x, 2),
            "MAE заказов": round(opt.fun, 2),
        })
    return pd.DataFrame(fit_rows), demand, actual_orders


def _fit_m1(lpr_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for echelon in sim.ECHELON_NAMES:
        d = lpr_df[lpr_df.echelon == echelon]
        residual = d.order - d.incoming
        x = d.backlog.values
        k = max(0.0, np.dot(x, residual) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
        pred = np.maximum(0, d.incoming + k * d.backlog)
        rows.append({
            "echelon": echelon,
            "Звено": sim.ECHELON_LABELS[echelon],
            "k": round(k, 3),
            "MAE": round(order_mae(d.order, pred), 2),
        })
    return pd.DataFrame(rows)


def _fit_m2(lpr_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for echelon in sim.ECHELON_NAMES:
        d = lpr_df[lpr_df.echelon == echelon]
        X = np.column_stack([d.incoming, d.backlog, np.ones(len(d))])
        coef, _, _, _ = np.linalg.lstsq(X, d.order, rcond=None)
        pred = np.maximum(0, X @ coef)
        rows.append({
            "echelon": echelon,
            "Звено": sim.ECHELON_LABELS[echelon],
            "α": round(coef[0], 3),
            "β": round(coef[1], 3),
            "c": round(coef[2], 3),
            "MAE": round(order_mae(d.order, pred), 2),
        })
    return pd.DataFrame(rows)


def _fit_m3(lpr_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for echelon in sim.ECHELON_NAMES:
        d = lpr_df[lpr_df.echelon == echelon]
        X = np.column_stack([d.incoming, d.backlog, d.inventory, np.ones(len(d))])
        coef, _, _, _ = np.linalg.lstsq(X, d.order, rcond=None)
        pred = np.maximum(0, X @ coef)
        rows.append({
            "echelon": echelon,
            "Звено": sim.ECHELON_LABELS[echelon],
            "α": round(coef[0], 3),
            "β": round(coef[1], 3),
            "γ": round(coef[2], 3),
            "c": round(coef[3], 3),
            "MAE": round(order_mae(d.order, pred), 2),
        })
    return pd.DataFrame(rows)


def _fit_m4(lpr_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for echelon in sim.ECHELON_NAMES:
        d = lpr_df[lpr_df.echelon == echelon]
        X = np.column_stack([d.incoming, d.backlog, d.ma3_incoming, np.ones(len(d))])
        coef, _, _, _ = np.linalg.lstsq(X, d.order, rcond=None)
        pred = np.maximum(0, X @ coef)
        rows.append({
            "echelon": echelon,
            "Звено": sim.ECHELON_LABELS[echelon],
            "α": round(coef[0], 3),
            "β": round(coef[1], 3),
            "δ (MA₃)": round(coef[2], 3),
            "γ": round(coef[3], 3),
            "MAE": round(order_mae(d.order, pred), 2),
        })
    return pd.DataFrame(rows)


def fit_linear_policy(d: pd.DataFrame, features: List[str], visible_col: str):
    if features == ["incoming", "backlog"]:
        x = d.backlog.values
        y = (d.order - d.incoming).values
        k = max(0.0, np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
        pred = np.maximum(0, d.incoming + k * d.backlog)
        return pred, {"k": round(float(k), 3)}

    cols, names = [], []
    for feat in features:
        if feat == "const":
            cols.append(np.ones(len(d)))
            names.append("c")
        elif feat == "visible_demand":
            cols.append(d[visible_col].values)
            names.append("ε(спрос)")
        else:
            cols.append(d[feat].values)
            names.append(FEATURE_LABELS.get(feat, feat))
    X = np.column_stack(cols)
    coef, _, _, _ = np.linalg.lstsq(X, d.order, rcond=None)
    pred = np.maximum(0, X @ coef)
    params = {names[i]: round(float(coef[i]), 3) for i in range(len(names))}
    return pred, params


def select_best_policy(lpr_enriched: pd.DataFrame) -> pd.DataFrame:
    personalized = []
    for echelon in sim.ECHELON_NAMES:
        base = lpr_enriched[lpr_enriched.echelon == echelon]
        delays = [0] if echelon == "retail" else INFO_DELAYS
        best = None
        for formula_name in ECHELON_FORMULAS[echelon]:
            features = FORMULA_FEATURES[formula_name]
            for delay in delays:
                visible_col = f"demand_d{delay}"
                pred, params = fit_linear_policy(base, features, visible_col)
                mae = order_mae(base.order, pred)
                if best is None or mae < best["mae"]:
                    best = {
                        "echelon": echelon,
                        "formula": formula_name,
                        "delay": delay,
                        "mae": mae,
                        "params": params,
                        "features": features,
                    }
        param_str = ", ".join(f"{k}={v}" for k, v in best["params"].items())
        personalized.append({
            "Звено": sim.ECHELON_LABELS[echelon],
            "echelon": echelon,
            "Формула": best["formula"],
            "Задержка спроса, нед.": best["delay"],
            "MAE": round(best["mae"], 2),
            "Параметры": param_str,
            "features": best["features"],
        })
    return pd.DataFrame(personalized)


def build_exhaust_features(fact_result: sim.SimulationResult, demand_series) -> pd.DataFrame:
    rows = []
    incoming_hist = {e: [] for e in sim.ECHELON_NAMES}
    backlog_hist = {e: [] for e in sim.ECHELON_NAMES}
    demand = list(demand_series)

    for wr in fact_result.weeks:
        w = wr.week
        for echelon in sim.ECHELON_NAMES:
            from supply_lab.constants import INCOMING_KEY
            key = INCOMING_KEY[echelon]
            incoming = wr.demand if key == "demand" else wr.orders[key]
            incoming_hist[echelon].append(incoming)
            backlog_hist[echelon].append(wr.backlogs[echelon])

            row = {
                "week": w,
                "echelon": echelon,
                "incoming": incoming,
                "backlog": wr.backlogs[echelon],
                "inventory": wr.inventories[echelon],
                "order": wr.orders[echelon],
            }
            for mw in MA_WINDOWS_EX:
                row[f"ma{mw}_incoming"] = np.mean(incoming_hist[echelon][-mw:])
                row[f"ma{mw}_backlog"] = np.mean(backlog_hist[echelon][-mw:])
            row["spike"] = incoming - row["ma3_incoming"]
            row["net_need"] = incoming + wr.backlogs[echelon] - wr.inventories[echelon]
            row["max_in_ma3"] = max(incoming, row["ma3_incoming"])
            for delay in INFO_DELAYS:
                idx = max(0, w - 1 - delay)
                row[f"demand_d{delay}"] = demand[idx]
            rows.append(row)
    return pd.DataFrame(rows)


def _fit_feature_cols(d: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    if feature_cols == ["incoming", "backlog"]:
        x = d.backlog.values
        y = (d.order - d.incoming).values
        k = max(0.0, np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
        return np.maximum(0, d.incoming + k * d.backlog)

    X = np.column_stack([
        np.ones(len(d)) if c == "const" else d[c].values
        for c in feature_cols
    ])
    coef, _, _, _ = np.linalg.lstsq(X, d.order, rcond=None)
    return np.maximum(0, X @ coef)


def build_formula_catalog():
    core = [
        "incoming", "backlog", "inventory", "spike", "net_need", "max_in_ma3",
        "ma2_incoming", "ma3_incoming", "ma4_incoming",
        "ma2_backlog", "ma3_backlog", "ma4_backlog",
    ]
    catalog = {}

    def add(name, feats, needs_delay=False):
        key = tuple(feats) + (needs_delay,)
        if key not in catalog:
            catalog[key] = (name, list(feats), needs_delay)

    add("F1: вх + k·деф", ["incoming", "backlog"])
    for f in core:
        add(f"1feat: {f}+c", [f, "const"])
    for a, b in itertools.combinations(core, 2):
        add(f"2feat: {a}+{b}+c", [a, b, "const"])
    for a, b, c in itertools.combinations(core, 3):
        add(f"3feat: {a}+{b}+{c}+c", [a, b, c, "const"])

    demand_feats = ["incoming", "backlog", "inventory", "ma3_incoming", "spike", "visible_demand"]
    for a, b in itertools.combinations(demand_feats, 2):
        add(f"d: {a}+{b}+c", [a, b, "const"], needs_delay=True)
    for a, b, c in itertools.combinations(demand_feats, 3):
        add(f"d: {a}+{b}+{c}+c", [a, b, c, "const"], needs_delay=True)
    for a, b, c, e in itertools.combinations(demand_feats, 4):
        add("d: 4feat+c", [a, b, c, e, "const"], needs_delay=True)
    add(
        "d: FULL5+c",
        ["incoming", "backlog", "inventory", "ma3_incoming", "visible_demand", "const"],
        True,
    )
    add(
        "d: FULL6+spike+c",
        ["incoming", "backlog", "inventory", "ma3_incoming", "spike", "visible_demand", "const"],
        True,
    )
    return list(catalog.values())


def exhaustive_search(
    exhaust_df: pd.DataFrame,
    catalog,
    personal_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict]:
    results = []
    top3 = {e: [] for e in sim.ECHELON_NAMES}

    for echelon in sim.ECHELON_NAMES:
        base = exhaust_df[exhaust_df.echelon == echelon].copy()
        delays = [0] if echelon == "retail" else INFO_DELAYS

        for name, feats, needs_delay in catalog:
            delay_list = delays if needs_delay or "visible_demand" in feats else [0]
            for delay in delay_list:
                d = base.copy()
                if "visible_demand" in feats:
                    d["visible_demand"] = d[f"demand_d{delay}"]
                try:
                    pred = _fit_feature_cols(d, feats)
                    err = order_mae(d.order, pred)
                except Exception:
                    continue
                rec = {
                    "echelon": echelon,
                    "formula": name,
                    "delay": delay,
                    "mae": err,
                    "features": ", ".join(feats),
                    "feature_list": list(feats),
                }
                top3[echelon].append(rec)

        top3[echelon] = sorted(top3[echelon], key=lambda r: r["mae"])[:5]
        best = top3[echelon][0]
        mae9 = float(personal_df.loc[personal_df.echelon == echelon, "MAE"].iloc[0])
        results.append({
            "Звено": sim.ECHELON_LABELS[echelon],
            "echelon": echelon,
            "§9 MAE": mae9,
            "§10 MAE": round(best["mae"], 2),
            "Δ vs §9": round(mae9 - best["mae"], 2),
            "Лучшая формула": best["formula"],
            "Задержка": best["delay"],
            "Признаки": best["features"],
            "feature_list": best["feature_list"],
        })

    return pd.DataFrame(results), top3


def fit_with_coefficients(d: pd.DataFrame, feature_cols: List[str]):
    if feature_cols == ["incoming", "backlog"]:
        x = d.backlog.values
        y = (d.order - d.incoming).values
        k = max(0.0, np.dot(x, y) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
        pred = np.maximum(0, d.incoming + k * d.backlog)
        return pred, {"k (дефицит)": k}

    coef_map = {}
    Xcols = []
    for c in feature_cols:
        if c == "const":
            Xcols.append(np.ones(len(d)))
            coef_map["своб. член"] = None
        else:
            Xcols.append(d[c].values)
            label = FEATURE_RU.get(c, c)
            if c == "visible_demand":
                label = "спрос"
            coef_map[label] = None
    X = np.column_stack(Xcols)
    coef, _, _, _ = np.linalg.lstsq(X, d.order, rcond=None)
    pred = np.maximum(0, X @ coef)
    for i, key in enumerate(coef_map):
        coef_map[key] = float(coef[i])
    return pred, coef_map


def template_from_features(feature_cols: List[str], delay: int = 0) -> str:
    labels = []
    for c in feature_cols:
        if c == "const":
            labels.append("γ")
        elif c == "visible_demand":
            labels.append(f"спрос(t−{delay})" if delay else "спрос")
        else:
            labels.append(FEATURE_RU.get(c, c))
    if feature_cols == ["incoming", "backlog"]:
        return "заказ = max(0, входящий + k·дефицит)"
    parts = [f"αᵢ·{lab}" if lab != "γ" else "γ" for lab in labels]
    return "заказ = max(0, " + " + ".join(parts) + ")"


def coeffs_pretty(coef_map: dict, indent: str = "  ") -> str:
    lines = []
    for name, val in coef_map.items():
        if name == "k (дефицит)":
            lines.append(f"{indent}k = {val:.3f}")
        else:
            lines.append(f"{indent}{name} = {val:+.3f}")
    return "\n".join(lines)


def formula_pretty(coef_map: dict, delay: int = 0) -> str:
    if "k (дефицит)" in coef_map:
        k = coef_map["k (дефицит)"]
        return f"заказ = max(0, входящий + {k:.3f}·дефицит)"
    terms = []
    for name, val in coef_map.items():
        if name == "своб. член":
            terms.append(f"{val:+.3f}")
        else:
            label = name
            if name == "спрос" and delay > 0:
                label = f"спрос(t−{delay})"
            terms.append(f"{val:+.3f}·{label}")
    body = "\n         ".join(terms).replace("+ -", "- ")
    return f"заказ = max(0,\n         {body})"


def predict_echelon_84(echelon: str, d: pd.DataFrame, fit_m4: pd.DataFrame) -> np.ndarray:
    r = fit_m4.set_index("echelon").loc[echelon]
    X = np.column_stack([d.incoming, d.backlog, d.ma3_incoming, np.ones(len(d))])
    return np.maximum(0, X @ [r["α"], r["β"], r["δ (MA₃)"], r["γ"]])


def predict_echelon_10(
    echelon: str,
    d: pd.DataFrame,
    feats: List[str],
    delay: int,
) -> np.ndarray:
    dd = d.copy()
    if "visible_demand" in feats:
        dd["visible_demand"] = dd[f"demand_d{delay}"]
    pred, _ = fit_with_coefficients(dd, feats)
    return pred


def compute_bounds(
    exhaust_df: pd.DataFrame,
    exhaust_best_df: pd.DataFrame,
    fit_m4: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
    pred_weekly = []
    bounds_list = []
    for echelon in sim.ECHELON_NAMES:
        row = exhaust_best_df.loc[exhaust_best_df.echelon == echelon].iloc[0]
        feats = row["feature_list"] if "feature_list" in row else [
            f.strip() for f in row["Признаки"].split(",")
        ]
        delay = int(row["Задержка"])
        d = exhaust_df[exhaust_df.echelon == echelon].sort_values("week")
        y = d["order"].values
        p84 = predict_echelon_84(echelon, d, fit_m4)
        p10 = predict_echelon_10(echelon, d, feats, delay)
        p10_round = np.round(p10)
        persist = np.r_[y[0], y[:-1]]

        resid10 = y - p10
        bounds_rows = {
            "ЛПР": sim.ECHELON_LABELS[echelon],
            "echelon": echelon,
            "MAE §10": mae_vec(y, p10),
            "MAE §8.4": mae_vec(y, p84),
            "MAE округл. §10": mae_vec(y, p10_round),
            "MAE «нед.−1»": mae_vec(y, persist),
            "σ остатка §10": float(np.std(resid10)),
            "R² §10": float(1 - np.sum(resid10**2) / np.sum((y - y.mean())**2)),
        }

        train = d[d.week <= 40]
        test = d[d.week > 40]
        if len(test) > 0:
            if "visible_demand" in feats:
                train = train.copy()
                test = test.copy()
                train["visible_demand"] = train[f"demand_d{delay}"]
                test["visible_demand"] = test[f"demand_d{delay}"]
            if feats == ["incoming", "backlog"]:
                x = train.backlog.values
                yy = (train.order - train.incoming).values
                k = max(0.0, np.dot(x, yy) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
                p_test = np.maximum(0, test.incoming + k * test.backlog)
            else:
                Xtr = np.column_stack([
                    np.ones(len(train)) if c == "const" else train[c].values for c in feats
                ])
                Xte = np.column_stack([
                    np.ones(len(test)) if c == "const" else test[c].values for c in feats
                ])
                coef, _, _, _ = np.linalg.lstsq(Xtr, train.order, rcond=None)
                p_test = np.maximum(0, Xte @ coef)
            bounds_rows["MAE OOS (41–52)"] = mae_vec(test.order, p_test)
        else:
            bounds_rows["MAE OOS (41–52)"] = float("nan")

        pred_weekly.append(pd.DataFrame({
            "week": d["week"].values,
            "echelon": echelon,
            "ЛПР": sim.ECHELON_LABELS[echelon],
            "факт": y,
            "§8.4": p84,
            "§10": p10,
        }))
        bounds_list.append(bounds_rows)

    bounds_df = pd.DataFrame(bounds_list)
    bounds_df["необъясн. дисп. %"] = (100 * (1 - bounds_df["R² §10"])).round(1)
    return bounds_df, pred_weekly


def compare_models_df(section7: pd.DataFrame, fit_m1, fit_m2, fit_m3, fit_m4) -> pd.DataFrame:
    section7_mae = dict(zip(sim.ECHELON_NAMES, section7["MAE заказов"]))
    return pd.DataFrame({
        "Звено": [sim.ECHELON_LABELS[e] for e in sim.ECHELON_NAMES],
        "7. Общее k (сим.)": [section7_mae[e] for e in sim.ECHELON_NAMES],
        "8.1 k×дефицит": mae_by_echelon(fit_m1),
        "8.2 α,β линейная": mae_by_echelon(fit_m2),
        "8.3 +запас": mae_by_echelon(fit_m3),
        "8.4 +MA₃": mae_by_echelon(fit_m4),
    })


def run_full_fitting(xlsx: Path | None = None) -> FittingBundle:
    path = xlsx or sim.DEFAULT_XLSX
    fact_replay = sim.make_fact_replay_scenario(path)
    lpr_df = build_lpr_dataset(fact_replay)
    demand_series = [wr.demand for wr in fact_replay.weeks]
    lpr_enriched = enrich_with_demand_delay(lpr_df, demand_series)

    section7, _, _ = fit_section7(path)
    fit_m1 = _fit_m1(lpr_df)
    fit_m2 = _fit_m2(lpr_df)
    fit_m3 = _fit_m3(lpr_df)
    fit_m4 = _fit_m4(lpr_df)
    personal_df = select_best_policy(lpr_enriched)
    exhaust_df = build_exhaust_features(fact_replay, demand_series)
    catalog = build_formula_catalog()
    exhaust_best_df, exhaust_top3 = exhaustive_search(exhaust_df, catalog, personal_df)
    bounds_df, pred_weekly = compute_bounds(exhaust_df, exhaust_best_df, fit_m4)

    return FittingBundle(
        fact_replay=fact_replay,
        lpr_df=lpr_df,
        lpr_enriched=lpr_enriched,
        demand_series=demand_series,
        section7=section7,
        fit_m1=fit_m1,
        fit_m2=fit_m2,
        fit_m3=fit_m3,
        fit_m4=fit_m4,
        personal_df=personal_df,
        exhaust_df=exhaust_df,
        exhaust_best_df=exhaust_best_df,
        exhaust_top3=exhaust_top3,
        bounds_df=bounds_df,
        pred_weekly=pred_weekly,
    )
