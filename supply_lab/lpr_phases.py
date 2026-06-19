"""Пофазные модели ЛПР (§12–§13)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist

import sim
from supply_lab.constants import COL_LABELS, MODEL_COLS, PHASE_DEFS, SEG_LABELS, SEG_MODEL_COLS
from supply_lab.metrics import order_mae


def fit_phase_model(d: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    X = np.column_stack([d.incoming, d.backlog, d.ma3_incoming, np.ones(len(d))])
    coef, _, _, _ = np.linalg.lstsq(X, d.order, rcond=None)
    pred = np.maximum(0, X @ coef)
    return pred, coef


def chow_f_test(d: pd.DataFrame, break_week: int) -> Tuple[float, float]:
    """F-тест разрыва линейной модели §8.4 на неделе break_week."""
    y = d.order.values
    X = np.column_stack([d.incoming, d.backlog, d.ma3_incoming, np.ones(len(d))])
    n, k = X.shape
    if n <= 2 * k + 2:
        return np.nan, np.nan

    mask1 = d.week.values <= break_week
    mask2 = ~mask1
    if mask1.sum() <= k or mask2.sum() <= k:
        return np.nan, np.nan

    def rss(Xb, yb):
        c, _, _, _ = np.linalg.lstsq(Xb, yb, rcond=None)
        return float(np.sum((yb - Xb @ c) ** 2))

    rss_pool = rss(X, y)
    rss_split = rss(X[mask1], y[mask1]) + rss(X[mask2], y[mask2])
    num = (rss_pool - rss_split) / k
    den = rss_split / (n - 2 * k)
    if den <= 0:
        return np.nan, np.nan
    f_stat = num / den
    p_val = float(f_dist.sf(f_stat, k, n - 2 * k))
    return f_stat, p_val


def run_fixed_phase_analysis(lpr_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[pd.DataFrame]]:
    phase_rows = []
    chow_rows = []
    piecewise_preds = []

    for echelon in sim.ECHELON_NAMES:
        d = lpr_df[lpr_df.echelon == echelon].sort_values("week").copy()
        pred_pool, coef_pool = fit_phase_model(d)
        phase_pred_map = {}

        for w0, w1, pname in PHASE_DEFS:
            sub = d[(d.week >= w0) & (d.week <= w1)]
            pred_ph, coef_ph = fit_phase_model(sub)
            for w, p in zip(sub.week, pred_ph):
                phase_pred_map[w] = p
            for i, lab in enumerate(COL_LABELS):
                phase_rows.append({
                    "ЛПР": sim.ECHELON_LABELS[echelon],
                    "echelon": echelon,
                    "Фаза": pname,
                    "недель": len(sub),
                    "MAE фазы": round(order_mae(sub.order, pred_ph), 2),
                    lab: round(float(coef_ph[i]), 3),
                })

        pred_piece = np.array([phase_pred_map[w] for w in d.week])

        for break_w, label in [(10, "10|11"), (23, "23|24")]:
            f, p = chow_f_test(d, break_w)
            chow_rows.append({
                "ЛПР": sim.ECHELON_LABELS[echelon],
                "echelon": echelon,
                "Разрыв": label,
                "F": round(f, 2) if pd.notna(f) else np.nan,
                "p-value": round(p, 4) if pd.notna(p) else np.nan,
                "разрыв значим (5%)": "да" if pd.notna(p) and p < 0.05 else "нет",
            })

        piecewise_preds.append(pd.DataFrame({
            "week": d.week,
            "echelon": echelon,
            "ЛПР": sim.ECHELON_LABELS[echelon],
            "факт": d.order,
            "единая §8.4": pred_pool,
            "по фазам": pred_piece,
            "incoming": d.incoming,
            "backlog": d.backlog,
        }))

    return pd.DataFrame(phase_rows), pd.DataFrame(chow_rows), piecewise_preds


def _fit_segment_coef(sub: pd.DataFrame) -> np.ndarray:
    X = np.column_stack([sub.incoming, sub.backlog, sub.ma3_incoming, np.ones(len(sub))])
    coef, _, _, _ = np.linalg.lstsq(X, sub.order, rcond=None)
    return coef


def _predict_segment(sub: pd.DataFrame, coef: np.ndarray) -> np.ndarray:
    X = np.column_stack([sub.incoming, sub.backlog, sub.ma3_incoming, np.ones(len(sub))])
    return np.maximum(0, X @ coef)


def piecewise_adaptive_predict(
    d: pd.DataFrame,
    break_weeks: List[int],
    min_seg_len: int = 4,
    horizon: int = 52,
) -> Optional[Tuple[np.ndarray, List[dict], float, float]]:
    sorted_breaks = sorted(int(b) for b in break_weeks)
    starts = [1] + [b + 1 for b in sorted_breaks]
    ends = sorted_breaks + [horizon]

    pred_map = {}
    seg_info = []
    for i, (w0, w1) in enumerate(zip(starts, ends)):
        sub = d[(d.week >= w0) & (d.week <= w1)]
        if len(sub) < min_seg_len:
            return None
        coef = _fit_segment_coef(sub)
        pred = _predict_segment(sub, coef)
        for w, p in zip(sub.week, pred):
            pred_map[int(w)] = p
        terms = " ".join(
            f"{coef[j]:+.3f}·{SEG_LABELS[j]}" if SEG_LABELS[j] != "γ" else f"{coef[j]:+.3f}"
            for j in range(4)
        ).replace("+ -", "- ")
        seg_info.append({
            "этап": i + 1,
            "недели": f"{w0}–{w1}",
            "n": len(sub),
            "формула": f"max(0, {terms})",
            "coef": coef.tolist(),
        })

    pred = np.array([pred_map[int(w)] for w in d.week])
    rss = float(np.sum((d.order.values - pred) ** 2))
    k = 4 * len(seg_info)
    bic = len(d) * np.log(rss / len(d) + 1e-12) + k * np.log(len(d))
    mae = order_mae(d.order, pred)
    return pred, seg_info, mae, bic


def find_best_breakpoints(d: pd.DataFrame, min_seg_len: int = 4, horizon: int = 52) -> dict:
    best = None
    out = piecewise_adaptive_predict(d, [], min_seg_len=min_seg_len, horizon=horizon)
    if out is None:
        raise ValueError("Cannot fit unified model")
    pred, seg_info, mae, bic = out
    best = (bic, mae, [], pred, seg_info)

    for b in range(min_seg_len, horizon - min_seg_len):
        out = piecewise_adaptive_predict(d, [b], min_seg_len=min_seg_len, horizon=horizon)
        if out is None:
            continue
        pred, seg_info, mae, bic = out
        if bic < best[0]:
            best = (bic, mae, [b], pred, seg_info)

    for b1 in range(min_seg_len, horizon - 2 * min_seg_len):
        for b2 in range(b1 + min_seg_len, horizon - min_seg_len):
            out = piecewise_adaptive_predict(d, [b1, b2], min_seg_len=min_seg_len, horizon=horizon)
            if out is None:
                continue
            pred, seg_info, mae, bic = out
            if bic < best[0]:
                best = (bic, mae, [b1, b2], pred, seg_info)

    return {
        "breaks": best[2],
        "mae": best[1],
        "bic": best[0],
        "pred": best[3],
        "segments": best[4],
    }


def run_adaptive_phase_analysis(lpr_df: pd.DataFrame, horizon: int = 52) -> Tuple[pd.DataFrame, List[pd.DataFrame]]:
    adaptive_rows = []
    adaptive_preds = []

    for echelon in sim.ECHELON_NAMES:
        d = lpr_df[lpr_df.echelon == echelon].sort_values("week").copy()
        opt = find_best_breakpoints(d, horizon=horizon)
        breaks_str = ", ".join(str(b) for b in opt["breaks"]) if opt["breaks"] else "нет"
        adaptive_rows.append({
            "ЛПР": sim.ECHELON_LABELS[echelon],
            "echelon": echelon,
            "Разрывы (нед.)": breaks_str,
            "MAE": round(opt["mae"], 2),
            "BIC": round(opt["bic"], 1),
            "этапов": len(opt["segments"]),
        })
        adaptive_preds.append(pd.DataFrame({
            "week": d.week,
            "echelon": echelon,
            "ЛПР": sim.ECHELON_LABELS[echelon],
            "факт": d.order,
            "адаптивная": opt["pred"],
        }))

    return pd.DataFrame(adaptive_rows), adaptive_preds


def get_phase_coefs_by_echelon(phase_df: pd.DataFrame) -> Dict[str, Dict[str, np.ndarray]]:
    """Коэффициенты §8.4 по фиксированным фазам для симуляции."""
    result = {}
    for echelon in sim.ECHELON_NAMES:
        result[echelon] = {}
        sub = phase_df[phase_df.echelon == echelon]
        for _, row in sub.iterrows():
            result[echelon][row["Фаза"]] = np.array([
                row["α(вх)"], row["β(деф)"], row["δ(MA₃)"], row["γ"]
            ])
    return result


def build_strategy_summary(piecewise_preds: List[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for df in piecewise_preds:
        rows.append({
            "ЛПР": df["ЛПР"].iloc[0],
            "echelon": df["echelon"].iloc[0],
            "MAE единая модель": round(order_mae(df["факт"], df["единая §8.4"]), 2),
            "MAE по фазам": round(order_mae(df["факт"], df["по фазам"]), 2),
        })
    return pd.DataFrame(rows)


def build_adaptive_summary(
    piecewise_preds: List[pd.DataFrame],
    adaptive_preds: List[pd.DataFrame],
    adaptive_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Сводка MAE §8.4 / фикс. фазы / адаптив. и объединённый датафрейм для графиков."""
    adaptive_all_parts = []
    summary_rows = []

    pw_by_e = {df["echelon"].iloc[0]: df for df in piecewise_preds}
    ad_by_e = {df["echelon"].iloc[0]: df for df in adaptive_preds}

    for echelon in sim.ECHELON_NAMES:
        pw = pw_by_e[echelon]
        ad = ad_by_e[echelon]
        row_ad = adaptive_df[adaptive_df.echelon == echelon].iloc[0]
        breaks = row_ad["Разрывы (нед.)"]
        breaks_str = "нет (1 этап)" if breaks == "нет" else ", ".join(f"после нед. {b}" for b in breaks.split(", "))

        summary_rows.append({
            "ЛПР": sim.ECHELON_LABELS[echelon],
            "echelon": echelon,
            "MAE единая §8.4": round(order_mae(pw["факт"], pw["единая §8.4"]), 2),
            "MAE фазы 1-10|11-23|24-52": round(order_mae(pw["факт"], pw["по фазам"]), 2),
            "MAE адаптив.": round(order_mae(ad["факт"], ad["адаптивная"]), 2),
            "разрывы": breaks_str,
            "BIC": row_ad["BIC"],
        })

        merged = pw[["week", "echelon", "ЛПР", "факт", "единая §8.4", "incoming"]].copy()
        merged["адаптивная"] = ad["адаптивная"].values
        merged["по фазам"] = pw["по фазам"].values
        adaptive_all_parts.append(merged)

    return pd.DataFrame(summary_rows), pd.concat(adaptive_all_parts, ignore_index=True)


def run_full_phase_analysis(lpr_df: pd.DataFrame, horizon: int = 52) -> dict:
    """Полный пайплайн §12–§13 с данными для всех графиков."""
    phase_df, chow_df, piecewise_preds = run_fixed_phase_analysis(lpr_df)
    strategy_summary = build_strategy_summary(piecewise_preds)
    adaptive_df, adaptive_preds = run_adaptive_phase_analysis(lpr_df, horizon=horizon)
    adaptive_summary, adaptive_all = build_adaptive_summary(piecewise_preds, adaptive_preds, adaptive_df)
    piecewise_all = pd.concat(piecewise_preds, ignore_index=True)
    phase_coefs = get_phase_coefs_by_echelon(phase_df)
    adaptive_segments = {}
    for echelon in sim.ECHELON_NAMES:
        d = lpr_df[lpr_df.echelon == echelon].sort_values("week")
        adaptive_segments[echelon] = find_best_breakpoints(d, horizon=horizon)

    return {
        "phase_df": phase_df,
        "chow_df": chow_df,
        "piecewise_preds": piecewise_preds,
        "piecewise_all": piecewise_all,
        "strategy_summary": strategy_summary,
        "adaptive_df": adaptive_df,
        "adaptive_preds": adaptive_preds,
        "adaptive_summary": adaptive_summary,
        "adaptive_all": adaptive_all,
        "phase_coefs": phase_coefs,
        "adaptive_segments": adaptive_segments,
    }
