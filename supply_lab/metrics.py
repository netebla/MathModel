"""Метрики качества подгонки и симуляции."""

from __future__ import annotations

import numpy as np
import pandas as pd

import sim


def order_mae(actual, predicted) -> float:
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))


def mae_vec(actual, pred) -> float:
    return order_mae(actual, pred)


def mae_by_echelon(df: pd.DataFrame) -> np.ndarray:
    return df.set_index("echelon")["MAE"].reindex(list(sim.ECHELON_NAMES)).values


def result_to_df(res: sim.SimulationResult, label: str) -> pd.DataFrame:
    rows = []
    for w in res.weeks:
        rows.append({
            "week": w.week,
            "scenario": label,
            "demand": w.demand,
            **{f"order_{k}": v for k, v in w.orders.items()},
            **{f"inventory_{k}": v for k, v in w.inventories.items()},
            **{f"backlog_{k}": v for k, v in w.backlogs.items()},
            **{f"cost_{k}": v for k, v in w.costs.items()},
        })
    return pd.DataFrame(rows)


def simulation_to_weekly_df(res: sim.SimulationResult) -> pd.DataFrame:
    return result_to_df(res, res.scenario)
