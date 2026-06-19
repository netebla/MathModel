"""Датасет состояний ЛПР из fact replay."""

from __future__ import annotations

import numpy as np
import pandas as pd

import sim
from supply_lab.constants import INCOMING_KEY, INFO_DELAYS


def build_lpr_dataset(fact_result: sim.SimulationResult) -> pd.DataFrame:
    """Состояния каждого ЛПР в момент принятия решения (из fact replay)."""
    rows = []
    incoming_hist = {e: [] for e in sim.ECHELON_NAMES}
    for wr in fact_result.weeks:
        for echelon in sim.ECHELON_NAMES:
            key = INCOMING_KEY[echelon]
            incoming = wr.demand if key == "demand" else wr.orders[key]
            incoming_hist[echelon].append(incoming)
            rows.append({
                "week": wr.week,
                "echelon": echelon,
                "incoming": incoming,
                "backlog": wr.backlogs[echelon],
                "inventory": wr.inventories[echelon],
                "ma3_incoming": np.mean(incoming_hist[echelon][-3:]),
                "order": wr.orders[echelon],
            })
    return pd.DataFrame(rows)


def enrich_with_demand_delay(lpr_df: pd.DataFrame, demand_series) -> pd.DataFrame:
    """Добавить спрос с задержкой d недель."""
    out = lpr_df.copy()
    demand = list(demand_series)
    for delay in INFO_DELAYS:
        vals = []
        for w in out["week"]:
            idx = max(0, int(w) - 1 - delay)
            vals.append(demand[idx])
        out[f"demand_d{delay}"] = vals
    return out
