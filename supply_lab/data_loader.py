"""Загрузка фактических данных из Excel (§1)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import sim

DEFAULT_XLSX = sim.DEFAULT_XLSX


def load_weekly(df: pd.DataFrame, max_week: int = 52) -> pd.DataFrame:
    df = df.copy()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    df = df.dropna(subset=["week"]).astype({"week": int})
    return df[df["week"] <= max_week]


def load_excel_data(xlsx: Path | None = None) -> dict:
    path = xlsx or DEFAULT_XLSX
    orders_raw = pd.read_excel(path, sheet_name="ЗАКАЗЫ", header=1)
    orders_raw = orders_raw.rename(columns={
        orders_raw.columns[0]: "week",
        orders_raw.columns[1]: "demand",
        orders_raw.columns[2]: "retail",
        orders_raw.columns[3]: "wholesaler",
        orders_raw.columns[4]: "distributor",
        orders_raw.columns[5]: "factory",
    })

    inv_raw = pd.read_excel(path, sheet_name="Запасы", header=1)
    inv_raw = inv_raw.rename(columns={
        inv_raw.columns[0]: "week",
        inv_raw.columns[1]: "retail",
        inv_raw.columns[2]: "wholesaler",
        inv_raw.columns[3]: "distributor",
        inv_raw.columns[4]: "factory",
    })

    costs_raw = pd.read_excel(path, sheet_name="Затраты", header=1)
    costs_raw = costs_raw.rename(columns={
        costs_raw.columns[0]: "week",
        costs_raw.columns[1]: "retail",
        costs_raw.columns[2]: "wholesaler",
        costs_raw.columns[3]: "distributor",
        costs_raw.columns[4]: "factory",
        costs_raw.columns[5]: "total",
    })

    orders = load_weekly(orders_raw)
    inventory = load_weekly(inv_raw)
    costs_weekly = load_weekly(costs_raw)

    stats = pd.read_excel(path, sheet_name="Статистика игры", header=None)
    whip_rows = []
    for i in range(len(stats)):
        row = stats.iloc[i]
        label = row[19]
        if isinstance(label, str) and "Дисперсия" in label:
            whip_rows.append({
                "name": label,
                "variance": row[20],
                "whip_index": row[21],
            })
    whip_df = pd.DataFrame(whip_rows)

    return {
        "orders": orders,
        "inventory": inventory,
        "costs": costs_weekly,
        "whip": whip_df,
        "xlsx": path,
    }
