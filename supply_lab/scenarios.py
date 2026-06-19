"""Обёртки над сценариями sim.py (§5–§6)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import sim


def run_all_scenarios(weeks: int = 52) -> Dict[str, sim.SimulationResult]:
    results = {}
    for key, cfg in sim.SCENARIOS.items():
        params = dict(cfg.get("params", {}))
        results[key] = sim.simulate(
            cfg["demand_fn"](),
            cfg["policy"],
            scenario=key,
            params=params,
            n_weeks=weeks,
        )
    return results


def run_fact_replay(xlsx: Path | None = None) -> sim.SimulationResult:
    return sim.make_fact_replay_scenario(xlsx or sim.DEFAULT_XLSX)


def run_info_delay_sweep(delays=None) -> List[dict]:
    return sim.run_info_delay_sweep(delays or (0, 1, 2, 3, 4))


def run_monte_carlo(n_runs: int = 500, seed: int = 42) -> dict:
    return sim.run_monte_carlo(n_runs=n_runs, seed=seed)
